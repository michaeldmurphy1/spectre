// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatrices.hpp"
#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace {
Matrix random_matrix(const gsl::not_null<std::mt19937*> generator,
                     const size_t rows, const size_t columns) {
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  Matrix matrix(rows, columns);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < columns; ++j) {
      matrix(i, j) = distribution(*generator);
    }
  }
  return matrix;
}

// `rows[d] == 0` is the identity in dimension `d`. With `select` only the
// source components 2 and 0 are projected, in that order.
void check(const gsl::not_null<std::mt19937*> generator,
           const Index<3>& source_extents, const std::array<size_t, 3>& rows,
           const bool select = false) {
  CAPTURE(source_extents);
  CAPTURE(rows);
  std::array<Matrix, 3> matrices{};
  Index<3> destination_extents = source_extents;
  for (size_t d = 0; d < 3; ++d) {
    if (gsl::at(rows, d) != 0) {
      gsl::at(matrices, d) =
          random_matrix(generator, gsl::at(rows, d), source_extents[d]);
      destination_extents[d] = gsl::at(rows, d);
    }
  }
  constexpr size_t number_of_components = 3;
  constexpr size_t number_of_elements = 3;
  const std::vector<size_t> source_components =
      select ? std::vector<size_t>{2, 0} : std::vector<size_t>{};
  const size_t number_of_destination_components =
      select ? source_components.size() : number_of_components;
  const size_t source_points = source_extents.product();
  const size_t destination_points = destination_extents.product();
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  const Kokkos::View<double***, Kokkos::LayoutLeft> source{
      "source", source_points, number_of_components, number_of_elements};
  const auto host_source = Kokkos::create_mirror_view(source);
  for (size_t e = 0; e < number_of_elements; ++e) {
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < source_points; ++p) {
        host_source(p, c, e) = distribution(*generator);
      }
    }
  }
  Kokkos::deep_copy(source, host_source);
  const Kokkos::View<double***, Kokkos::LayoutLeft> destination{
      "destination", destination_points, number_of_destination_components,
      number_of_elements};

  DeviceApplyMatrices apply{matrices, source_extents, source_components};
  CHECK(apply.destination_extents() == destination_extents);
  const Kokkos::DefaultExecutionSpace exec{};
  // Twice, to check that the buffers are reused
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    apply.apply(exec, destination, source);
  }
  const auto host_destination =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, destination);

  for (size_t e = 0; e < number_of_elements; ++e) {
    for (size_t c = 0; c < number_of_destination_components; ++c) {
      const size_t source_component = select ? source_components[c] : c;
      DataVector u{source_points};
      for (size_t p = 0; p < source_points; ++p) {
        u[p] = host_source(p, source_component, e);
      }
      const DataVector expected = apply_matrices(matrices, u, source_extents);
      DataVector result{destination_points};
      for (size_t p = 0; p < destination_points; ++p) {
        result[p] = host_destination(p, c, e);
      }
      CHECK_ITERABLE_APPROX(result, expected);
    }
  }
}
// Apply the `stages` on the host, as `DeviceMatrixStages` does
DataVector apply_stages_on_host(
    const std::vector<DeviceMatrixStages::Stage>& stages, DataVector u,
    Index<3> extents) {
  for (const auto& stage : stages) {
    Index<3> result_extents = extents;
    result_extents[stage.dimension] = stage.matrices.front().rows();
    DataVector result{result_extents.product(), 0.0};
    for (size_t i2 = 0; i2 < result_extents[2]; ++i2) {
      for (size_t i1 = 0; i1 < result_extents[1]; ++i1) {
        for (size_t i0 = 0; i0 < result_extents[0]; ++i0) {
          const std::array<size_t, 3> index{{i0, i1, i2}};
          const Matrix& matrix =
              stage.matrices.size() == 1
                  ? stage.matrices.front()
                  : stage.matrices[gsl::at(index, *stage.mode_dimension)];
          double& value =
              result[collapsed_index(Index<3>{i0, i1, i2}, result_extents)];
          for (size_t k = 0; k < matrix.columns(); ++k) {
            auto source_index = index;
            gsl::at(source_index, stage.dimension) = k;
            value += matrix(gsl::at(index, stage.dimension), k) *
                     u[collapsed_index(Index<3>{source_index}, extents)];
          }
          if (not stage.scale.empty()) {
            value *= stage.scale[gsl::at(index, stage.scale_dimension)];
          }
        }
      }
    }
    u = std::move(result);
    extents = result_extents;
  }
  return u;
}

void check_stages(const gsl::not_null<std::mt19937*> generator,
                  const std::vector<DeviceMatrixStages::Stage>& stages,
                  const Index<3>& source_extents,
                  const Index<3>& expected_destination_extents) {
  constexpr size_t number_of_components = 2;
  constexpr size_t number_of_elements = 3;
  DeviceMatrixStages operator_on_device{stages, source_extents};
  CHECK(operator_on_device.source_extents() == source_extents);
  CHECK(operator_on_device.destination_extents() ==
        expected_destination_extents);
  const size_t source_points = source_extents.product();
  const size_t destination_points = expected_destination_extents.product();
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  const Kokkos::View<double***, Kokkos::LayoutLeft> source{
      "source", source_points, number_of_components, number_of_elements};
  const auto host_source = Kokkos::create_mirror_view(source);
  for (size_t e = 0; e < number_of_elements; ++e) {
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < source_points; ++p) {
        host_source(p, c, e) = distribution(*generator);
      }
    }
  }
  Kokkos::deep_copy(source, host_source);
  const Kokkos::View<double***, Kokkos::LayoutLeft> destination{
      "destination", destination_points, number_of_components,
      number_of_elements};
  const Kokkos::DefaultExecutionSpace exec{};
  // Twice, to check that the buffers are reused
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    operator_on_device.apply(exec, destination, source);
  }
  const auto host_destination =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, destination);
  for (size_t e = 0; e < number_of_elements; ++e) {
    for (size_t c = 0; c < number_of_components; ++c) {
      DataVector u{source_points};
      for (size_t p = 0; p < source_points; ++p) {
        u[p] = host_source(p, c, e);
      }
      const DataVector expected =
          apply_stages_on_host(stages, u, source_extents);
      DataVector result{destination_points};
      for (size_t p = 0; p < destination_points; ++p) {
        result[p] = host_destination(p, c, e);
      }
      CHECK_ITERABLE_APPROX(result, expected);
    }
  }
}

void test_stages(const gsl::not_null<std::mt19937*> generator) {
  using Stage = DeviceMatrixStages::Stage;
  std::uniform_real_distribution<double> distribution{0.5, 2.0};
  const auto random_matrices = [&generator](const size_t number,
                                            const size_t rows,
                                            const size_t columns) {
    std::vector<Matrix> result{};
    result.reserve(number);
    for (size_t i = 0; i < number; ++i) {
      result.push_back(random_matrix(generator, rows, columns));
    }
    return result;
  };
  const auto random_scale = [&generator, &distribution](const size_t size) {
    std::vector<double> result(size);
    for (double& factor : result) {
      factor = distribution(*generator);
    }
    return result;
  };
  // One stage, as a tensor product
  check_stages(generator, {Stage{1, random_matrices(1, 6, 4)}},
               Index<3>{3, 4, 5}, Index<3>{3, 6, 5});
  // A matrix per mode in each dimension, changing extents and scales
  check_stages(
      generator,
      {Stage{1, random_matrices(3, 6, 4), 0},
       Stage{2, random_matrices(1, 2, 5), std::nullopt, random_scale(6), 1},
       Stage{0, random_matrices(2, 3, 3), 2, random_scale(3), 0},
       Stage{0, random_matrices(6, 4, 3), 1},
       Stage{2, random_matrices(4, 2, 2), 0, random_scale(2), 2}},
      Index<3>{3, 4, 5}, Index<3>{4, 6, 2});
  // Mode-dependent matrices in the dimension of an earlier transform, as for
  // the spectral operators of cylinders and shells
  check_stages(
      generator,
      {Stage{2, random_matrices(1, 7, 7)},
       Stage{1, random_matrices(7, 5, 5), 2},
       Stage{2, random_matrices(1, 7, 7), std::nullopt, random_scale(5), 1}},
      Index<3>{3, 5, 7}, Index<3>{3, 5, 7});
  // Stages in all dimensions of more points than one kernel applies at once
  // in scratch memory, so that each stage is a kernel
  check_stages(generator,
               {Stage{0, random_matrices(1, 16, 16)},
                Stage{1, random_matrices(16, 15, 15), 0},
                Stage{2, random_matrices(1, 13, 13)}},
               Index<3>{16, 15, 13}, Index<3>{16, 15, 13});
  // Stages in all dimensions whose points fit in the scratch memory of GPUs
  // (48 KB) but not in that of the Serial backend (32 KB)
  check_stages(generator,
               {Stage{0, random_matrices(1, 11, 11)},
                Stage{1, random_matrices(11, 19, 19), 0},
                Stage{2, random_matrices(1, 12, 12)}},
               Index<3>{11, 19, 12}, Index<3>{11, 19, 12});

  CHECK_THROWS_WITH((DeviceMatrixStages{{}, Index<3>{3, 4, 5}}),
                    Catch::Matchers::ContainsSubstring("at least one stage"));
  CHECK_THROWS_WITH(
      (DeviceMatrixStages{{Stage{1, random_matrices(1, 6, 5)}},
                          Index<3>{3, 4, 5}}),
      Catch::Matchers::ContainsSubstring("have 5 columns, but the data has 4"));
  CHECK_THROWS_WITH(
      (DeviceMatrixStages{{Stage{1, random_matrices(2, 4, 4), 0}},
                          Index<3>{3, 4, 5}}),
      Catch::Matchers::ContainsSubstring("with one point per matrix"));
  CHECK_THROWS_WITH(
      (DeviceMatrixStages{{Stage{1, random_matrices(4, 4, 4), 1}},
                          Index<3>{3, 4, 4}}),
      Catch::Matchers::ContainsSubstring("needs a mode dimension other"));
  CHECK_THROWS_WITH(
      (DeviceMatrixStages{{Stage{1, random_matrices(1, 6, 4), std::nullopt,
                                 random_scale(4), 1}},
                          Index<3>{3, 4, 5}}),
      Catch::Matchers::ContainsSubstring("must have one per point"));
  CHECK_THROWS_WITH(
      (DeviceMatrixStages{
          {Stage{1,
                 {random_matrix(generator, 4, 4), Matrix(3, 4, 0.0),
                  random_matrix(generator, 4, 4)},
                 0}},
          Index<3>{3, 4, 5}}),
      Catch::Matchers::ContainsSubstring("must have the same size"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.DataStructures.ApplyMatrices.Kokkos",
                  "[DataStructures][Unit][Kokkos]") {
  MAKE_GENERATOR(generator);
  check(make_not_null(&generator), Index<3>{3, 4, 5}, {{6, 7, 8}});
  check(make_not_null(&generator), Index<3>{3, 4, 5}, {{0, 7, 2}});
  check(make_not_null(&generator), Index<3>{3, 4, 5}, {{0, 0, 2}});
  check(make_not_null(&generator), Index<3>{3, 4, 5}, {{5, 0, 0}});
  check(make_not_null(&generator), Index<3>{9, 9, 9}, {{18, 17, 17}});
  check(make_not_null(&generator), Index<3>{9, 9, 9}, {{17, 18, 17}}, true);
  check(make_not_null(&generator), Index<3>{3, 4, 5}, {{0, 6, 0}}, true);
  test_stages(make_not_null(&generator));
}
