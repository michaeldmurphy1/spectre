// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FdPatch/PatchKokkos.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace {
using FilterTags = typename grmhd::GhValenciaDivClean::patches::System::
    variables_tag::tags_list;
using Filter = Filters::SphericalShell<FilterTags>;
using evolution::dg::dg_patch::DeviceShellFilter;
constexpr size_t number_of_components =
    Variables<FilterTags>::number_of_independent_components;
constexpr size_t number_of_elements = 3;

Mesh<3> shell_mesh() {
  return {{{4, 7, 13}},
          {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
            Spectral::Basis::SphericalHarmonic}},
          {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
            Spectral::Quadrature::Equiangular}}};
}

// The pseudo-random inverse Jacobians from the logical frame to the grid and
// the inertial frame of the elements at the points of `mesh`, as a geometry
// batch (the coordinates, unused, then the inverse Jacobian), and the
// Jacobians between the grid and inertial frames that they imply, per element
struct Geometry {
  Kokkos::View<double***, Kokkos::LayoutLeft> logical_to_grid{};
  Kokkos::View<double***, Kokkos::LayoutLeft> logical_to_inertial{};
  DeviceShellFilter::Geometry device{};
  // d x_grid / d x_inertial and d x_inertial / d x_grid
  std::vector<InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>>
      inverse_jacobians{};
  std::vector<Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial>>
      jacobians{};
};

Geometry random_geometry(const Mesh<3>& mesh,
                         const gsl::not_null<std::mt19937*> generator) {
  const size_t number_of_points = mesh.number_of_grid_points();
  std::uniform_real_distribution<double> distribution{-0.2, 0.2};
  Geometry result{};
  result.logical_to_grid = Kokkos::View<double***, Kokkos::LayoutLeft>{
      "logical to grid", number_of_points, 12, number_of_elements};
  result.logical_to_inertial = Kokkos::View<double***, Kokkos::LayoutLeft>{
      "logical to inertial", number_of_points, 12, number_of_elements};
  const auto host_grid = Kokkos::create_mirror_view(result.logical_to_grid);
  const auto host_inertial =
      Kokkos::create_mirror_view(result.logical_to_inertial);
  using GridInverse =
      InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>;
  using InertialInverse =
      InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>;
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result.device.logical_to_grid_components[i * 3 + j] =
          static_cast<uint32_t>(3 + GridInverse::get_storage_index(i, j));
      result.device.logical_to_inertial_components[i * 3 + j] =
          static_cast<uint32_t>(3 + InertialInverse::get_storage_index(i, j));
    }
  }
  for (size_t e = 0; e < number_of_elements; ++e) {
    GridInverse grid_inverse{number_of_points};
    InertialInverse inertial_inverse{number_of_points};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        const double diagonal = i == j ? 2.0 : 0.0;
        for (size_t p = 0; p < number_of_points; ++p) {
          grid_inverse.get(i, j)[p] = diagonal + distribution(*generator);
          inertial_inverse.get(i, j)[p] =
              0.5 * diagonal + distribution(*generator);
          host_grid(p, 3 + GridInverse::get_storage_index(i, j), e) =
              grid_inverse.get(i, j)[p];
          host_inertial(p, 3 + InertialInverse::get_storage_index(i, j), e) =
              inertial_inverse.get(i, j)[p];
        }
      }
    }
    // d x_grid / d x_inertial = (d xi / d x_grid)^-1 (d xi / d x_inertial)
    const auto grid_jacobian = determinant_and_inverse(grid_inverse).second;
    InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial> inverse{
        number_of_points, 0.0};
    for (size_t a = 0; a < 3; ++a) {
      for (size_t b = 0; b < 3; ++b) {
        for (size_t i = 0; i < 3; ++i) {
          inverse.get(a, b) +=
              grid_jacobian.get(a, i) * inertial_inverse.get(i, b);
        }
      }
    }
    const auto inverse_of_inverse = determinant_and_inverse(inverse).second;
    Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial> jacobian{
        number_of_points};
    for (size_t a = 0; a < 3; ++a) {
      for (size_t b = 0; b < 3; ++b) {
        jacobian.get(a, b) = inverse_of_inverse.get(a, b);
      }
    }
    result.inverse_jacobians.push_back(std::move(inverse));
    result.jacobians.push_back(std::move(jacobian));
  }
  Kokkos::deep_copy(result.logical_to_grid, host_grid);
  Kokkos::deep_copy(result.logical_to_inertial, host_inertial);
  result.device.logical_to_grid = result.logical_to_grid;
  result.device.logical_to_inertial = result.logical_to_inertial;
  return result;
}

// The values of a tensor at the points of the face in `direction` (or at all
// points)
template <typename TensorType>
TensorType on_points(const TensorType& tensor, const Mesh<3>& mesh,
                     const std::optional<Direction<3>>& direction) {
  if (not direction.has_value()) {
    return tensor;
  }
  const size_t number_of_face_points =
      mesh.slice_away(direction->dimension()).number_of_grid_points();
  TensorType result{number_of_face_points};
  for (size_t c = 0; c < tensor.size(); ++c) {
    for (size_t f = 0; f < number_of_face_points; ++f) {
      result[c][f] = tensor[c][::dg::volume_point_on_face(
          mesh.extents(), direction->dimension(),
          direction->side() == Side::Upper, f)];
    }
  }
  return result;
}

// The device filter of the elements in the slots (`apply_on_device`) on
// pseudo-random values is the host filter (`apply_on_host`, given the
// element) of these elements, and leaves the others alone
template <typename ApplyOnDevice, typename ApplyOnHost>
void check_filtered(const size_t number_of_points,
                    const std::vector<size_t>& slots,
                    const ApplyOnDevice& apply_on_device,
                    const ApplyOnHost& apply_on_host,
                    const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  const Kokkos::DefaultExecutionSpace exec{};
  std::vector<Variables<FilterTags>> host_values{};
  const Kokkos::View<double***, Kokkos::LayoutLeft> values{
      "values", number_of_points, number_of_components, number_of_elements};
  const auto host_view = Kokkos::create_mirror_view(values);
  for (size_t e = 0; e < number_of_elements; ++e) {
    auto& element_values = host_values.emplace_back(number_of_points);
    const gsl::span<double> data{element_values.data(), element_values.size()};
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = distribution(*generator);
      host_view(i % number_of_points, i / number_of_points, e) = data[i];
    }
  }
  Kokkos::deep_copy(values, host_view);
  apply_on_device(exec, values);
  Kokkos::deep_copy(exec, host_view, values);
  exec.fence();
  const Approx custom_approx = Approx::custom().epsilon(1.0e-11).scale(1.0);
  for (size_t e = 0; e < number_of_elements; ++e) {
    CAPTURE(e);
    auto expected = host_values[e];
    if (alg::found(slots, e)) {
      apply_on_host(make_not_null(&expected), e);
    }
    const gsl::span<const double> expected_data{expected.data(),
                                                expected.size()};
    for (size_t i = 0; i < expected_data.size(); ++i) {
      CHECK(host_view(i % number_of_points, i / number_of_points, e) ==
            custom_approx(expected_data[i]));
    }
  }
}

void test_shell_filter(const bool moving) {
  CAPTURE(moving);
  MAKE_GENERATOR(generator);
  const Mesh<3> mesh = shell_mesh();
  const auto face_directions = evolution::dg::dg_patch::face_directions(mesh);
  REQUIRE(face_directions.size() == 2);
  const std::vector<size_t> slots{0, 2};
  const Filter filter{2,    16,           8,           true, std::nullopt, true,
                      true, std::nullopt, std::nullopt};
  const Kokkos::DefaultExecutionSpace exec{};
  auto device_filter =
      grmhd::GhValenciaDivClean::dg_patch::make_device_shell_filter(
          exec, filter, mesh, face_directions, slots, number_of_elements);
  CHECK(device_filter.slots() == slots);
  CHECK(device_filter.filters_volume(false, 0));
  CHECK(device_filter.filters_faces(false, 0));

  const auto geometry = random_geometry(mesh, make_not_null(&generator));
  const std::optional<DeviceShellFilter::Geometry> device_geometry =
      moving ? std::optional{geometry.device} : std::nullopt;
  // The Jacobians of each element at the points of the face in `direction`
  // (or all points), the identity without a moving mesh
  const auto jacobians = [&](const size_t e,
                             const std::optional<Direction<3>>& direction) {
    auto inverse = on_points(geometry.inverse_jacobians[e], mesh, direction);
    auto jacobian = on_points(geometry.jacobians[e], mesh, direction);
    if (not moving) {
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
          inverse.get(i, j) = i == j ? 1.0 : 0.0;
          jacobian.get(i, j) = i == j ? 1.0 : 0.0;
        }
      }
    }
    return std::pair{std::move(inverse), std::move(jacobian)};
  };

  check_filtered(
      mesh.number_of_grid_points(), slots,
      [&](const auto& exec, const auto& values) {
        device_filter.apply_in_volume(exec, values, device_geometry);
      },
      [&](const auto vars, const size_t e) {
        const auto [inverse, jacobian] = jacobians(e, std::nullopt);
        filter.apply_in_volume(vars, mesh, inverse, jacobian);
      },
      make_not_null(&generator));
  for (size_t face = 0; face < face_directions.size(); ++face) {
    const Direction<3>& direction = face_directions[face];
    CAPTURE(direction);
    check_filtered(
        mesh.slice_away(direction.dimension()).number_of_grid_points(), slots,
        [&](const auto& exec, const auto& values) {
          device_filter.apply_on_face(exec, face, values, device_geometry);
        },
        [&](const auto vars, const size_t e) {
          const auto [inverse, jacobian] = jacobians(e, direction);
          filter.apply_on_boundary(vars,
                                   mesh.on_interface(direction.dimension()),
                                   inverse, jacobian);
        },
        make_not_null(&generator));
  }
}

// Each component of the variables comes from the pieces and goes back to
// them: without a frame transformation, the two transforms are inverse
// permutations
void test_pieces() {
  const auto pieces =
      grmhd::GhValenciaDivClean::dg_patch::shell_filter_pieces();
  REQUIRE(pieces.to_pieces.size() == number_of_components);
  REQUIRE(pieces.from_pieces.size() == number_of_components);
  size_t covered = 0;
  for (const auto& piece : pieces.pieces) {
    CHECK(piece.first_component == covered);
    covered += piece.number_of_components;
  }
  CHECK(covered == number_of_components);
  const auto identity_source = [](const auto& transform) {
    const auto& f = transform.free_indices;
    return transform.sources[f[0] + 3 * (f[1] + 3 * f[2])];
  };
  for (size_t c = 0; c < number_of_components; ++c) {
    CAPTURE(c);
    CHECK(identity_source(
              pieces.from_pieces[identity_source(pieces.to_pieces[c])]) == c);
  }
}
}  // namespace

// [[TimeOut, 60]]
SPECTRE_TEST_CASE("Unit.GhValenciaDivClean.DgPatch.ShellFilterKokkos",
                  "[Unit][Evolution][Kokkos]") {
  test_pieces();
  test_shell_filter(false);
  test_shell_filter(true);
}
