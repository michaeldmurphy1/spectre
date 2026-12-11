// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "DataStructures/ApplyMatricesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Literals.hpp"

namespace {
// Apply `matrices` in `dimension` to data with `source_extents`, writing data
// whose extent in `dimension` is the number of rows of the matrices. With
// several matrices, the index of the point in `mode_dimension` chooses the
// matrix. If `scale` isn't empty, the result is multiplied by the entry of
// `scale` at the index of the point in `scale_dimension`. Reads the
// components `source_components` of the source, or all if it is empty.
template <typename Destination, typename Source>
void apply_in_dimension(
    const Kokkos::DefaultExecutionSpace& exec, const Destination& destination,
    const Source& source,
    const Kokkos::View<double***, Kokkos::LayoutRight>& matrices,
    const size_t dimension, const Index<3>& source_extents,
    const Kokkos::View<size_t*>& source_components,
    const size_t mode_dimension = 0, const Kokkos::View<double*>& scale = {},
    const size_t scale_dimension = 0) {
  Index<3> destination_extents = source_extents;
  destination_extents[dimension] = matrices.extent(1);
  const size_t number_of_points = destination_extents.product();
  const size_t number_of_components = destination.extent(1);
  const size_t number_of_elements = source.extent(2);
  const bool select_components = source_components.extent(0) != 0;
  const bool one_matrix = matrices.extent(0) == 1;
  const bool scaled = scale.extent(0) != 0;
  const size_t columns = matrices.extent(2);
  // The stride of `dimension` in the source
  size_t source_stride = 1;
  if (dimension == 1) {
    source_stride = source_extents[0];
  } else if (dimension == 2) {
    source_stride = source_extents[0] * source_extents[1];
  }
  const size_t extent_0 = destination_extents[0];
  const size_t extent_1 = destination_extents[1];
  const size_t source_extent_0 = source_extents[0];
  const size_t source_extent_1 = source_extents[1];
  Kokkos::parallel_for(
      "DeviceApplyMatrices",
      Kokkos::RangePolicy<>(
          exec, 0,
          number_of_points * number_of_components * number_of_elements),
      KOKKOS_LAMBDA(const size_t k) {
        const size_t point = k % number_of_points;
        const size_t component = (k / number_of_points) % number_of_components;
        const size_t element = k / (number_of_points * number_of_components);
        const size_t index_0 = point % extent_0;
        const size_t index_1 = (point / extent_0) % extent_1;
        const size_t index_2 = point / (extent_0 * extent_1);
        // The index in dimension `d`, selected rather than read from an array
        // with an index known only at run time, which would put the array in
        // local memory
        const auto index = [index_0, index_1, index_2](const size_t d) {
          return d == 0 ? index_0 : (d == 1 ? index_1 : index_2);
        };
        const size_t row = index(dimension);
        const size_t matrix = one_matrix ? 0 : index(mode_dimension);
        // The source point with index 0 in `dimension`
        const size_t first_source_point =
            (dimension == 0 ? 0 : index_0) +
            source_extent_0 *
                ((dimension == 1 ? 0 : index_1) +
                 source_extent_1 * (dimension == 2 ? 0 : index_2));
        const size_t source_component =
            select_components ? source_components(component) : component;
        double result = 0.0;
        for (size_t column = 0; column < columns; ++column) {
          result += matrices(matrix, row, column) *
                    source(first_source_point + column * source_stride,
                           source_component, element);
        }
        if (scaled) {
          result *= scale(index(scale_dimension));
        }
        destination(point, component, element) = result;
      });
}

// The scratch memory per team that the kernel applying all stages of a
// `DeviceMatrixStages` may use, which all devices have
constexpr size_t max_fused_scratch_bytes = 49152;

// Apply all `stages` (with `number_of_stages`, acting in the dimensions
// `acted_on`) to the `source` with `source_extents`, writing the
// `destination` with `destination_extents`. Each team applies the stages to
// one component of one element at the points along the dimensions acted on
// (a subgrid), for one point in the other dimensions (a line), with the
// intermediate results in two scratch arrays of `max_subgrid_points`. Each
// result is the sum over the matrix columns in order, as `apply_in_dimension`
// computes it.
void apply_fused(
    const Kokkos::DefaultExecutionSpace& exec,
    const DeviceMatrixStages::View& destination,
    const DeviceMatrixStages::ConstView& source,
    const Kokkos::View<ApplyMatricesKokkos_detail::FusedStage*>& stages,
    const Kokkos::View<double*>& matrices, const Kokkos::View<double*>& scales,
    const size_t number_of_stages, const std::array<bool, 3>& acted_on,
    const Index<3>& source_extents, const Index<3>& destination_extents,
    const size_t max_subgrid_points) {
  using Policy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using Scratch =
      Kokkos::View<double*, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const size_t number_of_components = destination.extent(1);
  const size_t number_of_elements = source.extent(2);
  const Kokkos::Array<bool, 3> acted{acted_on[0], acted_on[1], acted_on[2]};
  const Kokkos::Array<size_t, 3> source_extent{
      source_extents[0], source_extents[1], source_extents[2]};
  const Kokkos::Array<size_t, 3> destination_extent{
      destination_extents[0], destination_extents[1], destination_extents[2]};
  size_t number_of_lines = 1;
  for (size_t d = 0; d < 3; ++d) {
    if (not gsl::at(acted_on, d)) {
      number_of_lines *= source_extents[d];
    }
  }
  constexpr bool on_host = std::is_same_v<Kokkos::DefaultExecutionSpace,
                                          Kokkos::DefaultHostExecutionSpace>;
  const size_t team_size =
      on_host ? 1
              : std::clamp(std::bit_ceil(max_subgrid_points), 32_st, 128_st);
  const size_t scratch_size = 2 * max_subgrid_points;
  Kokkos::parallel_for(
      "DeviceMatrixStages::apply_fused",
      Policy(exec,
             static_cast<int>(number_of_lines * number_of_components *
                              number_of_elements),
             static_cast<int>(team_size))
          .set_scratch_size(0,
                            Kokkos::PerTeam(Scratch::shmem_size(scratch_size))),
      KOKKOS_LAMBDA(const Policy::member_type& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const auto t = static_cast<size_t>(team.team_rank());
        const size_t line = league_rank % number_of_lines;
        const size_t component =
            (league_rank / number_of_lines) % number_of_components;
        const size_t element =
            league_rank / (number_of_lines * number_of_components);
        // The indices in the dimensions not acted on
        Kokkos::Array<size_t, 3> fixed{};
        size_t remainder = line;
        for (size_t d = 0; d < 3; ++d) {
          if (not acted[d]) {
            fixed[d] = remainder % source_extent[d];
            remainder /= source_extent[d];
          }
        }
        const Scratch scratch(team.team_scratch(0), scratch_size);
        // The point of the subgrid with `extents` at `index`, and the index of
        // the subgrid point `i`, with the fixed indices
        const auto subgrid_extents = [&acted](const auto& extents) {
          return Kokkos::Array<size_t, 3>{
              acted[0] ? static_cast<size_t>(extents[0]) : 1,
              acted[1] ? static_cast<size_t>(extents[1]) : 1,
              acted[2] ? static_cast<size_t>(extents[2]) : 1};
        };
        const auto index_of = [&acted, &fixed](
                                  const size_t i,
                                  const Kokkos::Array<size_t, 3>& extents) {
          const size_t i0 = i % extents[0];
          const size_t i1 = (i / extents[0]) % extents[1];
          const size_t i2 = i / (extents[0] * extents[1]);
          return Kokkos::Array<size_t, 3>{acted[0] ? i0 : fixed[0],
                                          acted[1] ? i1 : fixed[1],
                                          acted[2] ? i2 : fixed[2]};
        };
        // The entry `d` of `index`, selected rather than read with an index
        // known only at run time, which would put `index` in local memory
        const auto entry = [](const Kokkos::Array<size_t, 3>& index,
                              const size_t d) {
          return d == 0 ? index[0] : (d == 1 ? index[1] : index[2]);
        };
        const auto point_of = [](const Kokkos::Array<size_t, 3>& index,
                                 const auto& extents) {
          return index[0] +
                 static_cast<size_t>(extents[0]) *
                     (index[1] + static_cast<size_t>(extents[1]) * index[2]);
        };

        // The source on the subgrid
        const auto source_subgrid = subgrid_extents(source_extent);
        const size_t source_points =
            source_subgrid[0] * source_subgrid[1] * source_subgrid[2];
        for (size_t i = t; i < source_points; i += team_size) {
          scratch(i) =
              source(point_of(index_of(i, source_subgrid), source_extent),
                     component, element);
        }
        team.team_barrier();
        for (size_t s = 0; s < number_of_stages; ++s) {
          const ApplyMatricesKokkos_detail::FusedStage& stage = stages(s);
          const size_t input = (s % 2) * max_subgrid_points;
          const size_t output = ((s + 1) % 2) * max_subgrid_points;
          const auto input_subgrid = subgrid_extents(stage.source_extents);
          const auto output_subgrid =
              subgrid_extents(stage.destination_extents);
          const size_t output_points =
              output_subgrid[0] * output_subgrid[1] * output_subgrid[2];
          // The stride of the dimension in the input subgrid
          size_t stride = 1;
          if (stage.dimension == 1) {
            stride = input_subgrid[0];
          } else if (stage.dimension == 2) {
            stride = input_subgrid[0] * input_subgrid[1];
          }
          for (size_t i = t; i < output_points; i += team_size) {
            const auto index = index_of(i, output_subgrid);
            const size_t row = entry(index, stage.dimension);
            const size_t matrix =
                stage.one_matrix ? 0 : entry(index, stage.mode_dimension);
            // The input point with index 0 in the dimension
            const size_t i0 = i % output_subgrid[0];
            const size_t i1 = (i / output_subgrid[0]) % output_subgrid[1];
            const size_t i2 = i / (output_subgrid[0] * output_subgrid[1]);
            const size_t first =
                (stage.dimension == 0 ? 0 : i0) +
                input_subgrid[0] *
                    ((stage.dimension == 1 ? 0 : i1) +
                     input_subgrid[1] * (stage.dimension == 2 ? 0 : i2));
            const size_t matrix_row =
                stage.matrices + (matrix * stage.rows + row) * stage.columns;
            double result = 0.0;
            for (size_t column = 0; column < stage.columns; ++column) {
              result += matrices(matrix_row + column) *
                        scratch(input + first + column * stride);
            }
            if (stage.scaled) {
              result *=
                  scales(stage.scale + entry(index, stage.scale_dimension));
            }
            if (s + 1 == number_of_stages) {
              destination(point_of(index, destination_extent), component,
                          element) = result;
            } else {
              scratch(output + i) = result;
            }
          }
          team.team_barrier();
        }
      });
}

// Copy the `matrices` (all of the same size) to the device
Kokkos::View<double***, Kokkos::LayoutRight> device_matrices(
    const std::vector<Matrix>& matrices) {
  ASSERT(not matrices.empty(), "No matrices");
  const size_t rows = matrices.front().rows();
  const size_t columns = matrices.front().columns();
  Kokkos::View<double***, Kokkos::LayoutRight> result{
      "DeviceApplyMatrices matrices", matrices.size(), rows, columns};
  const auto host_result = Kokkos::create_mirror_view(result);
  for (size_t m = 0; m < matrices.size(); ++m) {
    if (matrices[m].rows() != rows or matrices[m].columns() != columns) {
      ERROR("The matrices must have the same size, but matrix 0 is "
            << rows << " x " << columns << " and matrix " << m << " is "
            << matrices[m].rows() << " x " << matrices[m].columns() << ".");
    }
    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = 0; j < columns; ++j) {
        host_result(m, i, j) = matrices[m](i, j);
      }
    }
  }
  Kokkos::deep_copy(result, host_result);
  return result;
}

// Make `buffer` hold at least `number_of_points` points, `number_of_components`
// components and `number_of_elements` elements, and return the part of it
// with these sizes
Kokkos::View<double***, Kokkos::LayoutStride> buffer_of_size(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<Kokkos::View<double***, Kokkos::LayoutLeft>*> buffer,
    const size_t number_of_points, const size_t number_of_components,
    const size_t number_of_elements) {
  if (buffer->extent(0) < number_of_points or
      buffer->extent(1) < number_of_components or
      buffer->extent(2) < number_of_elements) {
    *buffer = Kokkos::View<double***, Kokkos::LayoutLeft>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "DeviceMatrixStages buffer"),
        std::max(number_of_points, buffer->extent(0)),
        std::max(number_of_components, buffer->extent(1)),
        std::max(number_of_elements, buffer->extent(2))};
  }
  return Kokkos::subview(*buffer,
                         Kokkos::make_pair(size_t{0}, number_of_points),
                         Kokkos::make_pair(size_t{0}, number_of_components),
                         Kokkos::make_pair(size_t{0}, number_of_elements));
}
}  // namespace

DeviceApplyMatrices::DeviceApplyMatrices(
    const std::array<Matrix, 3>& matrices, const Index<3>& source_extents,
    const std::vector<size_t>& source_components)
    : source_extents_(source_extents), destination_extents_(source_extents) {
  if (not source_components.empty()) {
    source_components_ = Kokkos::View<size_t*>{
        "DeviceApplyMatrices source components", source_components.size()};
    const auto host_components = Kokkos::create_mirror_view(source_components_);
    for (size_t i = 0; i < source_components.size(); ++i) {
      host_components(i) = source_components[i];
    }
    Kokkos::deep_copy(source_components_, host_components);
  }
  for (size_t d = 0; d < 3; ++d) {
    const Matrix& matrix = gsl::at(matrices, d);
    gsl::at(is_identity_, d) = matrix.rows() == 0 and matrix.columns() == 0;
    if (gsl::at(is_identity_, d)) {
      continue;
    }
    if (matrix.columns() != source_extents[d]) {
      ERROR("The matrix in dimension " << d << " has " << matrix.columns()
                                       << " columns, but the source has "
                                       << source_extents[d]
                                       << " points in that dimension.");
    }
    destination_extents_[d] = matrix.rows();
    gsl::at(matrices_, d) = device_matrices({matrix});
  }
}

void DeviceApplyMatrices::apply(const Kokkos::DefaultExecutionSpace& exec,
                                const View& destination,
                                const ConstView& source) {
  ASSERT(source.extent(0) == source_extents_.product() and
             destination.extent(0) == destination_extents_.product() and
             (source_components_.extent(0) == 0
                  ? source.extent(1) == destination.extent(1)
                  : source_components_.extent(0) == destination.extent(1)) and
             source.extent(2) == destination.extent(2),
         "The source (" << source.extent(0) << " points, " << source.extent(1)
                        << " components, " << source.extent(2)
                        << " elements) and destination ("
                        << destination.extent(0) << " points, "
                        << destination.extent(1) << " components, "
                        << destination.extent(2)
                        << " elements) don't match the extents "
                        << source_extents_ << " and " << destination_extents_);
  std::array<size_t, 3> dimensions{};
  size_t number_of_dimensions = 0;
  for (size_t d = 0; d < 3; ++d) {
    if (not gsl::at(is_identity_, d)) {
      gsl::at(dimensions, number_of_dimensions++) = d;
    }
  }
  if (number_of_dimensions == 0) {
    ERROR("At least one matrix must not be the identity.");
  }
  const size_t number_of_components = destination.extent(1);
  const size_t number_of_elements = source.extent(2);
  // The intermediate results, after all but the last dimension
  Index<3> extents = source_extents_;
  for (size_t i = 0; i + 1 < number_of_dimensions; ++i) {
    extents[gsl::at(dimensions, i)] =
        destination_extents_[gsl::at(dimensions, i)];
    auto& buffer = gsl::at(buffers_, i);
    if (buffer.extent(0) != extents.product() or
        buffer.extent(1) < number_of_components or
        buffer.extent(2) < number_of_elements) {
      buffer = Kokkos::View<double***, Kokkos::LayoutLeft>{
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                             "DeviceApplyMatrices buffer"),
          extents.product(), number_of_components, number_of_elements};
    }
  }
  extents = source_extents_;
  for (size_t i = 0; i < number_of_dimensions; ++i) {
    const size_t d = gsl::at(dimensions, i);
    const bool first = i == 0;
    const bool last = i + 1 == number_of_dimensions;
    const auto buffer = [this, number_of_components,
                         number_of_elements](const size_t index) {
      return Kokkos::subview(gsl::at(buffers_, index), Kokkos::ALL(),
                             Kokkos::make_pair(size_t{0}, number_of_components),
                             Kokkos::make_pair(size_t{0}, number_of_elements));
    };
    if (first and last) {
      apply_in_dimension(exec, destination, source, gsl::at(matrices_, d), d,
                         extents, source_components_);
    } else if (first) {
      apply_in_dimension(exec, buffer(0), source, gsl::at(matrices_, d), d,
                         extents, source_components_);
    } else if (last) {
      apply_in_dimension(exec, destination, buffer(i - 1),
                         gsl::at(matrices_, d), d, extents, {});
    } else {
      apply_in_dimension(exec, buffer(i), buffer(i - 1), gsl::at(matrices_, d),
                         d, extents, {});
    }
    extents[d] = destination_extents_[d];
  }
}
DeviceMatrixStages::DeviceMatrixStages(const std::vector<Stage>& stages,
                                       const Index<3>& source_extents)
    : source_extents_(source_extents), destination_extents_(source_extents) {
  if (stages.empty()) {
    ERROR("DeviceMatrixStages needs at least one stage.");
  }
  for (size_t s = 0; s < stages.size(); ++s) {
    const Stage& stage = stages[s];
    if (stage.dimension > 2 or stage.matrices.empty()) {
      ERROR("Stage " << s << " acts in dimension " << stage.dimension
                     << " with " << stage.matrices.size()
                     << " matrices, but needs a dimension below 3 and at "
                        "least one matrix.");
    }
    const size_t columns = stage.matrices.front().columns();
    if (columns != destination_extents_[stage.dimension]) {
      ERROR("The matrices of stage "
            << s << " have " << columns << " columns, but the data has "
            << destination_extents_[stage.dimension] << " points in dimension "
            << stage.dimension << ".");
    }
    if (stage.matrices.size() > 1 and
        (not stage.mode_dimension.has_value() or
         *stage.mode_dimension == stage.dimension or
         *stage.mode_dimension > 2 or
         stage.matrices.size() !=
             destination_extents_[*stage.mode_dimension])) {
      ERROR("Stage " << s << " has " << stage.matrices.size()
                     << " matrices, which needs a mode dimension other than "
                        "the dimension "
                     << stage.dimension
                     << " with one point per matrix. The extents are "
                     << destination_extents_ << ".");
    }
    destination_extents_[stage.dimension] = stage.matrices.front().rows();
    if (not stage.scale.empty() and
        (stage.scale_dimension > 2 or
         stage.scale.size() != destination_extents_[stage.scale_dimension])) {
      ERROR("The scale of stage "
            << s << " has " << stage.scale.size()
            << " factors, but must have one per point in its dimension "
            << stage.scale_dimension << " of the extents "
            << destination_extents_ << ".");
    }
    DeviceStage device_stage{};
    device_stage.dimension = stage.dimension;
    device_stage.matrices = device_matrices(stage.matrices);
    device_stage.mode_dimension = stage.mode_dimension.value_or(0);
    if (not stage.scale.empty()) {
      device_stage.scale =
          Kokkos::View<double*>{"DeviceMatrixStages scale", stage.scale.size()};
      const auto host_scale = Kokkos::create_mirror_view(device_stage.scale);
      for (size_t i = 0; i < stage.scale.size(); ++i) {
        host_scale(i) = stage.scale[i];
      }
      Kokkos::deep_copy(device_stage.scale, host_scale);
    }
    device_stage.scale_dimension = stage.scale_dimension;
    stages_.push_back(std::move(device_stage));
  }

  // The stages for the kernel that applies all of them
  std::vector<ApplyMatricesKokkos_detail::FusedStage> fused(stages_.size());
  Index<3> extents = source_extents_;
  for (size_t s = 0; s < stages_.size(); ++s) {
    const DeviceStage& stage = stages_[s];
    auto& fused_stage = fused[s];
    gsl::at(acted_on_, stage.dimension) = true;
    for (size_t d = 0; d < 3; ++d) {
      fused_stage.source_extents[d] = static_cast<uint32_t>(extents[d]);
    }
    extents[stage.dimension] = stage.matrices.extent(1);
    for (size_t d = 0; d < 3; ++d) {
      fused_stage.destination_extents[d] = static_cast<uint32_t>(extents[d]);
    }
    fused_stage.dimension = static_cast<uint32_t>(stage.dimension);
    fused_stage.mode_dimension = static_cast<uint32_t>(stage.mode_dimension);
    fused_stage.scale_dimension = static_cast<uint32_t>(stage.scale_dimension);
    fused_stage.rows = static_cast<uint32_t>(stage.matrices.extent(1));
    fused_stage.columns = static_cast<uint32_t>(stage.matrices.extent(2));
    fused_stage.one_matrix = stage.matrices.extent(0) == 1;
    fused_stage.scaled = stage.scale.extent(0) != 0;
  }
  // The matrices and scales of all stages, one after the other
  size_t matrices_size = 0;
  size_t scales_size = 0;
  for (size_t s = 0; s < stages_.size(); ++s) {
    fused[s].matrices = matrices_size;
    fused[s].scale = scales_size;
    matrices_size += stages_[s].matrices.size();
    scales_size += stages_[s].scale.extent(0);
  }
  fused_matrices_ =
      Kokkos::View<double*>{"DeviceMatrixStages matrices", matrices_size};
  fused_scales_ = Kokkos::View<double*>{"DeviceMatrixStages scales",
                                        std::max(scales_size, 1_st)};
  for (size_t s = 0; s < stages_.size(); ++s) {
    const auto& stage = stages_[s];
    Kokkos::deep_copy(
        Kokkos::subview(
            fused_matrices_,
            Kokkos::make_pair(fused[s].matrices,
                              fused[s].matrices + stage.matrices.size())),
        Kokkos::View<const double*, Kokkos::MemoryTraits<Kokkos::Unmanaged>>{
            stage.matrices.data(), stage.matrices.size()});
    if (fused[s].scaled) {
      Kokkos::deep_copy(
          Kokkos::subview(
              fused_scales_,
              Kokkos::make_pair(fused[s].scale,
                                fused[s].scale + stage.scale.extent(0))),
          stage.scale);
    }
  }
  const auto subgrid_points = [this](const auto& stage_extents) {
    size_t result = 1;
    for (size_t d = 0; d < 3; ++d) {
      if (gsl::at(acted_on_, d)) {
        result *= stage_extents[d];
      }
    }
    return result;
  };
  for (const auto& fused_stage : fused) {
    max_subgrid_points_ = std::max(
        {max_subgrid_points_, subgrid_points(fused_stage.source_extents),
         subgrid_points(fused_stage.destination_extents)});
  }
  fused_stages_ = Kokkos::View<ApplyMatricesKokkos_detail::FusedStage*>{
      "DeviceMatrixStages fused stages", fused.size()};
  const auto host_fused = Kokkos::create_mirror_view(fused_stages_);
  for (size_t s = 0; s < fused.size(); ++s) {
    host_fused(s) = fused[s];
  }
  Kokkos::deep_copy(fused_stages_, host_fused);
}

void DeviceMatrixStages::apply(const Kokkos::DefaultExecutionSpace& exec,
                               const View& destination,
                               const ConstView& source) {
  ASSERT(source.extent(0) == source_extents_.product() and
             destination.extent(0) == destination_extents_.product() and
             source.extent(1) == destination.extent(1) and
             source.extent(2) == destination.extent(2),
         "The source (" << source.extent(0) << " points, " << source.extent(1)
                        << " components, " << source.extent(2)
                        << " elements) and destination ("
                        << destination.extent(0) << " points, "
                        << destination.extent(1) << " components, "
                        << destination.extent(2)
                        << " elements) don't match the extents "
                        << source_extents_ << " and " << destination_extents_);
  if (stages_.size() > 1 and
      2 * max_subgrid_points_ * sizeof(double) <= max_fused_scratch_bytes) {
    apply_fused(exec, destination, source, fused_stages_, fused_matrices_,
                fused_scales_, stages_.size(), acted_on_, source_extents_,
                destination_extents_, max_subgrid_points_);
    return;
  }
  const size_t number_of_components = destination.extent(1);
  const size_t number_of_elements = source.extent(2);
  // The number of points of the intermediate results in each buffer. The
  // buffers are allocated before any kernel is enqueued, so that none is
  // freed while a kernel may still read it.
  std::array<size_t, 2> buffer_points{};
  Index<3> extents = source_extents_;
  for (size_t s = 0; s + 1 < stages_.size(); ++s) {
    extents[stages_[s].dimension] = stages_[s].matrices.extent(1);
    gsl::at(buffer_points, s % 2) =
        std::max(gsl::at(buffer_points, s % 2), extents.product());
  }
  std::array<View, 2> buffers{};
  for (size_t b = 0; b < 2; ++b) {
    if (gsl::at(buffer_points, b) != 0) {
      gsl::at(buffers, b) = buffer_of_size(
          exec, make_not_null(&gsl::at(buffers_, b)), gsl::at(buffer_points, b),
          number_of_components, number_of_elements);
    }
  }
  extents = source_extents_;
  // The result of the previous stage
  View previous{};
  for (size_t s = 0; s < stages_.size(); ++s) {
    const DeviceStage& stage = stages_[s];
    Index<3> next_extents = extents;
    next_extents[stage.dimension] = stage.matrices.extent(1);
    View next = destination;
    if (s + 1 < stages_.size()) {
      next =
          Kokkos::subview(gsl::at(buffers, s % 2),
                          Kokkos::make_pair(size_t{0}, next_extents.product()),
                          Kokkos::ALL(), Kokkos::ALL());
    }
    if (s == 0) {
      apply_in_dimension(exec, next, source, stage.matrices, stage.dimension,
                         extents, {}, stage.mode_dimension, stage.scale,
                         stage.scale_dimension);
    } else {
      apply_in_dimension(exec, next, ConstView{previous}, stage.matrices,
                         stage.dimension, extents, {}, stage.mode_dimension,
                         stage.scale, stage.scale_dimension);
    }
    previous = next;
    extents = next_extents;
  }
}
#endif  // SPECTRE_KOKKOS
