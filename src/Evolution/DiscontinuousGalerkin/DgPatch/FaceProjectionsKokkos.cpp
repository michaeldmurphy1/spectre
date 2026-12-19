// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceProjectionsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeArray.hpp"

namespace evolution::dg::dg_patch {
namespace FaceProjections_detail {
namespace {
// Projects one component of one face (both stages) per team: the face's data
// is loaded into scratch memory, the first stage writes a second scratch
// array, and the second stage writes the destination, each result the sum
// over the matrix columns in order, as `DeviceMatrixStages` computes it
struct FusedProjection {
  using Member = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>::member_type;
  using Scratch =
      Kokkos::View<double*, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  // The value of the stage at the `point` after it, from the data `in`
  KOKKOS_FUNCTION double value(const Stage& stage, const Scratch& in,
                               const uint32_t point) const {
    if (stage.matrix < 0) {
      return in(point);
    }
    const uint32_t extent_0 = stage.destination_extents[0];
    const uint32_t index_0 = point % extent_0;
    const uint32_t index_1 = point / extent_0;
    const uint32_t source_extent_0 = stage.source_extents[0];
    const uint32_t columns = stage.source_extents[stage.dimension];
    const uint32_t row = stage.dimension == 0 ? index_0 : index_1;
    // The source point with index 0 in the stage's dimension, and the stride
    // of the dimension
    const uint32_t first =
        stage.dimension == 0 ? source_extent_0 * index_1 : index_0;
    const uint32_t stride = stage.dimension == 0 ? 1 : source_extent_0;
    const size_t matrix_row =
        static_cast<size_t>(stage.matrix) + static_cast<size_t>(row) * columns;
    double result = 0.0;
    for (uint32_t column = 0; column < columns; ++column) {
      result += matrices(matrix_row + column) * in(first + column * stride);
    }
    return result;
  }

  KOKKOS_FUNCTION void operator()(const Member& team) const {
    const auto league_rank = static_cast<size_t>(team.league_rank());
    const size_t component = league_rank % components;
    const size_t j = league_rank / components;
    const Stage& first = first_stages(j);
    const Stage& second = second_stages(j);
    const size_t source_element =
        source_elements.extent(0) == 0 ? j : source_elements(j);
    const size_t destination_element =
        destination_elements.extent(0) == 0 ? j : destination_elements(j);
    const Scratch in(team.team_scratch(0), scratch_points);
    const Scratch middle(team.team_scratch(0), scratch_points);
    Kokkos::parallel_for(
        Kokkos::TeamThreadRange(
            team, first.source_extents[0] * first.source_extents[1]),
        [&](const uint32_t p) {
          in(p) = source(p, component, source_element);
        });
    team.team_barrier();
    Kokkos::parallel_for(
        Kokkos::TeamThreadRange(
            team, first.destination_extents[0] * first.destination_extents[1]),
        [&](const uint32_t p) { middle(p) = value(first, in, p); });
    team.team_barrier();
    Kokkos::parallel_for(
        Kokkos::TeamThreadRange(team, second.destination_extents[0] *
                                          second.destination_extents[1]),
        [&](const uint32_t p) {
          if (adds.extent(0) > 0 and adds(j)) {
            destination(p, component, destination_element) +=
                value(second, middle, p);
          } else {
            destination(p, component, destination_element) =
                value(second, middle, p);
          }
        });
  }

  Kokkos::View<const Stage*> first_stages{};
  Kokkos::View<const Stage*> second_stages{};
  Kokkos::View<const double*> matrices{};
  DeviceFaceProjections::ConstView source{};
  Kokkos::View<const size_t*> source_elements{};
  DeviceFaceProjections::View destination{};
  Kokkos::View<const size_t*> destination_elements{};
  // Whether the result of each face is added to the destination (nonzero),
  // or empty if none is
  Kokkos::View<const char*> adds{};
  size_t components = 0;
  size_t scratch_points = 0;
};

void apply(const Kokkos::DefaultExecutionSpace& exec, const char* label,
           const FusedProjection& functor, const size_t number_of_faces) {
  if (number_of_faces == 0 or functor.components == 0) {
    return;
  }
  using Policy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  constexpr bool on_host = std::is_same_v<Kokkos::DefaultExecutionSpace,
                                          Kokkos::DefaultHostExecutionSpace>;
  // As `DeviceMatrixStages` chooses the teams of its fused kernel
  const size_t team_size =
      on_host ? 1
              : std::clamp(std::bit_ceil(functor.scratch_points), size_t{32},
                           size_t{128});
  Kokkos::parallel_for(
      label,
      Policy(exec, static_cast<int>(number_of_faces * functor.components),
             static_cast<int>(team_size))
          .set_scratch_size(
              0, Kokkos::PerTeam(2 * FusedProjection::Scratch::shmem_size(
                                         functor.scratch_points))),
      functor);
}

template <typename T>
Kokkos::View<const T*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                                 const std::vector<T>& values,
                                 const std::string& label) {
  const Kokkos::View<T*> result{Kokkos::view_alloc(exec, label), values.size()};
  const auto host = Kokkos::create_mirror_view(result);
  for (size_t i = 0; i < values.size(); ++i) {
    host(i) = values[i];
  }
  Kokkos::deep_copy(exec, result, host);
  // The host mirror is freed when this returns
  exec.fence("DeviceFaceProjections");
  return result;
}
}  // namespace
}  // namespace FaceProjections_detail

bool DeviceFaceProjections::supports(const Mesh<2>& face_mesh,
                                     const Mesh<2>& mortar_mesh) {
  return mortar_projection_matrices_in_dimensions(
             face_mesh, mortar_mesh, make_array<2>(Spectral::SegmentSize::Full))
      .has_value();
}

DeviceFaceProjections::DeviceFaceProjections(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Mesh<2>>& face_meshes,
    const std::vector<Mesh<2>>& mortar_meshes,
    const std::vector<MortarSize>& mortar_sizes,
    const std::vector<bool>& adds_corrections)
    : number_of_faces_(face_meshes.size()) {
  using FaceProjections_detail::Stage;
  if (mortar_meshes.size() != number_of_faces_ or
      (not mortar_sizes.empty() and mortar_sizes.size() != number_of_faces_) or
      (not adds_corrections.empty() and
       adds_corrections.size() != number_of_faces_)) {
    ERROR("Got " << mortar_meshes.size() << " mortar meshes, "
                 << mortar_sizes.size() << " mortar sizes and "
                 << adds_corrections.size() << " flags for " << number_of_faces_
                 << " faces");
  }
  // The offsets of the matrices of each (face mesh, mortar mesh, mortar
  // size): onto the mortar and back in each dimension, -1 for none
  std::vector<std::pair<std::tuple<Mesh<2>, Mesh<2>, MortarSize>,
                        std::array<int64_t, 4>>>
      offsets_of_meshes{};
  std::vector<double> matrices{};
  const auto append = [&matrices](const Matrix& matrix) -> int64_t {
    if (matrix.rows() == 0) {
      return -1;
    }
    const auto offset = static_cast<int64_t>(matrices.size());
    for (size_t row = 0; row < matrix.rows(); ++row) {
      for (size_t column = 0; column < matrix.columns(); ++column) {
        matrices.push_back(matrix(row, column));
      }
    }
    return offset;
  };
  std::array<std::vector<Stage>, 2> to_mortar_stages{};
  std::array<std::vector<Stage>, 2> from_mortar_stages{};
  for (size_t j = 0; j < number_of_faces_; ++j) {
    const Mesh<2>& face_mesh = face_meshes[j];
    const Mesh<2>& mortar_mesh = mortar_meshes[j];
    const MortarSize mortar_size =
        mortar_sizes.empty() ? make_array<2>(Spectral::SegmentSize::Full)
                             : mortar_sizes[j];
    const std::tuple meshes{face_mesh, mortar_mesh, mortar_size};
    auto found = std::ranges::find_if(
        offsets_of_meshes,
        [&meshes](const auto& entry) { return entry.first == meshes; });
    if (found == offsets_of_meshes.end()) {
      const auto in_dimensions = mortar_projection_matrices_in_dimensions(
          face_mesh, mortar_mesh, mortar_size);
      if (not in_dimensions.has_value()) {
        ERROR("The projections between the face mesh "
              << face_mesh << " and the mortar mesh " << mortar_mesh
              << " aren't tensor products");
      }
      offsets_of_meshes.emplace_back(
          meshes, std::array{append(in_dimensions->first[0]),
                             append(in_dimensions->first[1]),
                             append(in_dimensions->second[0]),
                             append(in_dimensions->second[1])});
      found = std::prev(offsets_of_meshes.end());
    }
    const auto& offsets = found->second;
    const auto n0 = static_cast<uint32_t>(face_mesh.extents(0));
    const auto n1 = static_cast<uint32_t>(face_mesh.extents(1));
    const auto m0 = static_cast<uint32_t>(mortar_mesh.extents(0));
    const auto m1 = static_cast<uint32_t>(mortar_mesh.extents(1));
    ASSERT((offsets[0] >= 0 or n0 == m0) and (offsets[1] >= 0 or n1 == m1),
           "The face mesh " << face_mesh << " and the mortar mesh "
                            << mortar_mesh
                            << " differ in a dimension without projection");
    to_mortar_stages[0].push_back(Stage{.source_extents = {n0, n1},
                                        .destination_extents = {m0, n1},
                                        .dimension = 0,
                                        .matrix = offsets[0]});
    to_mortar_stages[1].push_back(Stage{.source_extents = {m0, n1},
                                        .destination_extents = {m0, m1},
                                        .dimension = 1,
                                        .matrix = offsets[1]});
    from_mortar_stages[0].push_back(Stage{.source_extents = {m0, m1},
                                          .destination_extents = {n0, m1},
                                          .dimension = 0,
                                          .matrix = offsets[2]});
    from_mortar_stages[1].push_back(Stage{.source_extents = {n0, m1},
                                          .destination_extents = {n0, n1},
                                          .dimension = 1,
                                          .matrix = offsets[3]});
    // The data of the face before, between and after the stages
    max_points_ = std::max({max_points_, face_mesh.number_of_grid_points(),
                            mortar_mesh.number_of_grid_points(),
                            mortar_mesh.extents(0) * face_mesh.extents(1),
                            face_mesh.extents(0) * mortar_mesh.extents(1)});
    max_mortar_points_ =
        std::max(max_mortar_points_, mortar_mesh.number_of_grid_points());
    max_face_points_ =
        std::max(max_face_points_, face_mesh.number_of_grid_points());
  }
  for (size_t s = 0; s < 2; ++s) {
    gsl::at(to_mortar_stages_, s) = FaceProjections_detail::to_device(
        exec, gsl::at(to_mortar_stages, s), "DeviceFaceProjections stages");
    gsl::at(from_mortar_stages_, s) = FaceProjections_detail::to_device(
        exec, gsl::at(from_mortar_stages, s), "DeviceFaceProjections stages");
  }
  matrices_ = FaceProjections_detail::to_device(
      exec, matrices.empty() ? std::vector<double>{0.0} : matrices,
      "DeviceFaceProjections matrices");
  if (alg::any_of(adds_corrections, [](const bool add) { return add; })) {
    adds_ = FaceProjections_detail::to_device(
        exec,
        std::vector<char>(adds_corrections.begin(), adds_corrections.end()),
        "DeviceFaceProjections adds");
  }
}

void DeviceFaceProjections::to_mortars(
    const Kokkos::DefaultExecutionSpace& exec, const View& mortars,
    const ConstView& faces, const Kokkos::View<const size_t*>& slots) const {
  ASSERT(slots.extent(0) == number_of_faces_ and
             mortars.extent(2) == number_of_faces_ and
             mortars.extent(0) >= max_mortar_points_ and
             faces.extent(0) >= max_face_points_ and
             faces.extent(1) == mortars.extent(1),
         "The faces (" << faces.extent(0) << " points, " << faces.extent(1)
                       << " components), mortars (" << mortars.extent(0)
                       << " points, " << mortars.extent(1) << " components, "
                       << mortars.extent(2) << " elements) or slots ("
                       << slots.extent(0) << ") don't fit the projections of "
                       << number_of_faces_ << " faces");
  FaceProjections_detail::apply(exec, "DeviceFaceProjections::to_mortars",
                                FaceProjections_detail::FusedProjection{
                                    .first_stages = to_mortar_stages_[0],
                                    .second_stages = to_mortar_stages_[1],
                                    .matrices = matrices_,
                                    .source = faces,
                                    .source_elements = slots,
                                    .destination = mortars,
                                    .destination_elements = {},
                                    .components = mortars.extent(1),
                                    .scratch_points = max_points_},
                                number_of_faces_);
}

void DeviceFaceProjections::from_mortars(
    const Kokkos::DefaultExecutionSpace& exec, const View& faces,
    const Kokkos::View<const size_t*>& slots, const ConstView& mortars) const {
  ASSERT(slots.extent(0) == number_of_faces_ and
             mortars.extent(2) == number_of_faces_ and
             mortars.extent(0) >= max_mortar_points_ and
             faces.extent(0) >= max_face_points_ and
             faces.extent(1) == mortars.extent(1),
         "The faces (" << faces.extent(0) << " points, " << faces.extent(1)
                       << " components), mortars (" << mortars.extent(0)
                       << " points, " << mortars.extent(1) << " components, "
                       << mortars.extent(2) << " elements) or slots ("
                       << slots.extent(0) << ") don't fit the projections of "
                       << number_of_faces_ << " faces");
  FaceProjections_detail::apply(exec, "DeviceFaceProjections::from_mortars",
                                FaceProjections_detail::FusedProjection{
                                    .first_stages = from_mortar_stages_[0],
                                    .second_stages = from_mortar_stages_[1],
                                    .matrices = matrices_,
                                    .source = mortars,
                                    .source_elements = {},
                                    .destination = faces,
                                    .destination_elements = slots,
                                    .adds = adds_,
                                    .components = faces.extent(1),
                                    .scratch_points = max_points_},
                                number_of_faces_);
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
