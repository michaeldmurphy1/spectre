// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "Domain/Structure/Direction.hpp"
#include "NumericalAlgorithms/LinearOperators/LogicalDerivativeStagesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/ModalToNodalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/NodalToModalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::dg::dg_patch {
namespace FilterKokkos_detail {
namespace {
using Stage = DeviceMatrixStages::Stage;

// The index of the point (i, j, k) of the `extents`
size_t point_index(const Index<3>& extents, const std::array<size_t, 3>& i) {
  return i[0] + extents[0] * (i[1] + extents[1] * i[2]);
}

// The point of the `index` of the `extents`
std::array<size_t, 3> point(const Index<3>& extents, const size_t index) {
  return {{index % extents[0], (index / extents[0]) % extents[1],
           index / (extents[0] * extents[1])}};
}

// Applies the `filter` to the `probes` in batches of its number of
// components, and calls `use(probe, result)` with each result
template <typename Use>
void apply_in_batches(const Operator& filter,
                      const std::vector<DataVector>& probes, const Use& use) {
  const size_t batch_size = filter.number_of_components;
  ASSERT(batch_size > 0, "The filter acts on no components");
  for (size_t first = 0; first < probes.size(); first += batch_size) {
    const size_t last = std::min(first + batch_size, probes.size());
    const std::vector<DataVector> batch(
        probes.begin() + static_cast<std::ptrdiff_t>(first),
        probes.begin() + static_cast<std::ptrdiff_t>(last));
    const std::vector<DataVector> results = filter.apply(batch);
    for (size_t i = first; i < last; ++i) {
      use(i, results[i - first]);
    }
  }
}
}  // namespace

std::array<DimensionKind, 3> dimension_kinds(
    const Mesh<3>& mesh, const std::optional<Direction<3>>& direction) {
  std::array<DimensionKind, 3> result{};
  for (size_t d = 0; d < 3; ++d) {
    if (direction.has_value() and direction->dimension() == d) {
      gsl::at(result, d) = DimensionKind::Absent;
      continue;
    }
    // The face of a disk in the radial direction is a circle (see
    // `Mesh::on_interface`)
    const bool on_circle =
        direction.has_value() and
        mesh.basis(direction->dimension()) == Spectral::Basis::ZernikeB2;
    switch (mesh.basis(d)) {
      case Spectral::Basis::Legendre:
        [[fallthrough]];
      case Spectral::Basis::Chebyshev:
        [[fallthrough]];
      case Spectral::Basis::Fourier:
        gsl::at(result, d) = DimensionKind::Line;
        break;
      case Spectral::Basis::ZernikeB2:
        if (on_circle) {
          gsl::at(result, d) = DimensionKind::Line;
        } else {
          gsl::at(result, d) =
              mesh.quadrature(d) == Spectral::Quadrature::Equiangular
                  ? DimensionKind::DiskAngle
                  : DimensionKind::DiskRadius;
        }
        break;
      default:
        ERROR("DG patches can't filter the mesh "
              << mesh << " on the device (dimension " << d << ")");
    }
  }
  return result;
}

std::vector<Stage> filter_stages(const Operator& filter,
                                 const Index<3>& extents,
                                 const std::array<DimensionKind, 3>& kinds) {
  const size_t number_of_points = extents.product();
  std::vector<Stage> result{};
  // The lines: the filter of a delta function in the line times constants
  for (size_t d = 0; d < 3; ++d) {
    if (gsl::at(kinds, d) != DimensionKind::Line or extents[d] == 1) {
      continue;
    }
    std::vector<DataVector> probes(extents[d],
                                   DataVector{number_of_points, 0.0});
    for (size_t p = 0; p < number_of_points; ++p) {
      probes[gsl::at(point(extents, p), d)][p] = 1.0;
    }
    Matrix matrix(extents[d], extents[d]);
    apply_in_batches(
        filter, probes, [&](const size_t column, const DataVector& filtered) {
          std::array<size_t, 3> i{};
          for (size_t row = 0; row < extents[d]; ++row) {
            gsl::at(i, d) = row;
            matrix(row, column) = filtered[point_index(extents, i)];
          }
        });
    result.push_back(Stage{d, {std::move(matrix)}});
  }

  // The disk: transform to Fourier modes in the angle, apply a radial matrix
  // for each mode, and transform back. The matrix of a mode is the filter of
  // a delta function in the radius times the mode (times constants), in modal
  // space.
  const auto radius = std::ranges::find(kinds, DimensionKind::DiskRadius);
  const auto angle = std::ranges::find(kinds, DimensionKind::DiskAngle);
  if ((radius == kinds.end()) != (angle == kinds.end())) {
    ERROR("A disk needs both a radial and an angular dimension");
  }
  if (radius != kinds.end()) {
    const auto r = static_cast<size_t>(std::distance(kinds.begin(), radius));
    const auto phi = static_cast<size_t>(std::distance(kinds.begin(), angle));
    const size_t number_of_radii = extents[r];
    const size_t number_of_angles = extents[phi];
    const Matrix& to_modes =
        Spectral::nodal_to_modal_matrix<Spectral::Basis::Fourier,
                                        Spectral::Quadrature::Equiangular>(
            number_of_angles);
    const Matrix& from_modes =
        Spectral::modal_to_nodal_matrix<Spectral::Basis::Fourier,
                                        Spectral::Quadrature::Equiangular>(
            number_of_angles);
    // The probe of radius `i` and mode `m` is at `m * number_of_radii + i`
    std::vector<DataVector> probes(number_of_radii * number_of_angles,
                                   DataVector{number_of_points, 0.0});
    for (size_t p = 0; p < number_of_points; ++p) {
      const auto i = point(extents, p);
      for (size_t m = 0; m < number_of_angles; ++m) {
        probes[m * number_of_radii + gsl::at(i, r)][p] =
            from_modes(gsl::at(i, phi), m);
      }
    }
    std::vector<Matrix> radial(number_of_angles,
                               Matrix(number_of_radii, number_of_radii));
    apply_in_batches(
        filter, probes, [&](const size_t probe, const DataVector& filtered) {
          const size_t m = probe / number_of_radii;
          const size_t column = probe % number_of_radii;
          std::array<size_t, 3> i{};
          for (size_t row = 0; row < number_of_radii; ++row) {
            gsl::at(i, r) = row;
            double mode_value = 0.0;
            for (size_t q = 0; q < number_of_angles; ++q) {
              gsl::at(i, phi) = q;
              mode_value += to_modes(m, q) * filtered[point_index(extents, i)];
            }
            radial[m](row, column) = mode_value;
          }
        });
    result.push_back(Stage{phi, {to_modes}});
    result.push_back(Stage{r, std::move(radial), phi});
    result.push_back(Stage{phi, {from_modes}});
  }
  return result;
}

DataVector apply_stages(const std::vector<Stage>& stages,
                        const Index<3>& extents, const DataVector& data) {
  DataVector result = data;
  Index<3> current_extents = extents;
  for (const Stage& stage : stages) {
    const size_t d = stage.dimension;
    Index<3> new_extents = current_extents;
    new_extents[d] = stage.matrices.front().rows();
    DataVector next{new_extents.product(), 0.0};
    for (size_t p = 0; p < next.size(); ++p) {
      const auto i = point(new_extents, p);
      const Matrix& matrix =
          stage.mode_dimension.has_value()
              ? stage.matrices[gsl::at(i, *stage.mode_dimension)]
              : stage.matrices.front();
      std::array<size_t, 3> source = i;
      double value = 0.0;
      for (size_t k = 0; k < current_extents[d]; ++k) {
        gsl::at(source, d) = k;
        value += matrix(gsl::at(i, d), k) *
                 result[point_index(current_extents, source)];
      }
      if (not stage.scale.empty()) {
        value *= stage.scale[gsl::at(i, stage.scale_dimension)];
      }
      next[p] = value;
    }
    result = std::move(next);
    current_extents = new_extents;
  }
  return result;
}

DataVector random_values(const size_t number_of_points, const size_t seed) {
  std::mt19937 generator{static_cast<std::mt19937::result_type>(seed)};
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  DataVector result{number_of_points};
  for (double& value : result) {
    value = distribution(generator);
  }
  return result;
}

void check_stages(const std::vector<Stage>& stages, const Index<3>& extents,
                  const DataVector& data, const DataVector& expected,
                  const std::string& filter_name, const std::string& where) {
  const DataVector on_device = apply_stages(stages, extents, data);
  const double scale = std::max(1.0, max(abs(expected)));
  const double difference = max(abs(on_device - expected));
  if (difference > 1.0e-12 * scale) {
    ERROR("The filter " << filter_name << " " << where
                        << " isn't a product of operators in each line and "
                           "disk of the mesh that keep constants, as DG "
                           "patches need: the extracted operator differs from "
                           "the filter by "
                        << difference << " on random data.");
  }
}

namespace {
// A batch of elements in a buffer of the filter, and kernels that move
// elements between batches. (Free functions, since nvcc doesn't allow device
// lambdas in private member functions.)
using Buffer = Kokkos::View<double***, Kokkos::LayoutLeft,
                            Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

void gather(const Kokkos::DefaultExecutionSpace& exec,
            const Buffer& destination, const DeviceFilter::View& source,
            const Kokkos::View<const size_t*>& slots) {
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::DeviceFilter::gather",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>{
          exec,
          {0, 0, 0},
          {destination.extent(0), destination.extent(1),
           destination.extent(2)}},
      KOKKOS_LAMBDA(const size_t p, const size_t c, const size_t e) {
        destination(p, c, e) = source(p, c, slots(e));
      });
}

void scatter(const Kokkos::DefaultExecutionSpace& exec,
             const DeviceFilter::View& destination, const Buffer& source,
             const std::optional<Kokkos::View<const size_t*>>& slots) {
  const auto range =
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>{
          exec,
          {0, 0, 0},
          {source.extent(0), source.extent(1), source.extent(2)}};
  if (not slots.has_value()) {
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceFilter::copy", range,
        KOKKOS_LAMBDA(const size_t p, const size_t c, const size_t e) {
          destination(p, c, e) = source(p, c, e);
        });
    return;
  }
  const Kokkos::View<const size_t*>& element_slots = *slots;
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::DeviceFilter::scatter", range,
      KOKKOS_LAMBDA(const size_t p, const size_t c, const size_t e) {
        destination(p, c, element_slots(e)) = source(p, c, e);
      });
}

// Each team filters a component of an element in scratch memory (see
// `DeviceFiltersOfSeveralMeshes`)
struct FilterOfSeveralMeshes {
  using Member = PartialDerivativesKokkos_detail::Member;
  using ScratchView = PartialDerivativesKokkos_detail::ScratchView;

  KOKKOS_FUNCTION void operator()(const Member& team) const {
    const auto league_rank = static_cast<size_t>(team.league_rank());
    const size_t c = league_rank % number_of_components;
    const size_t k = league_rank / number_of_components;
    const size_t slot = slots(k);
    const auto& filter_stages = stages(filter_of_element(k));
    const uint32_t points = filter_stages.number_of_points;
    const ScratchView source =
        PartialDerivativesKokkos_detail::scratch_buffer(team, level, points);
    const ScratchView buffer_0 =
        PartialDerivativesKokkos_detail::scratch_buffer(
            team, level, filter_stages.buffer_points);
    const ScratchView buffer_1 =
        PartialDerivativesKokkos_detail::scratch_buffer(
            team, level, filter_stages.buffer_points);
    const ScratchView result =
        PartialDerivativesKokkos_detail::scratch_buffer(team, level, points);
    // In the volume, the element's grid points among all grid points; on a
    // face, the first points of the element's padded face
    const size_t offset = volume ? offsets(slot) : 0;
    const size_t element = volume ? 0 : slot;
    Kokkos::parallel_for(
        Kokkos::TeamThreadRange(team, points),
        [&](const uint32_t p) { source(p) = data(offset + p, c, element); });
    team.team_barrier();
    PartialDerivativesKokkos_detail::logical_derivative(
        team, filter_stages, matrices, 0, source, buffer_0, buffer_1, result);
    Kokkos::parallel_for(
        Kokkos::TeamThreadRange(team, points),
        [&](const uint32_t p) { data(offset + p, c, element) = result(p); });
  }

  size_t number_of_components{};
  int level{};
  bool volume{};
  Kokkos::View<const size_t*> slots{};
  Kokkos::View<const uint32_t*> filter_of_element{};
  Kokkos::View<const size_t*> offsets{};
  Kokkos::View<const PartialDerivativesKokkos_detail::MeshStages*> stages{};
  Kokkos::View<const double*> matrices{};
  Kokkos::View<double***, Kokkos::LayoutStride> data{};
};
}  // namespace
}  // namespace FilterKokkos_detail

DeviceFilter::DeviceFilter(
    const Mesh<3>& mesh, const std::vector<Direction<3>>& face_directions,
    const std::optional<std::vector<DeviceMatrixStages::Stage>>& volume_stages,
    const std::optional<std::vector<std::vector<DeviceMatrixStages::Stage>>>&
        face_stages,
    const Schedule schedule, std::vector<size_t> slots,
    const size_t number_of_elements)
    : schedule_(schedule),
      volume_stages_(volume_stages),
      face_stages_(face_stages),
      slots_(std::move(slots)) {
  if (volume_stages.has_value()) {
    volume_.emplace(*volume_stages, mesh.extents());
  }
  if (face_stages.has_value()) {
    ASSERT(face_stages->size() == face_directions.size(),
           "Got the stages of " << face_stages->size() << " faces instead of "
                                << face_directions.size());
    for (size_t face = 0; face < face_directions.size(); ++face) {
      Index<3> face_extents = mesh.extents();
      face_extents[face_directions[face].dimension()] = 1;
      faces_.emplace_back((*face_stages)[face], face_extents);
    }
  }
  if (slots_.size() != number_of_elements) {
    device_slots_ = Kokkos::View<size_t*>{"DeviceFilter slots", slots_.size()};
    const auto host_slots = Kokkos::create_mirror_view(device_slots_);
    for (size_t i = 0; i < slots_.size(); ++i) {
      host_slots(i) = slots_[i];
    }
    Kokkos::deep_copy(device_slots_, host_slots);
  }
}

bool DeviceFilter::filters_volume(const bool step_complete) const {
  return volume_.has_value() and (schedule_.volume_on_substep or
                                  (step_complete and schedule_.volume_on_step));
}

bool DeviceFilter::filters_faces(const bool step_complete) const {
  return not faces_.empty() and
         (schedule_.boundary_on_substep or
          (step_complete and schedule_.boundary_on_step));
}

void DeviceFilter::apply_in_volume(const Kokkos::DefaultExecutionSpace& exec,
                                   const View& variables) {
  ASSERT(volume_.has_value(), "The filter doesn't act in the volume");
  apply(exec, *volume_, variables);
}

void DeviceFilter::apply_on_face(const Kokkos::DefaultExecutionSpace& exec,
                                 const size_t face, const View& corrections) {
  ASSERT(face < faces_.size(), "The filter doesn't act on the face " << face);
  apply(exec, faces_[face], corrections);
}

void DeviceFilter::apply(const Kokkos::DefaultExecutionSpace& exec,
                         DeviceMatrixStages& stages, const View& data) {
  const size_t number_of_points = data.extent(0);
  const size_t number_of_components = data.extent(1);
  const size_t number_of_slots = slots_.size();
  const size_t size = number_of_points * number_of_components * number_of_slots;
  const bool subset = device_slots_.extent(0) > 0;
  const size_t number_of_buffers = subset ? 2 : 1;
  for (size_t b = 0; b < number_of_buffers; ++b) {
    if (gsl::at(buffers_, b).extent(0) < size) {
      gsl::at(buffers_, b) = Kokkos::View<double*>{
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                             "DeviceFilter buffer"),
          size};
    }
  }
  const FilterKokkos_detail::Buffer filtered{
      gsl::at(buffers_, 0).data(), number_of_points, number_of_components,
      number_of_slots};
  if (not subset) {
    stages.apply(exec, filtered, data);
    FilterKokkos_detail::scatter(exec, data, filtered, std::nullopt);
    return;
  }
  const FilterKokkos_detail::Buffer gathered{
      gsl::at(buffers_, 1).data(), number_of_points, number_of_components,
      number_of_slots};
  FilterKokkos_detail::gather(exec, gathered, data, device_slots_);
  stages.apply(exec, filtered, gathered);
  FilterKokkos_detail::scatter(exec, data, filtered, device_slots_);
}
DeviceFiltersOfSeveralMeshes::DeviceFiltersOfSeveralMeshes(
    const Kokkos::DefaultExecutionSpace& exec, const PatchMeshes& meshes,
    const std::vector<Direction<3>>& face_directions,
    const std::vector<const DeviceFilter*>& filters,
    const std::vector<size_t>& mesh_indices) {
  using PartialDerivativesKokkos_detail::MeshStages;
  using PartialDerivativesKokkos_detail::stage_sequence;
  ASSERT(filters.size() == mesh_indices.size() and not filters.empty(),
         "Got " << filters.size() << " filters of " << mesh_indices.size()
                << " meshes");
  schedule_ = filters.front()->schedule();
  // The filtered elements and the filter of each
  std::vector<size_t> slots{};
  std::vector<uint32_t> filter_of_element{};
  for (size_t k = 0; k < filters.size(); ++k) {
    const size_t first_slot = meshes.first_slot(mesh_indices[k]);
    for (const size_t local_slot : filters[k]->slots()) {
      slots.push_back(first_slot + local_slot);
      filter_of_element.push_back(static_cast<uint32_t>(k));
    }
  }
  const auto to_device = [&exec]<typename T>(const std::vector<T>& values,
                                             const std::string& label) {
    Kokkos::View<T*> result{Kokkos::view_alloc(exec, label), values.size()};
    const auto host = Kokkos::create_mirror_view(result);
    for (size_t i = 0; i < values.size(); ++i) {
      host(i) = values[i];
    }
    Kokkos::deep_copy(exec, result, host);
    exec.fence("DeviceFiltersOfSeveralMeshes");
    return result;
  };
  slots_ = to_device(slots, "DeviceFiltersOfSeveralMeshes slots");
  filter_of_element_ =
      to_device(filter_of_element, "DeviceFiltersOfSeveralMeshes filters");
  offsets_ = meshes.device_tables().offsets;
  // The stages of each filter on its mesh's extents (or faces)
  const auto make_operator =
      [&](const auto& stages_of_filter,
          const std::optional<size_t>& face) -> Operator {
    std::vector<MeshStages> stages{};
    std::vector<double> data{};
    Operator result{};
    for (size_t k = 0; k < filters.size(); ++k) {
      Index<3> extents = meshes.mesh(mesh_indices[k]).extents();
      if (face.has_value()) {
        extents[face_directions[*face].dimension()] = 1;
      }
      stages.push_back(stage_sequence(stages_of_filter(*filters[k]), extents,
                                      make_not_null(&data)));
      result.buffer_points =
          std::max(result.buffer_points, stages.back().buffer_points);
    }
    result.stages = to_device(stages, "DeviceFiltersOfSeveralMeshes stages");
    result.data = to_device(data, "DeviceFiltersOfSeveralMeshes data");
    return result;
  };
  if (filters.front()->volume_stages().has_value()) {
    volume_ = make_operator(
        [](const DeviceFilter& filter) -> const auto& {
          return *filter.volume_stages();
        },
        std::nullopt);
  }
  if (filters.front()->face_stages().has_value()) {
    for (size_t face = 0; face < face_directions.size(); ++face) {
      faces_.push_back(make_operator(
          [face](const DeviceFilter& filter) -> const auto& {
            return (*filter.face_stages())[face];
          },
          face));
    }
  }
}

bool DeviceFiltersOfSeveralMeshes::filters_volume(
    const bool step_complete) const {
  return volume_.has_value() and (schedule_.volume_on_substep or
                                  (step_complete and schedule_.volume_on_step));
}

bool DeviceFiltersOfSeveralMeshes::filters_faces(
    const bool step_complete) const {
  return not faces_.empty() and
         (schedule_.boundary_on_substep or
          (step_complete and schedule_.boundary_on_step));
}

void DeviceFiltersOfSeveralMeshes::apply_in_volume(
    const Kokkos::DefaultExecutionSpace& exec, const View& variables) const {
  ASSERT(volume_.has_value(), "The filter doesn't act in the volume");
  apply(exec, *volume_, variables, true);
}

void DeviceFiltersOfSeveralMeshes::apply_on_face(
    const Kokkos::DefaultExecutionSpace& exec, const size_t face,
    const View& corrections) const {
  ASSERT(face < faces_.size(), "The filter doesn't act on the face " << face);
  apply(exec, faces_[face], corrections, false);
}

void DeviceFiltersOfSeveralMeshes::apply(
    const Kokkos::DefaultExecutionSpace& exec, const Operator& filter_operator,
    const View& data, const bool volume) const {
  const size_t number_of_components = data.extent(1);
  const size_t number_of_elements = slots_.extent(0);
  if (number_of_elements == 0) {
    return;
  }
  const auto [policy, level] = PartialDerivativesKokkos_detail::team_policy(
      exec, number_of_components * number_of_elements,
      filter_operator.buffer_points, DerivativeScratch::Automatic, 4);
  Kokkos::parallel_for(
      "DeviceFiltersOfSeveralMeshes", policy,
      FilterKokkos_detail::FilterOfSeveralMeshes{
          .number_of_components = number_of_components,
          .level = level,
          .volume = volume,
          .slots = slots_,
          .filter_of_element = filter_of_element_,
          .offsets = offsets_,
          .stages = filter_operator.stages,
          .matrices = filter_operator.data,
          .data = data});
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
