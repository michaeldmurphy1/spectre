// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/LtsFacesKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/MatrixProductsKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/None.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "Time/SelfStart.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::dg::dg_patch {
namespace DgPatchFaces_detail {
// The products of `apply_matrix_products` that project the packaged data of
// faces (one product per face, in the `slots` of the padded `faces`) onto
// their mortars (padded `mortars`), with column-major matrices at the
// `offsets`
struct ProjectOntoMortars {
  Kokkos::View<const size_t*> slots;
  Kokkos::View<const size_t*> face_points;
  Kokkos::View<const size_t*> mortar_points;
  Kokkos::View<const size_t*> offsets;
  Kokkos::View<const double*> matrices;
  Kokkos::View<const double***, Kokkos::LayoutStride> faces;
  Kokkos::View<double***, Kokkos::LayoutStride> mortars;

  KOKKOS_FUNCTION size_t rows(const size_t p) const { return mortar_points(p); }
  KOKKOS_FUNCTION size_t columns(const size_t p) const {
    return face_points(p);
  }
  KOKKOS_FUNCTION double matrix(const size_t p, const size_t i,
                                const size_t k) const {
    return matrices(offsets(p) + k * mortar_points(p) + i);
  }
  KOKKOS_FUNCTION double x(const size_t p, const size_t k,
                           const size_t c) const {
    return faces(k, c, slots(p));
  }
  KOKKOS_FUNCTION void store(const size_t p, const size_t i, const size_t c,
                             const double value) const {
    mortars(i, c, p) = value;
  }
};

// The products that project corrections on the mortars back onto the faces
struct ProjectFromMortars {
  Kokkos::View<const size_t*> slots;
  Kokkos::View<const size_t*> face_points;
  Kokkos::View<const size_t*> mortar_points;
  Kokkos::View<const size_t*> offsets;
  Kokkos::View<const double*> matrices;
  Kokkos::View<const double***, Kokkos::LayoutStride> mortars;
  Kokkos::View<double***, Kokkos::LayoutStride> faces;

  KOKKOS_FUNCTION size_t rows(const size_t p) const { return face_points(p); }
  KOKKOS_FUNCTION size_t columns(const size_t p) const {
    return mortar_points(p);
  }
  KOKKOS_FUNCTION double matrix(const size_t p, const size_t i,
                                const size_t k) const {
    return matrices(offsets(p) + k * face_points(p) + i);
  }
  KOKKOS_FUNCTION double x(const size_t p, const size_t k,
                           const size_t c) const {
    return mortars(k, c, p);
  }
  KOKKOS_FUNCTION void store(const size_t p, const size_t i, const size_t c,
                             const double value) const {
    faces(i, c, slots(p)) = value;
  }
};
}  // namespace DgPatchFaces_detail

template <typename PackagedTags, typename CorrectionTags>
DgPatchFaces<PackagedTags, CorrectionTags>::DgPatchFaces(
    const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch,
    const DgPatchElements& elements,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const std::vector<std::array<size_t, 3>>& initial_extents,
    const Spectral::Quadrature quadrature,
    const std::vector<std::unique_ptr<Filters::Filter<3, CorrectionTags>>>&
        filters,
    const MakeShellFilter& make_shell_filter, BoundaryTerms boundary_terms,
    const SetUpFdFaces& set_up_fd_faces)
    : boundary_terms_(std::move(boundary_terms)) {
  const auto& meshes = elements.meshes();
  const size_t number_of_elements = elements.number_of_elements();

  // The elements with each filter, in the order the filters first appear,
  // without the filters that never act
  using FilterTags = CorrectionTags;
  if (filters.size() != number_of_elements) {
    ERROR("Got the filters of " << filters.size() << " elements instead of "
                                << number_of_elements);
  }
  std::vector<
      std::pair<std::pair<const Filters::Filter<3, FilterTags>*, size_t>,
                std::vector<size_t>>>
      filter_groups{};
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    const auto& filter = *filters[slot];
    if (dynamic_cast<const Filters::None<3, FilterTags>*>(&filter) != nullptr or
        [&filter]() {
          const auto schedule = DeviceFilter::schedule_of(filter);
          return not(schedule.volume_on_substep or
                     schedule.volume_step_period.has_value() or
                     schedule.boundary_on_substep or
                     schedule.boundary_step_period.has_value());
        }()) {
      continue;
    }
    // Groups of the same filter and mesh, with the slots of the elements
    // in that mesh's segment of the data
    const size_t mesh_index = meshes.mesh_of_slot(slot);
    const size_t local_slot = slot - meshes.first_slot(mesh_index);
    const auto group =
        std::find_if(filter_groups.begin(), filter_groups.end(),
                     [&filter, mesh_index](const auto& filter_and_slots) {
                       return filter_and_slots.first.first->is_equal(filter) and
                              filter_and_slots.first.second == mesh_index;
                     });
    if (group == filter_groups.end()) {
      filter_groups.emplace_back(std::pair{&filter, mesh_index},
                                 std::vector<size_t>{local_slot});
    } else {
      group->second.push_back(local_slot);
    }
  }
  // The filter of each of the `filters_`
  std::vector<const Filters::Filter<3, FilterTags>*> filter_of_device_filters{};
  for (auto& [filter_and_mesh, slots] : filter_groups) {
    const auto& [filter, mesh_index] = filter_and_mesh;
    if (const auto* const shell =
            dynamic_cast<const Filters::SphericalShell<FilterTags>*>(filter);
        shell != nullptr) {
      shell_filters_.push_back(make_shell_filter(
          exec, *shell, meshes.mesh(mesh_index), elements.face_directions(),
          std::move(slots), meshes.number_of_slots(mesh_index)));
      shell_filter_meshes_.push_back(mesh_index);
    } else {
      filters_.push_back(evolution::dg::dg_patch::make_device_filter(
          *filter, meshes.mesh(mesh_index), elements.face_directions(),
          std::move(slots), meshes.number_of_slots(mesh_index)));
      filter_meshes_.push_back(mesh_index);
      filter_of_device_filters.push_back(filter);
    }
  }
  // With several meshes, the filters of the same filter on all meshes
  if (elements.has_several_meshes()) {
    std::vector<bool> done(filters_.size(), false);
    for (size_t k = 0; k < filters_.size(); ++k) {
      if (done[k]) {
        continue;
      }
      std::vector<const evolution::dg::dg_patch::DeviceFilter*> same_filter{};
      std::vector<size_t> mesh_indices{};
      for (size_t j = k; j < filters_.size(); ++j) {
        if (not done[j] and filter_of_device_filters[j]->is_equal(
                                *filter_of_device_filters[k])) {
          same_filter.push_back(&filters_[j]);
          mesh_indices.push_back(filter_meshes_[j]);
          done[j] = true;
        }
      }
      several_meshes_filters_.emplace_back(
          exec, meshes, elements.face_directions(), same_filter, mesh_indices);
    }
  }

  // The faces
  std::vector<std::pair<size_t, Direction<3>>> nonconforming_and_fd_faces{};
  for (const auto& [slot, face] : elements.nonconforming_and_fd_faces()) {
    nonconforming_and_fd_faces.emplace_back(slot,
                                            elements.face_directions()[face]);
  }
  // The faces with FD and non-conforming neighbors, which exchange their data
  // with them in device memory and reconstruct or interpolate it there
  std::vector<Mesh<3>> slot_meshes(number_of_elements);
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    slot_meshes[slot] = meshes.slot_mesh(slot);
  }
  nonconforming_and_fd_faces_ =
      evolution::dg::dg_patch::NonconformingAndFdFaces{
          domain,
          patch_table,
          elements.elements(),
          slot_meshes,
          nonconforming_and_fd_faces,
          initial_refinement_levels,
          initial_extents,
          quadrature};
  // The system's faces with FD neighbors
  std::vector<size_t> fd_neighbor_patches{};
  if (set_up_fd_faces) {
    fd_neighbor_patches = set_up_fd_faces(nonconforming_and_fd_faces_);
  }
  {
    std::vector<evolution::dg::dg_patch::DeviceInterpolatedFaces::Face>
        interpolated{};
    for (size_t f = 0; f < nonconforming_and_fd_faces_.size(); ++f) {
      if (nonconforming_and_fd_faces_.interpolates_neighbor(f)) {
        interpolating_faces_.push_back(f);
        interpolated.push_back(
            {.direction = elements.nonconforming_and_fd_faces()[f].second,
             .slot = elements.nonconforming_and_fd_faces()[f].first,
             .matrix = nonconforming_and_fd_faces_.interpolation_matrix(f)});
      }
    }
    if (not interpolated.empty()) {
      interpolated_faces_ = evolution::dg::dg_patch::DeviceInterpolatedFaces{
          exec, interpolated, elements.face_directions().size(),
          PackagedData::number_of_independent_components};
    }
  }
  // The faces of non-conforming interfaces exchanged in device memory
  {
    using NonconformingFaces =
        evolution::dg::dg_patch::DeviceNonconformingFaces;
    std::vector<NonconformingFaces::InterpolatingFace> interpolating{};
    std::vector<NonconformingFaces::AveragingFace> averaging{};
    for (size_t f = 0; f < nonconforming_and_fd_faces_.size(); ++f) {
      if (nonconforming_and_fd_faces_.neighbor_is_fd(f)) {
        continue;
      }
      const auto [slot, face] = elements.nonconforming_and_fd_faces()[f];
      const Element<3>& element = elements.elements()[slot];
      const Direction<3>& direction = elements.face_directions()[face];
      const auto& neighbors = element.neighbors().at(direction);
      // The points of the face, at the first of its (padded) points
      const size_t points = meshes.slot_mesh(slot)
                                .slice_away(direction.dimension())
                                .number_of_grid_points();
      // The neighbor's face, by its direction and element
      const auto neighbor_face = [&](const ElementId<3>& neighbor) {
        return std::pair{patch_table.location(neighbor).patch,
                         DirectionalId<3>{neighbors.orientation(neighbor)(
                                              direction.opposite()),
                                          neighbor}};
      };
      if (nonconforming_and_fd_faces_.averages_neighbors(f)) {
        auto& averaging_face =
            averaging.emplace_back(NonconformingFaces::AveragingFace{
                .face = face,
                .slot = slot,
                .id = DirectionalId<3>{direction, element.id()},
                .neighbors = {},
                .points = points});
        for (const auto& neighbor : neighbors) {
          averaging_face.neighbors.push_back(neighbor_face(neighbor));
        }
      } else {
        const auto [neighbor_patch, neighbor_id] =
            neighbor_face(*neighbors.begin());
        interpolating.push_back(NonconformingFaces::InterpolatingFace{
            .face = face,
            .slot = slot,
            .id = DirectionalId<3>{direction, element.id()},
            .neighbor_patch = neighbor_patch,
            .neighbor = neighbor_id,
            .interpolated = static_cast<size_t>(
                std::distance(interpolating_faces_.begin(),
                              std::ranges::find(interpolating_faces_, f))),
            .to_neighbor = nonconforming_and_fd_faces_.matrix_to_neighbor(f),
            .neighbor_points = nonconforming_and_fd_faces_.neighbor_points(f),
            .neighbor_interpolates =
                nonconforming_and_fd_faces_.neighbor_interpolates(f),
            .points = points});
      }
    }
    // The points of the (padded) faces in each direction
    std::vector<size_t> face_points{};
    for (const auto& direction : elements.face_directions()) {
      face_points.push_back(number_of_elements == 0
                                ? 0
                                : meshes.face_points(direction.dimension()));
    }
    nonconforming_faces_ =
        NonconformingFaces{exec,
                           patch,
                           face_points,
                           PackagedData::number_of_independent_components,
                           std::move(interpolating),
                           std::move(averaging),
                           interpolated_faces_};
  }
  const auto& face_directions = elements.face_directions();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    // Padded to the largest face in the dimension (see
    // `evolution::dg::dg_patch::PatchMeshes`)
    const size_t number_of_face_points =
        number_of_elements == 0
            ? 0
            : meshes.face_points(face_directions[face].dimension());
    packaged_data_.emplace_back(exec, number_of_face_points,
                                number_of_elements);
    normals_.emplace_back(exec, number_of_face_points, number_of_elements);
    exterior_data_.emplace_back(exec, number_of_face_points,
                                number_of_elements);
    corrections_.emplace_back(exec, number_of_face_points, number_of_elements);
    if (elements.has_several_meshes()) {
      auto& factors = lift_factors_.emplace_back(
          Kokkos::view_alloc(exec, "DG patch lift factors"),
          number_of_elements);
      const auto host_factors = Kokkos::create_mirror_view(factors);
      for (size_t slot = 0; slot < number_of_elements; ++slot) {
        host_factors(slot) = ::dg::lift_flux_factor(meshes.slot_mesh(slot),
                                                    face_directions[face]);
      }
      Kokkos::deep_copy(exec, factors, host_factors);
      exec.fence("DG patch lift factors");
    }
    const auto& in_direction =
        elements.nonconforming_and_fd_faces_in_direction(face);
    // The faces whose boundary terms are computed at the points of the faces
    auto& at_face_points = boundary_terms_at_face_points_.emplace_back(
        Kokkos::view_alloc(exec, "DG patch boundary terms at face points"),
        number_of_elements);
    {
      // A copy, as a mirror view would alias the faces' view on host backends
      const auto host_at_face_points = Kokkos::create_mirror(
          Kokkos::HostSpace{}, elements.gathered_faces(face).is_gathered);
      Kokkos::deep_copy(exec, host_at_face_points,
                        elements.gathered_faces(face).is_gathered);
      exec.fence("DG patch boundary terms at face points");
      // The neighbors' data of the faces with FD and non-conforming
      // neighbors is at the points of the faces
      for (const size_t f : in_direction.faces) {
        host_at_face_points(elements.nonconforming_and_fd_faces()[f].first) =
            true;
      }
      for (const auto& exchanged : elements.exchanged_faces()) {
        if (exchanged.face == face and not exchanged.projected) {
          host_at_face_points(exchanged.slot) = true;
        }
      }
      Kokkos::deep_copy(exec, at_face_points, host_at_face_points);
      exec.fence("DG patch boundary terms at face points");
    }
  }

  // With local time stepping, the faces with neighbors of other equal-rate
  // regions, which are exchanged separately, whose corrections aren't part of
  // the time derivative, and which project their data onto their mortars
  // themselves
  {
    std::vector<size_t> face_points{};
    std::vector<Kokkos::View<const size_t*>> points_of_faces{};
    for (size_t face = 0; face < face_directions.size(); ++face) {
      face_points.push_back(packaged_data_[face].number_of_grid_points());
      points_of_faces.emplace_back(
          meshes.has_several_meshes()
              ? Kokkos::View<
                    const size_t*>{meshes.device_tables().face_points
                                       [face_directions[face].dimension()]}
              : Kokkos::View<const size_t*>{});
    }
    lts_faces_ =
        Lts{exec,
            patch,
            patch_table,
            elements,
            face_points,
            std::move(points_of_faces),
            Lts::number_of_buffers(patch_table),
            [boundary_terms = boundary_terms_](
                const Kokkos::DefaultExecutionSpace& local_exec,
                const gsl::not_null<Corrections*> corrections,
                const PackagedData& interior, const PackagedData& exterior,
                const Kokkos::View<const size_t*>& points) {
              boundary_terms(local_exec, corrections, interior, exterior, {},
                             points);
            }};
  }
  // The other exchanged faces whose data is projected onto their mortars,
  // whose corrections the device computes on the mortars, grouped by
  // direction and mortar
  const auto add_mortar_face =
      [this](const size_t index, const size_t face, const size_t slot,
             const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
             const MortarSize& mortar_size) {
        auto group =
            std::ranges::find_if(mortar_faces_, [&](const MortarFaces& faces) {
              return faces.face == face and faces.face_mesh == face_mesh and
                     faces.mortar_mesh == mortar_mesh and
                     faces.mortar_size == mortar_size;
            });
        if (group == mortar_faces_.end()) {
          // A mortar covering part of the face (h refinement) is one of
          // several, whose corrections add up
          group = mortar_faces_.insert(
              mortar_faces_.end(),
              MortarFaces{.face = face,
                          .face_mesh = face_mesh,
                          .mortar_mesh = mortar_mesh,
                          .mortar_size = mortar_size,
                          .adds_corrections =
                              alg::any_of(mortar_size, [](const auto segment) {
                                return segment != Spectral::SegmentSize::Full;
                              })});
        }
        group->faces.push_back(index);
        group->host_slots.push_back(slot);
      };
  const auto& exchanged_faces = elements.exchanged_faces();
  // The slots of the faces with several mortars in each direction, whose
  // corrections are the sum of those of their mortars
  std::vector<std::vector<size_t>> multi_mortar_slots(face_directions.size());
  // With several meshes, the projected faces of each direction, grouped by
  // the index of their mortar among the mortars of their face (h refinement),
  // so that each face appears once in a group, whose projections back onto
  // the faces run in parallel
  std::vector<std::vector<std::vector<size_t>>> projected_faces(
      face_directions.size());
  // The projected mortars of each face so far, by (slot, face)
  std::map<std::pair<size_t, size_t>, size_t> mortars_of_face{};
  for (size_t k = 0; k < exchanged_faces.size(); ++k) {
    const auto& exchanged = exchanged_faces[k];
    if (lts_faces_.exchanged()[k]) {
      // (Its face's other mortars may be exchanged here)
    } else if (exchanged.projected and elements.has_several_meshes()) {
      const size_t index =
          mortars_of_face[std::pair{exchanged.slot, exchanged.face}]++;
      auto& groups = projected_faces[exchanged.face];
      if (groups.size() <= index) {
        groups.resize(index + 1);
      }
      groups[index].push_back(k);
    } else if (exchanged.projected) {
      add_mortar_face(k, exchanged.face, exchanged.slot,
                      elements.slot_meshes()[exchanged.slot].on_interface(
                          face_directions[exchanged.face].dimension()),
                      exchanged.mortar_mesh, exchanged.mortar_size);
    }
    if (exchanged.number_of_mortars > 1 and
        not alg::found(multi_mortar_slots[exchanged.face], exchanged.slot)) {
      multi_mortar_slots[exchanged.face].push_back(exchanged.slot);
    }
  }
  for (const auto& slots : multi_mortar_slots) {
    auto& device_slots = multi_mortar_slots_.emplace_back(
        Kokkos::view_alloc(exec, "DG patch faces with several mortars"),
        slots.size());
    const auto host_slots = Kokkos::create_mirror_view(device_slots);
    for (size_t k = 0; k < slots.size(); ++k) {
      host_slots(k) = slots[k];
    }
    Kokkos::deep_copy(exec, device_slots, host_slots);
    exec.fence("DG patch faces with several mortars");
  }
  // The sources and destinations of the exchanged faces' data: the batches of
  // the faces, followed by those of the mortars
  std::vector<std::pair<size_t, size_t>> exchange_batches(
      exchanged_faces.size());
  for (size_t k = 0; k < exchanged_faces.size(); ++k) {
    exchange_batches[k] = {exchanged_faces[k].face, exchanged_faces[k].slot};
  }
  for (size_t g = 0; g < mortar_faces_.size(); ++g) {
    MortarFaces& faces = mortar_faces_[g];
    const size_t number_of_faces = faces.faces.size();
    const size_t face_points = faces.face_mesh.number_of_grid_points();
    const size_t mortar_points = faces.mortar_mesh.number_of_grid_points();
    std::tie(faces.to_mortar, faces.from_mortar) =
        evolution::dg::dg_patch::device_mortar_projections(
            faces.face_mesh, faces.mortar_mesh, faces.mortar_size);
    faces.slots = Kokkos::View<size_t*>{
        Kokkos::view_alloc(exec, "DG patch mortar faces"), number_of_faces};
    const auto host_slots = Kokkos::create_mirror_view(faces.slots);
    for (size_t k = 0; k < number_of_faces; ++k) {
      host_slots(k) = faces.host_slots[k];
    }
    Kokkos::deep_copy(exec, faces.slots, host_slots);
    exec.fence("DG patch mortar faces");
    faces.exterior = PackagedData{exec, mortar_points, number_of_faces};
    faces.packaged_on_face = PackagedData{exec, face_points, number_of_faces};
    faces.packaged_on_mortar =
        PackagedData{exec, mortar_points, number_of_faces};
    faces.corrections = Corrections{exec, mortar_points, number_of_faces};
    faces.corrections_on_face = Corrections{exec, face_points, number_of_faces};
    for (size_t j = 0; j < number_of_faces; ++j) {
      exchange_batches[faces.faces[j]] = {face_directions.size() + g, j};
    }
  }
  // With several meshes, one batch of the projected faces of each direction
  {
    // The projections of each (face mesh, mortar mesh), computed once
    std::vector<std::tuple<Mesh<2>, Mesh<2>, Matrix, Matrix>> projections{};
    const auto projections_of = [&projections](const Mesh<2>& face_mesh,
                                               const Mesh<2>& mortar_mesh)
        -> const std::tuple<Mesh<2>, Mesh<2>, Matrix, Matrix>& {
      const auto found =
          std::ranges::find_if(projections, [&](const auto& entry) {
            return std::get<0>(entry) == face_mesh and
                   std::get<1>(entry) == mortar_mesh;
          });
      if (found != projections.end()) {
        return *found;
      }
      auto [to_mortar, from_mortar] =
          evolution::dg::dg_patch::mortar_projection_matrices(
              face_mesh, mortar_mesh,
              make_array<2>(Spectral::SegmentSize::Full));
      return projections.emplace_back(
          face_mesh, mortar_mesh, std::move(to_mortar), std::move(from_mortar));
    };
    const auto to_device = [&exec]<typename T>(const std::vector<T>& values,
                                               const std::string& label) {
      Kokkos::View<T*> result{Kokkos::view_alloc(exec, label), values.size()};
      const auto host = Kokkos::create_mirror_view(result);
      for (size_t i = 0; i < values.size(); ++i) {
        host(i) = values[i];
      }
      Kokkos::deep_copy(exec, result, host);
      exec.fence("DG patch mortar batch");
      return result;
    };
    for (size_t face = 0; face < face_directions.size(); ++face) {
      for (const auto& group : projected_faces[face]) {
        MortarBatch batch{.face = face, .faces = group};
        // The meshes of the faces and their mortars, the mortar sizes, whether
        // the corrections of the faces are those of several mortars, and
        // whether their projections are tensor products
        std::vector<Mesh<2>> face_meshes{};
        std::vector<Mesh<2>> mortar_meshes{};
        std::vector<MortarSize> mortar_sizes{};
        std::vector<bool> adds_corrections{};
        bool tensor_product = true;
        bool full_mortars = true;
        for (const size_t k : batch.faces) {
          const auto& exchanged = exchanged_faces[k];
          face_meshes.push_back(
              elements.slot_meshes()[exchanged.slot].on_interface(
                  face_directions[face].dimension()));
          mortar_meshes.push_back(exchanged.mortar_mesh);
          mortar_sizes.push_back(exchanged.mortar_size);
          adds_corrections.push_back(exchanged.number_of_mortars > 1);
          tensor_product =
              tensor_product and
              evolution::dg::dg_patch::DeviceFaceProjections::supports(
                  face_meshes.back(), mortar_meshes.back());
          full_mortars =
              full_mortars and exchanged.number_of_mortars == 1 and
              alg::all_of(exchanged.mortar_size, [](const auto size) {
                return size == Spectral::SegmentSize::Full;
              });
        }
        if (not(tensor_product or full_mortars)) {
          ERROR(
              "Patches with several meshes support h refinement only for "
              "faces whose projections are tensor products.");
        }
        std::vector<size_t> slots{};
        std::vector<size_t> face_points{};
        std::vector<size_t> mortar_points{};
        std::vector<size_t> to_offsets{};
        std::vector<size_t> from_offsets{};
        std::vector<double> to_mortar{};
        std::vector<double> from_mortar{};
        for (const size_t k : batch.faces) {
          const auto& exchanged = exchanged_faces[k];
          const Mesh<2> face_mesh =
              elements.slot_meshes()[exchanged.slot].on_interface(
                  face_directions[face].dimension());
          slots.push_back(exchanged.slot);
          face_points.push_back(face_mesh.number_of_grid_points());
          mortar_points.push_back(
              exchanged.mortar_mesh.number_of_grid_points());
          batch.max_face_points =
              std::max(batch.max_face_points, face_points.back());
          batch.max_mortar_points =
              std::max(batch.max_mortar_points, mortar_points.back());
          if (tensor_product) {
            continue;
          }
          const auto& projection =
              projections_of(face_mesh, exchanged.mortar_mesh);
          const Matrix& to = std::get<2>(projection);
          const Matrix& from = std::get<3>(projection);
          // Column-major
          to_offsets.push_back(to_mortar.size());
          for (size_t column = 0; column < to.columns(); ++column) {
            for (size_t row = 0; row < to.rows(); ++row) {
              to_mortar.push_back(to(row, column));
            }
          }
          from_offsets.push_back(from_mortar.size());
          for (size_t column = 0; column < from.columns(); ++column) {
            for (size_t row = 0; row < from.rows(); ++row) {
              from_mortar.push_back(from(row, column));
            }
          }
        }
        batch.slots = to_device(slots, "DG patch mortar batch slots");
        if (tensor_product) {
          batch.projections.emplace(exec, face_meshes, mortar_meshes,
                                    mortar_sizes, adds_corrections);
        }
        batch.face_points = to_device(face_points, "DG patch mortar batch");
        batch.mortar_points = to_device(mortar_points, "DG patch mortar batch");
        batch.to_mortar_offsets =
            to_device(to_offsets, "DG patch mortar batch");
        batch.from_mortar_offsets =
            to_device(from_offsets, "DG patch mortar batch");
        batch.to_mortar = to_device(to_mortar, "DG patch mortar batch");
        batch.from_mortar = to_device(from_mortar, "DG patch mortar batch");
        const size_t number_of_faces = batch.faces.size();
        batch.packaged_on_mortar =
            PackagedData{exec, batch.max_mortar_points, number_of_faces};
        batch.exterior =
            PackagedData{exec, batch.max_mortar_points, number_of_faces};
        batch.corrections =
            Corrections{exec, batch.max_mortar_points, number_of_faces};
        for (size_t j = 0; j < number_of_faces; ++j) {
          exchange_batches[batch.faces[j]] = {face_directions.size() +
                                                  mortar_faces_.size() +
                                                  mortar_batches_.size(),
                                              j};
        }
        mortar_batches_.push_back(std::move(batch));
      }
    }
  }
  // With local time stepping, the faces with neighbors of other equal-rate
  // regions, which are exchanged separately and whose corrections aren't part
  // of the time derivative
  {
    // The elements of each group among those of each shell filter, which
    // filter only those
    for (const auto& [face, group_slots] : lts_faces_.groups()) {
      auto& filter_slots = lts_shell_filter_slots_.emplace_back();
      for (size_t k = 0; k < shell_filters_.size(); ++k) {
        const size_t mesh_index = shell_filter_meshes_[k];
        std::vector<size_t> local_slots{};
        for (const size_t slot : group_slots) {
          if (meshes.mesh_of_slot(slot) == mesh_index) {
            const size_t local_slot = slot - meshes.first_slot(mesh_index);
            if (alg::found(shell_filters_[k].slots(), local_slot)) {
              local_slots.push_back(local_slot);
            }
          }
        }
        auto& device_slots = filter_slots.emplace_back(
            Kokkos::view_alloc(exec, "DG patch LTS filter slots"),
            local_slots.size());
        const auto host_slots = Kokkos::create_mirror_view(device_slots);
        for (size_t i = 0; i < local_slots.size(); ++i) {
          host_slots(i) = local_slots[i];
        }
        Kokkos::deep_copy(exec, device_slots, host_slots);
      }
    }
    for (size_t face = 0; face < face_directions.size(); ++face) {
      const auto& slots =
          lts_faces_.empty() ? std::vector<size_t>{} : lts_faces_.slots()[face];
      auto& device_slots = lts_slots_.emplace_back(
          Kokkos::view_alloc(exec, "DG patch LTS faces"), slots.size());
      const auto host_slots = Kokkos::create_mirror_view(device_slots);
      for (size_t k = 0; k < slots.size(); ++k) {
        host_slots(k) = slots[k];
      }
      Kokkos::deep_copy(exec, device_slots, host_slots);
      if (const auto& unprojected_slots =
              lts_faces_.empty() ? std::vector<size_t>{}
                                 : lts_faces_.unprojected_slots()[face];
          not unprojected_slots.empty()) {
        // Their exterior data isn't gathered
        const auto host_at_face_points = Kokkos::create_mirror(
            Kokkos::HostSpace{}, boundary_terms_at_face_points_[face]);
        Kokkos::deep_copy(exec, host_at_face_points,
                          boundary_terms_at_face_points_[face]);
        exec.fence("DG patch LTS faces");
        for (const size_t slot : unprojected_slots) {
          host_at_face_points(slot) = false;
        }
        Kokkos::deep_copy(exec, boundary_terms_at_face_points_[face],
                          host_at_face_points);
      }
      exec.fence("DG patch LTS faces");
    }
  }
  // Each side sends its data on the mortar and receives the neighbor's there,
  // so the sources are the destinations
  std::vector<bool> exchanged_with_same_ratio(elements.exchanged_faces().size(),
                                              true);
  if (not lts_faces_.empty()) {
    for (size_t k = 0; k < exchanged_with_same_ratio.size(); ++k) {
      exchanged_with_same_ratio[k] = not lts_faces_.exchanged()[k];
    }
  }
  face_exchange_ = evolution::dg::dg_patch::DeviceFaceExchange{
      exec,
      patch,
      elements,
      PackagedData::number_of_independent_components,
      exchange_batches,
      exchange_batches,
      exchanged_with_same_ratio};
  // The patches that exchange data with this one in device memory: DG patches
  // (`face_exchange_` and `nonconforming_faces_`) and FD patches (the
  // system's faces with FD neighbors)
  std::vector<size_t> dg_neighbor_patches{};
  std::ranges::set_union(face_exchange_.neighbor_patches(),
                         nonconforming_faces_.neighbor_patches(),
                         std::back_inserter(dg_neighbor_patches));
  std::ranges::set_union(dg_neighbor_patches, fd_neighbor_patches,
                         std::back_inserter(device_neighbor_patches_));
  // The remote patches among them get the data of the outboxes in messages
  // (The faces with neighbors of other equal-rate regions have their own, see
  // `LtsFaces`)
  remote_outboxes_ = evolution::patches::RemoteOutboxes{
      exec, patch, elements.elements(), patch_table,
      [](const std::string& name) { return not name.starts_with("dg_lts_"); }};
  remote_outboxes_.check_readers(device_neighbor_patches_);
}

template <typename PackagedTags, typename CorrectionTags>
size_t DgPatchFaces<PackagedTags, CorrectionTags>::write(
    const Kokkos::DefaultExecutionSpace& exec,
    const DgPatchElements& /*elements*/, const bool step_complete,
    const size_t step_number_within_slab) {
  step_complete_ = step_complete;
  step_number_within_slab_ = step_number_within_slab;
  // The packaged data on the mortars onto which it's projected, which the
  // neighbors of exchanged faces read too
  for (MortarFaces& faces : mortar_faces_) {
    evolution::dg::dg_patch::gather_device_elements(
        exec, faces.packaged_on_face.view(), packaged_data_[faces.face].view(),
        faces.slots);
    faces.to_mortar.apply(exec, faces.packaged_on_mortar.view(),
                          faces.packaged_on_face.view());
  }
  for (const MortarBatch& batch : mortar_batches_) {
    if (batch.projections.has_value()) {
      batch.projections->to_mortars(exec, batch.packaged_on_mortar.view(),
                                    packaged_data_[batch.face].view(),
                                    batch.slots);
      continue;
    }
    evolution::dg::dg_patch::apply_matrix_products(
        exec, "evolution::dg::dg_patch::project_onto_mortars",
        batch.faces.size(), batch.max_mortar_points,
        batch.packaged_on_mortar.view().extent(1),
        DgPatchFaces_detail::ProjectOntoMortars{
            .slots = batch.slots,
            .face_points = batch.face_points,
            .mortar_points = batch.mortar_points,
            .offsets = batch.to_mortar_offsets,
            .matrices = batch.to_mortar,
            .faces = packaged_data_[batch.face].view(),
            .mortars = batch.packaged_on_mortar.view()});
  }
  // The faces that other patches read in device memory, complete after the
  // patch's wait for the device, before the notices are sent
  device_data_buffer_ = face_exchange_.write(exec, exchange_batches());
  // The faces with neighbors of other equal-rate regions, in their own outboxes
  lts_faces_.write(exec, exchange_batches());
  // The faces of non-conforming interfaces exchanged in device memory, in the
  // same buffer
  nonconforming_faces_.write(exec, exchange_batches(), device_data_buffer_);
  return device_data_buffer_;
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::enqueue_remote(
    const Kokkos::DefaultExecutionSpace& exec) {
  // The data of the outboxes for remote patches, sent after the patch's wait
  remote_outboxes_.enqueue(exec, device_data_buffer_);
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::device_waited() {
  lts_faces_.device_waited();
}

template <typename PackagedTags, typename CorrectionTags>
auto DgPatchFaces<PackagedTags, CorrectionTags>::exchange_batches() const
    -> std::vector<ConstView> {
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>> result{};
  result.reserve(packaged_data_.size() + mortar_faces_.size() +
                 mortar_batches_.size());
  for (const auto& face_data : packaged_data_) {
    result.emplace_back(face_data.view());
  }
  for (const MortarFaces& faces : mortar_faces_) {
    result.emplace_back(faces.packaged_on_mortar.view());
  }
  for (const MortarBatch& batch : mortar_batches_) {
    result.emplace_back(batch.packaged_on_mortar.view());
  }
  return result;
}

template <typename PackagedTags, typename CorrectionTags>
bool DgPatchFaces<PackagedTags, CorrectionTags>::received_all(
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages) const {
  const Kokkos::Profiling::ScopedRegion region{
      "evolution::dg::dg_patch::DgPatchFaces::received_all"};
  return device_messages.size() >= device_neighbor_patches_.size();
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::receive(
    evolution::patches::Tags::DeviceDataInbox::messages_type device_messages) {
  const Kokkos::Profiling::ScopedRegion region{
      "evolution::dg::dg_patch::DgPatchFaces::receive"};
  // One notice from each neighbor patch, read in `compute_time_derivative()`
  std::ranges::sort(device_messages);
  std::vector<size_t> senders{};
  for (const auto& [sender, buffer] : device_messages) {
    senders.push_back(sender);
  }
  if (senders != device_neighbor_patches_) {
    ERROR("Got notices of data in device memory from "
          << senders << " instead of the patches " << device_neighbor_patches_);
  }
  device_notices_ = std::move(device_messages);
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::compute_corrections(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const Hooks& hooks) {
  if (nonconforming_and_fd_faces_.size() > 0) {
    // The neighbors' data of faces with non-conforming neighbors, which is
    // interpolated or averaged below
    nonconforming_faces_.read(exec, device_notices_);
  }

  // The boundary corrections of the faces with neighbors, filtered, and then
  // (below) those of the faces on external boundaries and the lifting of all
  // corrections. The host applies the boundary conditions while the device
  // computes the former.
  const auto& meshes = elements.meshes();
  const auto& face_directions = elements.face_directions();
  // The data that the exchanged faces whose neighbors are in the patch read
  const auto exchanged = exchange_batches();
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>> packaged{};
  packaged.reserve(packaged_data_.size());
  for (const auto& face_data : packaged_data_) {
    packaged.emplace_back(face_data.view());
  }
  for (size_t face = 0; face < face_directions.size(); ++face) {
    elements.gather_exterior(exec, exterior_data_[face].view(), packaged, face);
    // The neighbors' data of the faces with FD and non-conforming neighbors
    const auto& in_direction =
        elements.nonconforming_and_fd_faces_in_direction(face);
    if (not in_direction.faces.empty()) {
      // Those whose neighbor's data is interpolated
      interpolated_faces_.apply(exec, face, exterior_data_[face].view());
      // Those whose FD neighbor's data is reconstructed (by the system)
      if (hooks.fd_exterior) {
        hooks.fd_exterior(face, exterior_data_[face].view());
      }
      // Those whose non-conforming neighbors' data is averaged
      nonconforming_faces_.apply(exec, face, exterior_data_[face].view());
    }
    // The neighbors' data of the faces exchanged in device memory
    face_exchange_.gather(exec, exterior_data_[face].view(), face, exchanged,
                          device_notices_);
    // On the points of each element's face (the faces of patches with
    // several meshes are padded, see `evolution::dg::dg_patch::PatchMeshes`)
    const size_t dimension = face_directions[face].dimension();
    boundary_terms_(
        exec, make_not_null(&corrections_[face]), packaged_data_[face],
        exterior_data_[face], boundary_terms_at_face_points_[face],
        meshes.has_several_meshes()
            ? Kokkos::View<const size_t*>{meshes.device_tables()
                                              .face_points[dimension]}
            : Kokkos::View<const size_t*>{});
    // The faces with several mortars sum the corrections of their mortars
    if (multi_mortar_slots_[face].extent(0) > 0) {
      evolution::dg::dg_patch::zero_device_elements(
          exec, corrections_[face].view(), multi_mortar_slots_[face]);
    }
    // The faces whose corrections are computed on their mortars, as
    // `ApplyBoundaryCorrections` does before lifting
    for (size_t g = 0; g < mortar_faces_.size(); ++g) {
      MortarFaces& faces = mortar_faces_[g];
      if (faces.face != face) {
        continue;
      }
      // The data on the mortars is that of the last `prepare_send()`
      face_exchange_.gather(exec, faces.exterior.view(),
                            face_directions.size() + g, exchanged,
                            device_notices_);
      boundary_terms_(exec, make_not_null(&faces.corrections),
                      faces.packaged_on_mortar, faces.exterior, {}, {});
      faces.from_mortar.apply(exec, faces.corrections_on_face.view(),
                              faces.corrections.view());
      evolution::dg::dg_patch::scatter_device_elements(
          exec, corrections_[face].view(), faces.corrections_on_face.view(),
          faces.slots, faces.adds_corrections);
    }
    // With several meshes, the projected faces of the direction at once
    for (size_t b = 0; b < mortar_batches_.size(); ++b) {
      MortarBatch& batch = mortar_batches_[b];
      if (batch.face != face) {
        continue;
      }
      face_exchange_.gather(exec, batch.exterior.view(),
                            face_directions.size() + mortar_faces_.size() + b,
                            exchanged, device_notices_);
      boundary_terms_(exec, make_not_null(&batch.corrections),
                      batch.packaged_on_mortar, batch.exterior, {},
                      batch.mortar_points);
      if (batch.projections.has_value()) {
        batch.projections->from_mortars(exec, corrections_[face].view(),
                                        batch.slots, batch.corrections.view());
        continue;
      }
      evolution::dg::dg_patch::apply_matrix_products(
          exec, "evolution::dg::dg_patch::project_from_mortars",
          batch.faces.size(), batch.max_face_points,
          batch.corrections.view().extent(1),
          DgPatchFaces_detail::ProjectFromMortars{
              .slots = batch.slots,
              .face_points = batch.face_points,
              .mortar_points = batch.mortar_points,
              .offsets = batch.from_mortar_offsets,
              .matrices = batch.from_mortar,
              .mortars = batch.corrections.view(),
              .faces = corrections_[face].view()});
    }
    // The faces on external boundaries get their corrections after the
    // filters (below), which act on all faces of their elements
    if (hooks.zero_external_corrections) {
      hooks.zero_external_corrections(face, corrections_[face].view());
    }
    // The faces with neighbors of other equal-rate regions get their
    // corrections after the update (local time stepping)
    if (lts_slots_[face].extent(0) > 0) {
      evolution::dg::dg_patch::zero_device_elements(
          exec, corrections_[face].view(), lts_slots_[face]);
    }
    filter_corrections(exec, elements, face, corrections_[face].view());
  }
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::lift(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const size_t face, const View& variables) const {
  lift_corrections(
      exec, elements, face, variables, corrections_[face].view(),
      get(get<::Tags::PatchView<evolution::dg::Tags::MagnitudeOfNormal>>(
          normals_[face])));
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::record_lts(
    const Kokkos::DefaultExecutionSpace& exec, const TimeStepId& time_step_id,
    const size_t integration_order) {
  if (not lts_faces_.empty()) {
    // The data of the faces with neighbors of other equal-rate regions, as an
    // element records its mortar data with `LtsMode::Conservative`
    std::vector<Kokkos::View<const double**, Kokkos::LayoutStride>>
        magnitudes{};
    magnitudes.reserve(normals_.size());
    for (const auto& normals : normals_) {
      magnitudes.emplace_back(
          get(get<::Tags::PatchView<evolution::dg::Tags::MagnitudeOfNormal>>(
              normals)));
    }
    lts_faces_.record(exec, time_step_id, integration_order, packaged_data_,
                      magnitudes);
  }
}

template <typename PackagedTags, typename CorrectionTags>
bool DgPatchFaces<PackagedTags, CorrectionTags>::receive_lts(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
    const gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
        remote_inbox,
    const LtsTimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id) {
  if (lts_faces_.empty()) {
    return true;
  }
  return lts_faces_.receive(exec, inbox, remote_inbox, time_stepper,
                            time_step_id, next_time_step_id);
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::add_lts_corrections(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const View& variables, const LtsTimeStepper& time_stepper,
    const TimeStepId& time_step_id, const TimeStepId& next_time_step_id,
    const TimeDelta& time_step) {
  if (not lts_faces_.empty()) {
    // As `evolution::dg::Actions::ApplyLtsBoundaryCorrections` after the
    // update (not on steps that the self start discards), and
    // `CleanMortarHistory`
    const LtsTimeStepper& lts_stepper = time_stepper;
    if (not ::SelfStart::step_unused(time_step_id, next_time_step_id)) {
      lts_faces_.add_boundary_delta(
          exec, lts_stepper, time_step,
          [this, &exec, &elements](
              const size_t face,
              const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
              const size_t group) {
            filter_corrections(exec, elements, face, corrections, group);
          },
          [this, &exec, &elements, &variables](
              const size_t face,
              const Kokkos::View<const double***, Kokkos::LayoutStride>&
                  corrections,
              const Kokkos::View<const double**, Kokkos::LayoutStride>&
                  magnitude_of_normal) {
            lift_corrections(exec, elements, face, variables, corrections,
                             magnitude_of_normal);
          });
    }
    lts_faces_.clean(lts_stepper);
  }
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::add_lts_dense_output(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const View& variables, const LtsTimeStepper& time_stepper,
    const double time) {
  if (not lts_faces_.empty()) {
    // As `evolution::dg::ApplyLtsDenseBoundaryCorrections`
    lts_faces_.add_dense_output(
        exec, time_stepper, time,
        [this, &exec, &elements, &variables](
            const size_t face,
            const Kokkos::View<const double***, Kokkos::LayoutStride>&
                corrections,
            const Kokkos::View<const double**, Kokkos::LayoutStride>&
                magnitude_of_normal) {
          lift_corrections(exec, elements, face, variables, corrections,
                           magnitude_of_normal);
        });
  }
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::filter_volume(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const View& variables, const bool step_complete,
    const size_t step_number_within_slab) {
  // As `dg::Actions::SpectralFilter` after the update
  if (elements.has_several_meshes()) {
    for (const auto& filter : several_meshes_filters_) {
      if (filter.filters_volume(step_complete, step_number_within_slab)) {
        filter.apply_in_volume(exec, variables);
      }
    }
  } else {
    for (auto& filter : filters_) {
      if (filter.filters_volume(step_complete, step_number_within_slab)) {
        filter.apply_in_volume(exec, variables);
      }
    }
  }
  for (size_t k = 0; k < shell_filters_.size(); ++k) {
    if (shell_filters_[k].filters_volume(step_complete, step_number_within_slab)) {
      shell_filters_[k].apply_in_volume(
          exec, elements.meshes().segment(variables, shell_filter_meshes_[k]),
          shell_filter_geometry(elements, shell_filter_meshes_[k]));
    }
  }
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::filter_corrections(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const size_t face, const View& corrections,
    const std::optional<size_t> lts_group) {
  const auto& meshes = elements.meshes();
  if (meshes.has_several_meshes()) {
    for (const auto& filter : several_meshes_filters_) {
      if (filter.filters_faces(step_complete_, step_number_within_slab_)) {
        filter.apply_on_face(exec, face, corrections);
      }
    }
  } else {
    for (auto& filter : filters_) {
      if (filter.filters_faces(step_complete_, step_number_within_slab_)) {
        filter.apply_on_face(exec, face, corrections);
      }
    }
  }
  for (size_t k = 0; k < shell_filters_.size(); ++k) {
    if (not shell_filters_[k].filters_faces(step_complete_, step_number_within_slab_)) {
      continue;
    }
    // Only the faces of the group
    Kokkos::View<const size_t*> slots{};
    if (lts_group.has_value()) {
      slots = lts_shell_filter_slots_[*lts_group][k];
      if (slots.extent(0) == 0) {
        continue;
      }
    }
    shell_filters_[k].apply_on_face(
        exec, face,
        meshes.face_segment(corrections,
                            elements.face_directions()[face].dimension(),
                            shell_filter_meshes_[k]),
        shell_filter_geometry(elements, shell_filter_meshes_[k]), slots);
  }
}

template <typename PackagedTags, typename CorrectionTags>
void DgPatchFaces<PackagedTags, CorrectionTags>::lift_corrections(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const size_t face, const View& variables, const ConstView& corrections,
    const MagnitudeView& magnitude_of_normal) const {
  const auto& meshes = elements.meshes();
  const auto& direction = elements.face_directions()[face];
  if (meshes.has_several_meshes()) {
    ::dg::lift_flux_on_device(
        exec, variables, 0, meshes.device_tables().extents,
        meshes.device_tables().offsets, lift_factors_[face], direction,
        corrections, magnitude_of_normal);
  } else {
    ::dg::lift_flux_on_device(exec, variables, 0, meshes.mesh(0), direction,
                              corrections, magnitude_of_normal);
  }
}

template <typename PackagedTags, typename CorrectionTags>
std::optional<DeviceShellFilter::Geometry>
DgPatchFaces<PackagedTags, CorrectionTags>::shell_filter_geometry(
    const DgPatchElements& elements, const size_t mesh_index) {
  if (not elements.mesh_is_moving()) {
    return std::nullopt;
  }
  // The inverse Jacobians follow the coordinates in the geometry's batches
  evolution::dg::dg_patch::DeviceShellFilter::Geometry result{};
  if (elements.has_several_meshes()) {
    const auto& meshes = elements.meshes();
    result.logical_to_grid =
        meshes.segment(elements.logical_to_grid_of_all().view(), mesh_index);
    result.logical_to_inertial =
        meshes.segment(elements.inertial_of_all().view(), mesh_index);
  } else {
    const auto& geometry = elements.geometry();
    result.logical_to_grid = geometry.logical_to_grid().view();
    result.logical_to_inertial = geometry.inertial().view();
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result.logical_to_grid_components[i * 3 + j] = static_cast<uint32_t>(
          3 + InverseJacobian<DataVector, 3, Frame::ElementLogical,
                              Frame::Grid>::get_storage_index(i, j));
      result.logical_to_inertial_components[i * 3 + j] = static_cast<uint32_t>(
          3 + InverseJacobian<DataVector, 3, Frame::ElementLogical,
                              Frame::Inertial>::get_storage_index(i, j));
    }
  }
  return result;
}

}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
