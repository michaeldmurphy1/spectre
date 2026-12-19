// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Domain/Structure/OrientationMapHelpers.hpp"
#include "Domain/Structure/Side.hpp"
#include "Domain/TagsTimeDependent.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/GeometryKokkos.hpp"
#include "Evolution/Patches/PatchElementsKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/MortarHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Projection.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::dg::dg_patch {
namespace {
// The components of the `Tag` in a batch of the `Tags`
template <typename Tag, typename... Tags>
Kokkos::pair<size_t, size_t> components_of(tmpl::list<Tags...> /*meta*/) {
  size_t first = 0;
  bool before = true;
  ((before = before and not std::is_same_v<Tags, Tag>,
    first += before ? Tags::type::size() : 0),
   ...);
  return {first, first + Tag::type::size()};
}
}  // namespace

std::vector<Direction<3>> face_directions(const Mesh<3>& mesh) {
  std::vector<Direction<3>> result{};
  for (size_t d = 0; d < 3; ++d) {
    const Spectral::Basis basis = mesh.basis(d);
    // No boundaries in these directions
    if (basis == Spectral::Basis::Fourier or
        basis == Spectral::Basis::SphericalHarmonic or
        (basis == Spectral::Basis::ZernikeB2 and d == 1)) {
      continue;
    }
    switch (mesh.quadrature(d)) {
      case Spectral::Quadrature::GaussLobatto:
        result.emplace_back(d, Side::Lower);
        result.emplace_back(d, Side::Upper);
        break;
      case Spectral::Quadrature::GaussRadauUpper:
        result.emplace_back(d, Side::Upper);
        break;
      default:
        ERROR("DG patches need grid points on the faces, which the mesh "
              << mesh << " doesn't have in dimension " << d);
    }
  }
  return result;
}

DgPatchElements::DgPatchElements(
    const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const double time, const ::domain::FunctionsOfTimeMap& functions_of_time)
    : evolution::patches::PatchElements(
          exec, domain, patch_table, patch, initial_refinement_levels,
          evolution::patches::Method::DiscontinuousGalerkin),
      meshes_(exec, slot_meshes()),
      face_directions_(dg_patch::face_directions(
          has_several_meshes() ? slot_meshes().front() : dg_mesh())) {
  const size_t number_of_elements = this->number_of_elements();
  // The geometry of the elements of each mesh
  for (size_t m = 0; m < meshes_.number_of_meshes(); ++m) {
    if (dg_patch::face_directions(meshes_.mesh(m)) != face_directions_) {
      ERROR("The meshes " << meshes_.mesh(0) << " and " << meshes_.mesh(m)
                          << " of the elements of patch " << patch
                          << " have faces in different directions.");
    }
    geometries_.emplace_back(
        exec,
        gsl::span<const ElementMap<3, Frame::Grid>>{element_maps()}.subspan(
            meshes_.first_slot(m), meshes_.number_of_slots(m)),
        meshes_.mesh(m));
  }
  if (meshes_.number_of_meshes() == 0) {
    geometries_.emplace_back(exec, element_maps(), dg_mesh());
  }
  const auto face_index = [this](const Direction<3>& direction) {
    const auto it = alg::find(face_directions_, direction);
    return it == face_directions_.end() ? face_directions_.size()
                                        : static_cast<size_t>(std::distance(
                                              face_directions_.begin(), it));
  };
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    const Direction<3>& direction = face_directions_[face];
    // Padded to the largest face in the direction's dimension
    const size_t number_of_face_points =
        meshes_.number_of_elements() == 0
            ? 0
            : meshes_.face_points(direction.dimension());
    GatheredFaces gathered_faces{};
    gathered_faces.neighbor_slot = Kokkos::View<int*>{
        Kokkos::view_alloc(exec, "DgPatchElements neighbor slot"),
        number_of_elements};
    gathered_faces.neighbor_face = Kokkos::View<size_t*>{
        Kokkos::view_alloc(exec, "DgPatchElements neighbor face"),
        number_of_elements};
    gathered_faces.neighbor_point = Kokkos::View<size_t**>{
        Kokkos::view_alloc(exec, "DgPatchElements neighbor point"),
        number_of_face_points, number_of_elements};
    gathered_faces.is_gathered = Kokkos::View<bool*>{
        Kokkos::view_alloc(exec, "DgPatchElements faces on device"),
        number_of_elements};
    const auto host_slot =
        Kokkos::create_mirror_view(gathered_faces.neighbor_slot);
    const auto host_face =
        Kokkos::create_mirror_view(gathered_faces.neighbor_face);
    const auto host_point =
        Kokkos::create_mirror_view(gathered_faces.neighbor_point);
    const auto host_is_gathered =
        Kokkos::create_mirror_view(gathered_faces.is_gathered);
    Kokkos::deep_copy(host_point, 0);
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      const Element<3>& element = elements()[slot];
      const Mesh<3>& mesh = meshes_.slot_mesh(slot);
      const size_t slot_face_points =
          meshes_.face_points(direction.dimension(), slot);
      host_slot(slot) = -1;
      host_face(slot) = 0;
      host_is_gathered(slot) = false;
      if (element.external_boundaries().contains(direction)) {
        boundary_faces_.emplace_back(slot, face);
        continue;
      }
      if (not element.neighbors().contains(direction)) {
        ERROR("The element " << element.id()
                             << " has neither a neighbor nor an external "
                                "boundary in the direction "
                             << direction << " of its mesh " << mesh);
      }
      const auto& neighbors = element.neighbors().at(direction);
      // The face's mesh as the mortars see it (e.g., Fourier on the faces of
      // filled cylinders), as `Initialization::Mortars` sets it up
      const Mesh<2> interface_mesh = mesh.on_interface(direction.dimension());
      // The mortar with a conforming neighbor, if the face's data can be
      // exchanged with it in device memory: a DG neighbor whose face has the
      // same bases (patches of other kinds can have other bases on the face,
      // e.g. cylinder centers and their wedges), so that there is a mortar.
      // Each side sends its packaged data on the mortar, projected if needed,
      // as `ApplyBoundaryCorrections` does. Also whether neither side projects
      // and the faces have the same points.
      const auto mortar_with = [&](const ElementId<3>& neighbor_id)
          -> std::optional<std::pair<ExchangedFace, bool>> {
        const auto& neighbor_location = patch_table.location(neighbor_id);
        if (patch_table.method(neighbor_location.patch) !=
            evolution::patches::Method::DiscontinuousGalerkin) {
          return std::nullopt;
        }
        const OrientationMap<3>& orientation =
            neighbors.orientation(neighbor_id);
        const Direction<3> neighbor_direction =
            orientation(direction).opposite();
        const Mesh<3>& neighbor_mesh = patch_table.dg_mesh(
            neighbor_location.patch, neighbor_location.slot);
        if (not alg::found(dg_patch::face_directions(neighbor_mesh),
                           neighbor_direction)) {
          return std::nullopt;
        }
        const Mesh<2> neighbor_face_mesh = orient_mesh_on_slice(
            neighbor_mesh.on_interface(neighbor_direction.dimension()),
            neighbor_direction.dimension(), orientation.inverse_map());
        if (interface_mesh.basis() != neighbor_face_mesh.basis() or
            interface_mesh.quadrature() != neighbor_face_mesh.quadrature()) {
          return std::nullopt;
        }
        const Mesh<2> mortar_mesh =
            ::dg::mortar_mesh(interface_mesh, neighbor_face_mesh);
        const auto mortar_size = ::dg::mortar_size(
            element.id(), neighbor_id, direction.dimension(), orientation);
        // With a coarser neighbor (h refinement), the neighbor's face has
        // several mortars, so it projects its data onto each of them
        const auto neighbor_mortar_size = ::dg::mortar_size(
            neighbor_id, element.id(), neighbor_direction.dimension(),
            orientation.inverse_map());
        ExchangedFace result{
            .slot = slot,
            .face = face,
            .neighbor_patch = neighbor_location.patch,
            .neighbor = neighbor_id,
            .neighbor_direction = neighbor_direction,
            .mortar_mesh = mortar_mesh,
            .mortar_size = mortar_size,
            .projected = Spectral::needs_projection(interface_mesh, mortar_mesh,
                                                    mortar_size),
            .neighbor_points = {},
            .number_of_mortars = neighbors.size(),
            .neighbor_has_mortars =
                alg::any_of(neighbor_mortar_size, [](const auto segment) {
                  return segment != Spectral::SegmentSize::Full;
                })};
        const bool same_points = not result.projected and
                                 not result.neighbor_has_mortars and
                                 interface_mesh.number_of_grid_points() ==
                                     neighbor_face_mesh.number_of_grid_points();
        return std::pair{std::move(result), same_points};
      };
      // The points of the neighbor's data on its mortar (or face, if it
      // doesn't project) in our order, as the neighbor orients its data before
      // sending it
      const auto set_neighbor_points =
          [&](const gsl::not_null<ExchangedFace*> mortar) {
            const auto& neighbor_location =
                patch_table.location(mortar->neighbor);
            std::optional<Element<3>> created_neighbor{};
            if (neighbor_location.patch != patch) {
              created_neighbor = ::domain::create_initial_element(
                  mortar->neighbor, domain.blocks(), initial_refinement_levels);
            }
            const Element<3>& neighbor =
                created_neighbor.has_value()
                    ? *created_neighbor
                    : elements()[neighbor_location.slot];
            const OrientationMap<3>& orientation =
                neighbors.orientation(mortar->neighbor);
            const OrientationMap<3>& neighbor_orientation =
                neighbor.neighbors()
                    .at(mortar->neighbor_direction)
                    .orientation(element.id());
            const Mesh<2> neighbor_mortar_mesh = orient_mesh_on_slice(
                mortar->mortar_mesh, direction.dimension(), orientation);
            DataVector neighbor_points{
                neighbor_mortar_mesh.number_of_grid_points()};
            for (size_t i = 0; i < neighbor_points.size(); ++i) {
              neighbor_points[i] = static_cast<double>(i);
            }
            const DataVector oriented_points = orient_variables_on_slice(
                neighbor_points, neighbor_mortar_mesh.extents(),
                mortar->neighbor_direction.dimension(), neighbor_orientation);
            for (const double point : oriented_points) {
              mortar->neighbor_points.push_back(
                  static_cast<size_t>(std::lround(point)));
            }
          };
      if (not neighbors.are_conforming()) {
        nonconforming_and_fd_faces_.emplace_back(slot, face);
        continue;
      }
      std::vector<ExchangedFace> mortars{};
      bool same_points = false;
      for (const ElementId<3>& neighbor_id : neighbors) {
        auto mortar = mortar_with(neighbor_id);
        if (not mortar.has_value()) {
          break;
        }
        same_points = mortar->second;
        mortars.push_back(std::move(mortar->first));
      }
      if (mortars.size() != neighbors.size()) {
        nonconforming_and_fd_faces_.emplace_back(slot, face);
        continue;
      }
      // A single neighbor in the patch at the same points: the exterior data
      // is gathered from the neighbor's packaged data on the device, as
      // `internal_mortar_data` needs no projection. All other faces exchange
      // their data on their mortars with the neighbors' patches (or the
      // patch itself) in device memory.
      if (mortars.size() != 1 or not same_points or
          mortars.front().neighbor_patch != patch) {
        for (ExchangedFace& mortar : mortars) {
          set_neighbor_points(make_not_null(&mortar));
        }
        std::ranges::sort(  // NOLINT(spectre-device-std)
            mortars, [](const ExchangedFace& lhs, const ExchangedFace& rhs) {
              return lhs.neighbor < rhs.neighbor;
            });
        exchanged_faces_.insert(exchanged_faces_.end(),
                                std::make_move_iterator(mortars.begin()),
                                std::make_move_iterator(mortars.end()));
        continue;
      }
      const ElementId<3>& neighbor_id = mortars.front().neighbor;
      const Direction<3> neighbor_direction =
          mortars.front().neighbor_direction;
      const auto& location = patch_table.location(neighbor_id);
      const size_t neighbor_slot = location.slot;
      // The neighbor's face points in our order, as the neighbor orients its
      // data before sending it
      const Element<3>& neighbor = elements()[neighbor_slot];
      const OrientationMap<3>& neighbor_orientation =
          neighbor.neighbors().at(neighbor_direction).orientation(element.id());
      const Mesh<2> neighbor_face_mesh =
          meshes_.slot_mesh(neighbor_slot)
              .slice_away(neighbor_direction.dimension());
      DataVector neighbor_points{neighbor_face_mesh.number_of_grid_points()};
      for (size_t i = 0; i < neighbor_points.size(); ++i) {
        neighbor_points[i] = static_cast<double>(i);
      }
      const DataVector oriented_points = orient_variables_on_slice(
          neighbor_points, neighbor_face_mesh.extents(),
          neighbor_direction.dimension(), neighbor_orientation);
      ASSERT(oriented_points.size() == slot_face_points,
             "The oriented face of the neighbor has " << oriented_points.size()
                                                      << " points instead of "
                                                      << slot_face_points);
      host_slot(slot) = static_cast<int>(neighbor_slot);
      host_face(slot) = face_index(neighbor_direction);
      host_is_gathered(slot) = true;
      for (size_t f = 0; f < slot_face_points; ++f) {
        host_point(f, slot) =
            static_cast<size_t>(std::lround(oriented_points[f]));
      }
    }
    Kokkos::deep_copy(exec, gathered_faces.neighbor_slot, host_slot);
    Kokkos::deep_copy(exec, gathered_faces.neighbor_face, host_face);
    Kokkos::deep_copy(exec, gathered_faces.neighbor_point, host_point);
    Kokkos::deep_copy(exec, gathered_faces.is_gathered, host_is_gathered);
    // The host mirrors are freed at the end of the iteration
    exec.fence("evolution::dg::dg_patch::DgPatchElements");
    gathered_faces_.push_back(std::move(gathered_faces));
  }

  // The faces with FD or non-conforming neighbors and the boundary faces by
  // direction
  const auto by_direction =
      [this, &exec](
          const gsl::not_null<std::vector<FacesInDirection>*> in_directions,
          const std::vector<std::pair<size_t, size_t>>& faces) {
        in_directions->resize(face_directions_.size());
        for (size_t f = 0; f < faces.size(); ++f) {
          (*in_directions)[faces[f].second].faces.push_back(f);
        }
        for (auto& in_direction : *in_directions) {
          if (in_direction.faces.empty()) {
            continue;
          }
          in_direction.slots = Kokkos::View<size_t*>{
              Kokkos::view_alloc(exec, "DgPatchElements face slots"),
              in_direction.faces.size()};
          const auto host_slots =
              Kokkos::create_mirror_view(in_direction.slots);
          for (size_t k = 0; k < in_direction.faces.size(); ++k) {
            host_slots(k) = faces[in_direction.faces[k]].first;
          }
          Kokkos::deep_copy(exec, in_direction.slots, host_slots);
          // The host mirror is freed at the end of the iteration
          exec.fence("evolution::dg::dg_patch::DgPatchElements");
        }
      };
  by_direction(make_not_null(&nonconforming_and_fd_faces_in_direction_),
               nonconforming_and_fd_faces_);
  by_direction(make_not_null(&boundary_faces_in_direction_), boundary_faces_);
  if (has_several_meshes()) {
    // The geometry of all grid points: the time-independent part from the
    // geometry of each mesh, the rest in `update_geometry()`
    logical_to_grid_of_all_ =
        PatchVariables<::domain::logical_to_grid_geometry_tags<3>>{
            exec, meshes_.number_of_points(), 1};
    for (size_t m = 0; m < meshes_.number_of_meshes(); ++m) {
      auto segment = meshes_.segment(logical_to_grid_of_all_, m);
      deep_copy(exec, make_not_null(&segment),
                geometries_[m].logical_to_grid());
    }
    inertial_of_all_ =
        PatchVariables<::domain::inertial_geometry_tags<3, true>>{
            exec, meshes_.number_of_points(), 1};
    div_mesh_velocity_of_all_ =
        PatchVariables<tmpl::list<Tags::DivMeshVelocity>>{
            exec, meshes_.number_of_points(), 1};
    Kokkos::deep_copy(exec, div_mesh_velocity_of_all_.view(), 0.0);
    if (mesh_is_moving()) {
      std::vector<Mesh<3>> slot_meshes(number_of_elements);
      for (size_t slot = 0; slot < number_of_elements; ++slot) {
        slot_meshes[slot] = meshes_.slot_mesh(slot);
      }
      mesh_velocity_divergence_ = DeviceDerivativesOfSeveralMeshes{
          exec,
          slot_meshes,
          {},
          divergence_components<
              tmpl::list<::domain::Tags::MeshVelocityTensor<3>>>()};
    }
  }
  if (has_several_meshes() and not nonconforming_and_fd_faces_.empty()) {
    ERROR("Patch " << patch
                   << " has elements of different meshes and faces with FD or "
                      "non-conforming neighbors, which patches with several "
                      "meshes don't support yet.");
  }
  update_geometry(exec, time, functions_of_time);
}

const Geometry& DgPatchElements::geometry() const {
  if (has_several_meshes()) {
    ERROR("Patch " << patch()
                   << " has elements of different meshes, whose geometry is "
                      "that of each mesh (see `geometry(mesh_index)`).");
  }
  return geometries_.front();
}

const Geometry& DgPatchElements::geometry(const size_t mesh_index) const {
  ASSERT(mesh_index < geometries_.size(),
         "Mesh " << mesh_index << " is out of range; there are "
                 << geometries_.size() << " meshes.");
  return geometries_[mesh_index];
}

void scatter_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& destination,
    const HostBatchView& source, const Kokkos::View<const size_t*>& slots) {
  ASSERT(destination.extent(0) == source.extent(0) and
             destination.extent(1) == source.extent(1) and
             source.extent(2) == slots.extent(0),
         "The source (" << source.extent(0) << " points, " << source.extent(1)
                        << " components, " << source.extent(2)
                        << " elements) doesn't fit the " << slots.extent(0)
                        << " slots of the destination ("
                        << destination.extent(0) << " points, "
                        << destination.extent(1) << " components)");
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::scatter_elements",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {source.extent(0), source.extent(1), source.extent(2)}),
      KOKKOS_LAMBDA(const size_t i, const size_t c, const size_t k) {
        destination(i, c, slots(k)) = source(i, c, k);
      });
}

void DgPatchElements::update_geometry(
    const Kokkos::DefaultExecutionSpace& exec, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time) {
  std::optional<Kokkos::Profiling::ScopedRegion> region{};
  region.emplace("dg_patch::DgPatchElements::update_device_maps");
  update_device_maps(exec, time, functions_of_time);
  region.emplace("dg_patch::Geometry::update");
  if (not has_several_meshes()) {
    geometries_.front().update(exec, device_maps(), mesh_is_moving());
    return;
  }
  // The geometry of all grid points, as `Geometry::update()` of each mesh
  // computes it. A mesh that doesn't move keeps that of the first update.
  if (geometry_updated_ and not mesh_is_moving()) {
    return;
  }
  geometry_updated_ = true;
  ::domain::inertial_geometry_on_device<true>(
      exec, make_not_null(&inertial_of_all_), logical_to_grid_of_all_,
      device_maps(), meshes_.device_tables().offsets);
  if (mesh_is_moving()) {
    using tags = ::domain::inertial_geometry_tags<3, true>;
    mesh_velocity_divergence_.divergence(
        exec, div_mesh_velocity_of_all_.view(),
        Kokkos::subview(
            inertial_of_all_.view(), Kokkos::ALL(),
            components_of<::domain::Tags::MeshVelocityTensor<3>>(tags{}),
            Kokkos::ALL()),
        Kokkos::subview(inertial_of_all_.view(), Kokkos::ALL(),
                        components_of<::domain::Tags::InverseJacobian<
                            3, Frame::ElementLogical, Frame::Inertial>>(tags{}),
                        Kokkos::ALL()));
  }
}

auto DgPatchElements::host_inertial_geometry(
    const size_t slot, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time) const
    -> HostGeometry {
  return host_inertial_geometry(slot, time, functions_of_time,
                                slot_meshes()[slot]);
}

auto DgPatchElements::host_inertial_geometry(
    const size_t slot, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time,
    const Mesh<3>& mesh) const -> HostGeometry {
  const auto logical_coordinates = ::logical_coordinates(mesh);
  const ElementMap<3, Frame::Grid>& element_map = element_maps()[slot];
  const auto grid_coordinates = element_map(logical_coordinates);
  const auto inverse_jacobian_logical_to_grid =
      element_map.inv_jacobian(logical_coordinates);
  const auto& grid_to_inertial = grid_to_inertial_map(slot);
  // As `::domain::Tags::CoordinatesMeshVelocityAndJacobiansCompute`
  std::optional<
      std::tuple<tnsr::I<DataVector, 3, Frame::Inertial>,
                 ::InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>,
                 ::Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial>,
                 tnsr::I<DataVector, 3, Frame::Inertial>>>
      grid_to_inertial_quantities{};
  if (not grid_to_inertial.is_identity()) {
    grid_to_inertial_quantities =
        grid_to_inertial.coords_frame_velocity_jacobians(grid_coordinates, time,
                                                         functions_of_time);
  }
  // The compute tags may refer to their arguments instead of copying them, so
  // their results are copied into the `result`
  tnsr::I<DataVector, 3, Frame::Inertial> inertial_coordinates{};
  ::domain::Tags::InertialFromGridCoordinatesCompute<3>::function(
      make_not_null(&inertial_coordinates), grid_coordinates,
      grid_to_inertial_quantities);
  ::InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>
      inverse_jacobian{};
  ::domain::Tags::ElementToInertialInverseJacobian<3>::function(
      make_not_null(&inverse_jacobian), inverse_jacobian_logical_to_grid,
      grid_to_inertial_quantities);
  HostGeometry result{mesh.number_of_grid_points()};
  get<::domain::Tags::Coordinates<3, Frame::Inertial>>(result) =
      inertial_coordinates;
  get<::domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                      Frame::Inertial>>(result) =
      inverse_jacobian;
  return result;
}

void DgPatchElements::gather_exterior(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& exterior,
    const std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>>&
        packaged_data,
    const size_t face) const {
  ASSERT(packaged_data.size() == face_directions_.size() and
             face_directions_.size() <= 6,
         "Packaged data of " << packaged_data.size() << " faces instead of "
                             << face_directions_.size());
  Kokkos::Array<Kokkos::View<const double***, Kokkos::LayoutStride>, 6>
      sources{};
  for (size_t i = 0; i < packaged_data.size(); ++i) {
    sources[i] = packaged_data[i];
  }
  const GatheredFaces& faces = gathered_faces_[face];
  const auto neighbor_slot = faces.neighbor_slot;
  const auto neighbor_face = faces.neighbor_face;
  const auto neighbor_point = faces.neighbor_point;
  const size_t number_of_face_points = exterior.extent(0);
  const size_t number_of_components = exterior.extent(1);
  const size_t number_of_elements = exterior.extent(2);
  Kokkos::parallel_for(
      "DgPatchElements::gather_exterior",
      Kokkos::RangePolicy<>(exec, 0,
                            number_of_face_points * number_of_elements),
      KOKKOS_LAMBDA(const size_t k) {
        const size_t f = k % number_of_face_points;
        const size_t e = k / number_of_face_points;
        const int slot = neighbor_slot(e);
        if (slot < 0) {
          return;
        }
        const auto& source = sources[neighbor_face(e)];
        const size_t point = neighbor_point(f, e);
        for (size_t c = 0; c < number_of_components; ++c) {
          exterior(f, c, e) = source(point, c, static_cast<size_t>(slot));
        }
      });
}

void gather_device_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& destination,
    const Kokkos::View<const double***, Kokkos::LayoutStride>& source,
    const Kokkos::View<const size_t*>& slots) {
  ASSERT(destination.extent(0) <= source.extent(0) and
             destination.extent(1) == source.extent(1) and
             destination.extent(2) == slots.extent(0),
         "The destination doesn't fit the slots of the source");
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::gather_device_elements",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {destination.extent(0), destination.extent(1),
           destination.extent(2)}),
      KOKKOS_LAMBDA(const size_t i, const size_t c, const size_t k) {
        destination(i, c, k) = source(i, c, slots(k));
      });
}

void scatter_device_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& destination,
    const Kokkos::View<const double***, Kokkos::LayoutStride>& source,
    const Kokkos::View<const size_t*>& slots, const bool add) {
  ASSERT(source.extent(0) <= destination.extent(0) and
             destination.extent(1) == source.extent(1) and
             source.extent(2) == slots.extent(0),
         "The source doesn't fit the slots of the destination");
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::scatter_device_elements",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {source.extent(0), source.extent(1), source.extent(2)}),
      KOKKOS_LAMBDA(const size_t i, const size_t c, const size_t k) {
        if (add) {
          destination(i, c, slots(k)) += source(i, c, k);
        } else {
          destination(i, c, slots(k)) = source(i, c, k);
        }
      });
}

void zero_device_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& batch,
    const Kokkos::View<const size_t*>& slots) {
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::zero_device_elements",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0}, {batch.extent(0), batch.extent(1), slots.extent(0)}),
      KOKKOS_LAMBDA(const size_t i, const size_t c, const size_t k) {
        batch(i, c, slots(k)) = 0.0;
      });
}

std::pair<DeviceMatrixStages, DeviceMatrixStages> device_mortar_projections(
    const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
    const std::array<Spectral::SegmentSize, 2>& mortar_size) {
  using Stage = DeviceMatrixStages::Stage;
  if (const auto in_dimensions = mortar_projection_matrices_in_dimensions(
          face_mesh, mortar_mesh, mortar_size);
      in_dimensions.has_value()) {
    const auto stages = [](const std::array<Matrix, 2>& matrices) {
      std::vector<Stage> result{};
      for (size_t d = 0; d < 2; ++d) {
        if (gsl::at(matrices, d).rows() != 0) {
          result.push_back(
              Stage{.dimension = d, .matrices = {gsl::at(matrices, d)}});
        }
      }
      return result;
    };
    auto to_mortar = stages(in_dimensions->first);
    auto from_mortar = stages(in_dimensions->second);
    if (not to_mortar.empty() and not from_mortar.empty()) {
      return {
          DeviceMatrixStages{to_mortar, Index<3>{face_mesh.extents(0),
                                                 face_mesh.extents(1), 1}},
          DeviceMatrixStages{from_mortar, Index<3>{mortar_mesh.extents(0),
                                                   mortar_mesh.extents(1), 1}}};
    }
  }
  auto [to_mortar, from_mortar] =
      mortar_projection_matrices(face_mesh, mortar_mesh, mortar_size);
  const size_t face_points = face_mesh.number_of_grid_points();
  const size_t mortar_points = mortar_mesh.number_of_grid_points();
  return {DeviceMatrixStages{{Stage{1, {std::move(to_mortar)}}},
                             Index<3>{1, face_points, 1}},
          DeviceMatrixStages{{Stage{1, {std::move(from_mortar)}}},
                             Index<3>{1, mortar_points, 1}}};
}

std::optional<std::pair<std::array<Matrix, 2>, std::array<Matrix, 2>>>
mortar_projection_matrices_in_dimensions(
    const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
    const std::array<Spectral::SegmentSize, 2>& mortar_size) {
  // As `Spectral::project`, which projects spherical-harmonic meshes with
  // Spherepack
  for (const auto& mesh : {face_mesh, mortar_mesh}) {
    if (alg::any_of(mesh.basis(), [](const Spectral::Basis basis) {
          return basis == Spectral::Basis::SphericalHarmonic;
        })) {
      return std::nullopt;
    }
  }
  const auto full = make_array<2>(Spectral::SegmentSize::Full);
  const auto copy =
      [](const std::array<std::reference_wrapper<const Matrix>, 2>& matrices) {
        return std::array<Matrix, 2>{matrices[0].get(), matrices[1].get()};
      };
  return std::pair{copy(Spectral::projection_matrices(face_mesh, mortar_mesh,
                                                      full, mortar_size)),
                   copy(Spectral::projection_matrices(mortar_mesh, face_mesh,
                                                      mortar_size, full))};
}

std::pair<Matrix, Matrix> mortar_projection_matrices(
    const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
    const std::array<Spectral::SegmentSize, 2>& mortar_size) {
  using Values = Variables<tmpl::list<::Tags::TempScalar<0>>>;
  const size_t face_points = face_mesh.number_of_grid_points();
  const size_t mortar_points = mortar_mesh.number_of_grid_points();
  Matrix to_mortar(mortar_points, face_points);
  Matrix from_mortar(face_points, mortar_points);
  Values on_face{face_points};
  for (size_t i = 0; i < face_points; ++i) {
    on_face.initialize(face_points, 0.0);
    get(get<::Tags::TempScalar<0>>(on_face))[i] = 1.0;
    const Values projected =
        ::dg::project_to_mortar(on_face, face_mesh, mortar_mesh, mortar_size);
    for (size_t j = 0; j < mortar_points; ++j) {
      to_mortar(j, i) = get(get<::Tags::TempScalar<0>>(projected))[j];
    }
  }
  Values on_mortar{mortar_points};
  for (size_t j = 0; j < mortar_points; ++j) {
    on_mortar.initialize(mortar_points, 0.0);
    get(get<::Tags::TempScalar<0>>(on_mortar))[j] = 1.0;
    const Values projected = ::dg::project_from_mortar(
        on_mortar, face_mesh, mortar_mesh, mortar_size);
    for (size_t i = 0; i < face_points; ++i) {
      from_mortar(i, j) = get(get<::Tags::TempScalar<0>>(projected))[i];
    }
  }
  return {std::move(to_mortar), std::move(from_mortar)};
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
