// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <tuple>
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

namespace evolution::dg::dg_patch {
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
      geometry_(exec, element_maps(), dg_mesh()),
      face_directions_(dg_patch::face_directions(dg_mesh())) {
  const Mesh<3>& mesh = dg_mesh();
  const size_t number_of_elements = this->number_of_elements();
  const auto face_index = [this](const Direction<3>& direction) {
    const auto it = alg::find(face_directions_, direction);
    return it == face_directions_.end() ? face_directions_.size()
                                        : static_cast<size_t>(std::distance(
                                              face_directions_.begin(), it));
  };
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    const Direction<3>& direction = face_directions_[face];
    const Mesh<2> face_mesh = mesh.slice_away(direction.dimension());
    const size_t number_of_face_points = face_mesh.number_of_grid_points();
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
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      const Element<3>& element = elements()[slot];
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
      // filled cylinders), as `HostFaces` and `Initialization::Mortars` set
      // it up
      const Mesh<2> interface_mesh = mesh.on_interface(direction.dimension());
      // The mortar with a conforming neighbor, if the face's data can be
      // exchanged with it in device memory: a DG neighbor whose face has the
      // same bases (patches of other kinds can have other bases on the face,
      // e.g. cylinder centers and their wedges), so that there is a mortar.
      // Each side sends its packaged data on the mortar, projected if needed,
      // as `HostFaces` does.
      const auto mortar_with =
          [&](const ElementId<3>& neighbor_id) -> std::optional<ExchangedFace> {
        const auto& neighbor_location = patch_table.location(neighbor_id);
        if (patch_table.method(neighbor_location.patch) !=
            evolution::patches::Method::DiscontinuousGalerkin) {
          return std::nullopt;
        }
        const OrientationMap<3>& orientation =
            neighbors.orientation(neighbor_id);
        const Direction<3> neighbor_direction =
            orientation(direction).opposite();
        const Mesh<3>& neighbor_mesh =
            patch_table.dg_mesh(neighbor_location.patch);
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
        // The points of the neighbor's data on its mortar (or face, if it
        // doesn't project) in our order, as the neighbor orients its data
        // before sending it
        const Element<3> neighbor = ::domain::create_initial_element(
            neighbor_id, domain.blocks(), initial_refinement_levels);
        const OrientationMap<3>& neighbor_orientation =
            neighbor.neighbors()
                .at(neighbor_direction)
                .orientation(element.id());
        const Mesh<2> neighbor_mortar_mesh = orient_mesh_on_slice(
            mortar_mesh, direction.dimension(), orientation);
        DataVector neighbor_points{
            neighbor_mortar_mesh.number_of_grid_points()};
        for (size_t i = 0; i < neighbor_points.size(); ++i) {
          neighbor_points[i] = static_cast<double>(i);
        }
        const DataVector oriented_points = orient_variables_on_slice(
            neighbor_points, neighbor_mortar_mesh.extents(),
            neighbor_direction.dimension(), neighbor_orientation);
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
        for (const double point : oriented_points) {
          result.neighbor_points.push_back(
              static_cast<size_t>(std::lround(point)));
        }
        // No projection on the neighbor's side either
        result.same_points = not result.projected and
                             not result.neighbor_has_mortars and
                             interface_mesh.number_of_grid_points() ==
                                 neighbor_face_mesh.number_of_grid_points();
        return result;
      };
      if (not neighbors.are_conforming()) {
        host_faces_.emplace_back(slot, face);
        continue;
      }
      std::vector<ExchangedFace> mortars{};
      for (const ElementId<3>& neighbor_id : neighbors) {
        auto mortar = mortar_with(neighbor_id);
        if (not mortar.has_value()) {
          break;
        }
        mortars.push_back(std::move(*mortar));
      }
      if (mortars.size() != neighbors.size()) {
        host_faces_.emplace_back(slot, face);
        continue;
      }
      // A single neighbor in the patch at the same points: the exterior data
      // is gathered from the neighbor's packaged data on the device, as
      // `internal_mortar_data` needs no projection. All other faces exchange
      // their data on their mortars with the neighbors' patches (or the
      // patch itself) in device memory.
      if (not(mortars.size() == 1 and mortars.front().same_points and
              mortars.front().neighbor_patch == patch)) {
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
          mesh.slice_away(neighbor_direction.dimension());
      DataVector neighbor_points{neighbor_face_mesh.number_of_grid_points()};
      for (size_t i = 0; i < neighbor_points.size(); ++i) {
        neighbor_points[i] = static_cast<double>(i);
      }
      const DataVector oriented_points = orient_variables_on_slice(
          neighbor_points, neighbor_face_mesh.extents(),
          neighbor_direction.dimension(), neighbor_orientation);
      ASSERT(oriented_points.size() == number_of_face_points,
             "The oriented face of the neighbor has " << oriented_points.size()
                                                      << " points instead of "
                                                      << number_of_face_points);
      host_slot(slot) = static_cast<int>(neighbor_slot);
      host_face(slot) = face_index(neighbor_direction);
      host_is_gathered(slot) = true;
      for (size_t f = 0; f < number_of_face_points; ++f) {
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

  // The host faces and boundary faces by direction
  const auto by_direction =
      [this, &exec](
          const gsl::not_null<std::vector<HostFacesInDirection>*> in_directions,
          const std::vector<std::pair<size_t, size_t>>& faces) {
        in_directions->resize(face_directions_.size());
        for (size_t f = 0; f < faces.size(); ++f) {
          (*in_directions)[faces[f].second].host_faces.push_back(f);
        }
        for (auto& in_direction : *in_directions) {
          if (in_direction.host_faces.empty()) {
            continue;
          }
          in_direction.slots = Kokkos::View<size_t*>{
              Kokkos::view_alloc(exec, "DgPatchElements face slots"),
              in_direction.host_faces.size()};
          const auto host_slots =
              Kokkos::create_mirror_view(in_direction.slots);
          for (size_t k = 0; k < in_direction.host_faces.size(); ++k) {
            host_slots(k) = faces[in_direction.host_faces[k]].first;
          }
          Kokkos::deep_copy(exec, in_direction.slots, host_slots);
          // The host mirror is freed at the end of the iteration
          exec.fence("evolution::dg::dg_patch::DgPatchElements");
        }
      };
  by_direction(make_not_null(&host_faces_in_direction_), host_faces_);
  by_direction(make_not_null(&boundary_faces_in_direction_), boundary_faces_);
  update_geometry(exec, time, functions_of_time);
}

void gather_elements(
    const Kokkos::DefaultExecutionSpace& exec, const HostBatchView& destination,
    const Kokkos::View<const double***, Kokkos::LayoutLeft>& source,
    const Kokkos::View<const size_t*>& slots) {
  ASSERT(destination.extent(0) == source.extent(0) and
             destination.extent(1) == source.extent(1) and
             destination.extent(2) == slots.extent(0),
         "The destination ("
             << destination.extent(0) << " points, " << destination.extent(1)
             << " components, " << destination.extent(2)
             << " elements) doesn't fit the " << slots.extent(0)
             << " slots of the source (" << source.extent(0) << " points, "
             << source.extent(1) << " components)");
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::gather_elements",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {destination.extent(0), destination.extent(1),
           destination.extent(2)}),
      KOKKOS_LAMBDA(const size_t i, const size_t c, const size_t k) {
        destination(i, c, k) = source(i, c, slots(k));
      });
}

void scatter_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutLeft>& destination,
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
  geometry_.update(exec, device_maps(), mesh_is_moving());
}

auto DgPatchElements::host_inertial_geometry(
    const size_t slot, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time) const
    -> HostGeometry {
  return host_inertial_geometry(slot, time, functions_of_time, dg_mesh());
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
    const Kokkos::View<double***, Kokkos::LayoutLeft>& destination,
    const Kokkos::View<const double***, Kokkos::LayoutLeft>& source,
    const Kokkos::View<const size_t*>& slots) {
  ASSERT(destination.extent(0) == source.extent(0) and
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
    const Kokkos::View<double***, Kokkos::LayoutLeft>& destination,
    const Kokkos::View<const double***, Kokkos::LayoutLeft>& source,
    const Kokkos::View<const size_t*>& slots, const bool add) {
  ASSERT(destination.extent(0) == source.extent(0) and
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
    const Kokkos::View<double***, Kokkos::LayoutLeft>& batch,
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
  using Stage = DeviceMatrixStages::Stage;
  return {DeviceMatrixStages{{Stage{1, {std::move(to_mortar)}}},
                             Index<3>{1, face_points, 1}},
          DeviceMatrixStages{{Stage{1, {std::move(from_mortar)}}},
                             Index<3>{1, mortar_points, 1}}};
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
