// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DgSubcell/FdPatch/FdPatchElementsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/Index.hpp"
#include "Domain/Block.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Domain.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/Interpolation/IrregularInterpolant.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::dg::subcell::fd_patch {
FdPatchElements::FdPatchElements(
    const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const double time, const ::domain::FunctionsOfTimeMap& functions_of_time,
    const size_t ghost_width,
    std::vector<GhostVariablesPart> ghost_variables_parts,
    const size_t number_of_packaged_variables,
    const size_t number_of_dg_packaged_variables,
    const size_t dg_packaged_variables_offset, const bool compute_cell_geometry)
    : evolution::patches::PatchElements(
          exec, domain, patch_table, patch, initial_refinement_levels,
          evolution::patches::Method::FiniteDifference),
      subcell_mesh_(evolution::dg::subcell::fd::mesh(
          dg_mesh(),
          evolution::dg::auto_number_of_subcell_points_coefficients)),
      compute_cell_geometry_(compute_cell_geometry) {
  const size_t number_of_elements = this->number_of_elements();

  // Ghost zones and data from DG neighbors
  check_cells_coincide_across_blocks(domain, elements(), patch_table, patch,
                                     ghost_width);
  ghost_zones_ = GhostZones<3>{
      exec,
      elements(),
      std::vector<DirectionalIdMap<3, std::optional<intrp::Irregular<3>>>>(
          number_of_elements),
      patch_table,
      patch,
      ghost_width,
      std::move(ghost_variables_parts)};
  padded_ghost_variables_ = ::fd::device::make_volume_view(
      exec, "FD patch ghost variables", number_of_elements,
      ghost_zones_.number_of_variables(), subcell_mesh_.extents(), ghost_width);
  received_ghost_data_ = Kokkos::View<double*>(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "FD patch received ghost data"),
      ghost_zones_.external_data_size());
  for (auto& buffer : send_data_) {
    buffer = Kokkos::View<double*>(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "FD patch send data"),
        ghost_zones_.send_data_size());
  }
  // All external faces exchange their data in device memory, and the patch
  // publishes its data for them
  const auto& external_faces = ghost_zones_.external_faces();
  face_patches_.reserve(external_faces.size());
  evolution::patches::DeviceOutbox outbox{.buffers = send_data_, .faces = {}};
  for (const auto& face : external_faces) {
    const size_t neighbor_patch = patch_table.location(face.neighbor).patch;
    face_patches_.push_back(neighbor_patch);
    if (not alg::found(device_neighbor_patches_, neighbor_patch)) {
      device_neighbor_patches_.push_back(neighbor_patch);
    }
    outbox.faces.emplace(
        DirectionalId<3>{face.direction, elements()[face.slot].id()},
        std::pair{face.send_offset, face.send_size});
  }
  std::ranges::sort(device_neighbor_patches_);
  if (has_external_faces()) {
    evolution::patches::publish_device_outbox(patch, "fd_ghost_cells",
                                              std::move(outbox));
  }
  remote_outboxes_ =
      evolution::patches::RemoteOutboxes{exec, patch, elements(), patch_table};
  remote_outboxes_.check_readers(device_neighbor_patches_);
  packaged_data_from_dg_ =
      PackagedDataFromDg<3>{exec,
                            elements(),
                            patch_table,
                            patch,
                            number_of_packaged_variables,
                            number_of_dg_packaged_variables,
                            dg_packaged_variables_offset};
  received_mortar_data_ = Kokkos::View<double*>(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "FD patch received mortar data"),
      packaged_data_from_dg_.received_data_size());

  // Geometry
  // The cell centers are needed to evaluate the maps there for the cell
  // geometry and for observations with a moving mesh
  logical_to_grid_ =
      logical_to_grid(exec, element_maps(), dg_mesh(),
                      compute_cell_geometry_ or mesh_is_moving());
  grid_to_inertial_ = Kokkos::View<evolution::patches::AffineGridToInertial*>(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "FD patch grid to inertial maps"),
      3 * number_of_elements);
  div_mesh_velocity_ = Kokkos::View<double*>(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "FD patch divergence of the mesh velocity"),
      number_of_elements);
  host_grid_to_inertial_ = decltype(host_grid_to_inertial_)(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "FD patch grid to inertial maps on the host"),
      grid_to_inertial_.size());
  host_div_mesh_velocity_ = decltype(host_div_mesh_velocity_)(
      Kokkos::view_alloc(
          exec, Kokkos::WithoutInitializing,
          "FD patch divergence of the mesh velocity on the host"),
      div_mesh_velocity_.size());
  Index<3> face_extents = subcell_mesh_.extents();
  ++face_extents[0];
  face_geometry_ = PatchVariables<inertial_face_tags>{
      exec, face_extents.product(), 3 * number_of_elements};
  cell_geometry_ = PatchVariables<inertial_cell_tags>{
      exec, subcell_mesh_.number_of_grid_points(), number_of_elements};
  if (compute_cell_geometry_) {
    time_dependent_geometry_ =
        TimeDependentGeometry{exec, dg_mesh(), number_of_elements};
    cell_inertial_geometry_ = PatchVariables<cell_geometry_tags>{
        exec, subcell_mesh_.number_of_grid_points(), number_of_elements};
    cell_mesh_velocity_ = PatchVariables<cell_mesh_velocity_tags>{
        exec, subcell_mesh_.number_of_grid_points(), number_of_elements};
  }
  if (mesh_is_moving()) {
    observation_cells_ = PatchVariables<cell_geometry_tags>{
        exec, subcell_mesh_.number_of_grid_points(), number_of_elements};
    host_observation_cells_ =
        PatchVariables<host_inertial_cell_tags, Kokkos::SharedHostPinnedSpace>{
            exec, subcell_mesh_.number_of_grid_points(), number_of_elements,
            PatchLayout::ElementMajor};
  }
  update_geometry(exec, time, functions_of_time);
}

Variables<host_logical_to_grid_cell_tags> FdPatchElements::host_cell_geometry(
    const size_t slot) const {
  // A copy of the handle to the same memory, which the result refers to
  auto host_cells = logical_to_grid_.host_cells;
  Variables<host_logical_to_grid_cell_tags> result{};
  set_data_ref_to_element(make_not_null(&result), host_cells, slot);
  return result;
}

void FdPatchElements::prepare_host_inertial_cell_geometry(
    const Kokkos::DefaultExecutionSpace& exec, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time) const {
  if (not mesh_is_moving()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::FdPatchElements::prepare_host_inertial_cell_geometry"};
  // Copies of the handles, which refer to the same data, so the buffers can
  // be filled in this const function
  auto cells = observation_cells_;
  ::domain::inertial_geometry_on_device<false>(
      exec, make_not_null(&cells), logical_to_grid_.cell_points,
      device_maps_at(exec, time, functions_of_time));
  // The tags differ, but the components are the same
  static_assert(
      PatchVariables<cell_geometry_tags>::number_of_independent_components ==
      PatchVariables<
          host_inertial_cell_tags>::number_of_independent_components);
  PatchVariables<cell_geometry_tags, Kokkos::SharedHostPinnedSpace> host_cells{
      host_observation_cells_.view().data(),
      host_observation_cells_.number_of_grid_points(),
      host_observation_cells_.number_of_elements(),
      host_observation_cells_.layout()};
  deep_copy(exec, make_not_null(&host_cells), cells);
  exec.fence("fd_patch::FdPatchElements::prepare_host_inertial_cell_geometry");
}

const PatchVariables<cell_geometry_tags>&
FdPatchElements::observation_cell_geometry(
    const Kokkos::DefaultExecutionSpace& exec, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time) const {
  if (not mesh_is_moving()) {
    if (not compute_cell_geometry_) {
      ERROR("The cell geometry of FD patch "
            << patch()
            << " for observations on the device is only kept with "
               "compute_cell_geometry.");
    }
    return cell_inertial_geometry_;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::FdPatchElements::observation_cell_geometry"};
  // A copy of the handle, which refers to the same data, so the buffer can be
  // filled in this const function
  auto cells = observation_cells_;
  ::domain::inertial_geometry_on_device<false>(
      exec, make_not_null(&cells), logical_to_grid_.cell_points,
      device_maps_at(exec, time, functions_of_time));
  return observation_cells_;
}

Variables<host_inertial_cell_tags> FdPatchElements::host_inertial_cell_geometry(
    const size_t slot) const {
  Variables<host_inertial_cell_tags> result{};
  if (mesh_is_moving()) {
    auto host_cells = host_observation_cells_;
    set_data_ref_to_element(make_not_null(&result), host_cells, slot);
  } else {
    // The grid coordinates and the logical to grid Jacobians, since the grid
    // to inertial map is the identity
    const auto& grid_cells = logical_to_grid_.host_cells;
    static_assert(
        PatchVariables<
            host_logical_to_grid_cell_tags>::number_of_independent_components ==
        PatchVariables<
            host_inertial_cell_tags>::number_of_independent_components);
    const PatchVariables<host_inertial_cell_tags, Kokkos::HostSpace> host_cells{
        grid_cells.view().data(), grid_cells.number_of_grid_points(),
        grid_cells.number_of_elements(), grid_cells.layout()};
    set_data_ref_to_element(make_not_null(&result), host_cells, slot);
  }
  return result;
}

void FdPatchElements::update_geometry(
    const Kokkos::DefaultExecutionSpace& exec, const double time,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  if (geometry_computed_ and not mesh_is_moving()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::FdPatchElements::update_geometry"};
  // The maps of the blocks for device kernels
  const bool all_affine = update_device_maps(exec, time, functions_of_time);
  if (all_affine) {
    std::vector<evolution::patches::AffineGridToInertial> maps(
        number_of_maps());
    // `update_device_maps` checked that the maps are affine, either because
    // their device versions are or at the corners of the elements, so they
    // aren't sampled again
    const tnsr::I<DataVector, 3, Frame::Grid> no_sample_points{};
    for (size_t map = 0; map < maps.size(); ++map) {
      maps[map] = evolution::patches::affine_grid_to_inertial(
          this->map(map), time, functions_of_time, no_sample_points);
    }
    const size_t number_of_elements = this->number_of_elements();
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      const evolution::patches::AffineGridToInertial& map =
          maps[map_of_slot(slot)];
      for (size_t d = 0; d < 3; ++d) {
        host_grid_to_inertial_(d * number_of_elements + slot) = map;
      }
      host_div_mesh_velocity_(slot) = map.div_mesh_velocity;
    }
    Kokkos::deep_copy(exec, grid_to_inertial_, host_grid_to_inertial_);
    Kokkos::deep_copy(exec, div_mesh_velocity_, host_div_mesh_velocity_);
    inertial_geometry_on_device(exec, make_not_null(&face_geometry_),
                                make_not_null(&cell_geometry_),
                                logical_to_grid_, grid_to_inertial_);
  } else if (not compute_cell_geometry_) {
    ERROR("The grid to inertial map of an element of FD patch "
          << patch()
          << " isn't affine. Only patches that compute the cell geometry (e.g. "
             "of systems that evolve the spacetime) support such maps.");
  }
  if (compute_cell_geometry_) {
    time_dependent_geometry_.compute_cells(
        exec, make_not_null(&cell_inertial_geometry_),
        make_not_null(&cell_mesh_velocity_), logical_to_grid_, device_maps());
    if (not all_affine) {
      time_dependent_geometry_.compute_faces(exec,
                                             make_not_null(&face_geometry_));
      // The determinant at the cell centers, which the affine path computes
      // from the maps
      Kokkos::deep_copy(
          exec,
          get(get<::Tags::PatchView<Tags::CellDetInverseJacobian>>(
              cell_geometry_)),
          get(get<::Tags::PatchView<::domain::Tags::DetInvJacobian<
                  Frame::ElementLogical, Frame::Inertial>>>(
              cell_inertial_geometry_)));
    }
  }
  maps_are_affine_ = all_affine;
  geometry_computed_ = true;
}

void FdPatchElements::fill_ghost_zones(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Kokkos::View<const double*>>& ghost_variables) {
  ghost_zones_.fill_from_patch(exec, padded_ghost_variables_, ghost_variables);
}

void FdPatchElements::enqueue_boundary_data(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Kokkos::View<const double*>>& ghost_variables) {
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::FdPatchElements::enqueue_boundary_data"};
  device_data_buffer_ = 1 - device_data_buffer_;
  const auto& send_data = gsl::at(send_data_, device_data_buffer_);
  ghost_zones_.slice_for_external(exec, send_data, ghost_variables);
  remote_outboxes_.enqueue(exec, device_data_buffer_);
}

bool FdPatchElements::received_all(
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages) const {
  return device_messages.size() >= device_neighbor_patches_.size();
}

void FdPatchElements::build_device_reads(
    const Kokkos::DefaultExecutionSpace& exec) {
  // The faces of the packaged data from DG neighbors, by direction and element
  std::unordered_map<DirectionalId<3>, size_t> packaged_faces{};
  const auto& dg_faces = packaged_data_from_dg_.faces();
  for (size_t f = 0; f < dg_faces.size(); ++f) {
    packaged_faces.emplace(DirectionalId<3>{dg_faces[f].direction,
                                            elements()[dg_faces[f].slot].id()},
                           f);
  }
  const auto& external_faces = ghost_zones_.external_faces();
  device_reads_.clear();
  for (const size_t neighbor_patch : device_neighbor_patches_) {
    // FD neighbors send the ghost data for this patch's ghost zones, DG
    // neighbors their ghost variables (projected to the subcells by
    // `GhostZones::fill_from_external()`) and their packaged data
    const auto first_face = std::ranges::find(face_patches_, neighbor_patch);
    const bool neighbor_is_dg =
        external_faces[static_cast<size_t>(
                           std::distance(face_patches_.begin(), first_face))]
            .neighbor_is_dg;
    const auto ghost_data = evolution::patches::device_outbox(
        patch(), neighbor_patch,
        neighbor_is_dg ? "dg_ghost_variables" : "fd_ghost_cells");
    const auto packaged_data = neighbor_is_dg
                                   ? evolution::patches::device_outbox(
                                         patch(), neighbor_patch, "dg_packaged")
                                   : evolution::patches::DeviceOutbox{};
    std::vector<evolution::patches::DeviceBlockCopies::Block> ghost_blocks{};
    std::vector<evolution::patches::DeviceBlockCopies::Block> packaged_blocks{};
    for (size_t f = 0; f < external_faces.size(); ++f) {
      const auto& face = external_faces[f];
      if (face_patches_[f] != neighbor_patch) {
        continue;
      }
      // The neighbor's face toward this element
      const DirectionalId<3> neighbor_face{face.direction_from_neighbor,
                                           face.neighbor};
      const ElementId<3>& element_id = elements()[face.slot].id();
      const auto ghost = ghost_data.faces.find(neighbor_face);
      if (ghost == ghost_data.faces.end() or
          ghost->second.second != face.data_size) {
        ERROR("The patch " << neighbor_patch << " doesn't publish "
                           << face.data_size << " ghost values of the face "
                           << neighbor_face << " for the element " << element_id
                           << " of an FD patch");
      }
      ghost_blocks.push_back({.source = ghost->second.first,
                              .destination = face.data_offset,
                              .size = face.data_size});
      if (not neighbor_is_dg) {
        continue;
      }
      const auto packaged = packaged_data.faces.find(neighbor_face);
      const auto dg_face =
          packaged_faces.find(DirectionalId<3>{face.direction, element_id});
      if (packaged == packaged_data.faces.end() or
          dg_face == packaged_faces.end() or
          packaged->second.second != dg_faces[dg_face->second].data_size) {
        ERROR("The DG patch " << neighbor_patch
                              << " doesn't publish the packaged data of the "
                                 "face "
                              << neighbor_face << " for the element "
                              << element_id << " of an FD patch");
      }
      const auto& packaged_face = dg_faces[dg_face->second];
      packaged_blocks.push_back({.source = packaged->second.first,
                                 .destination = packaged_face.data_offset,
                                 .size = packaged_face.data_size});
    }
    device_reads_.push_back(DeviceReads{
        .ghost_data = ghost_data.buffers,
        .packaged_data = packaged_data.buffers,
        .ghost_copies =
            evolution::patches::DeviceBlockCopies{exec, ghost_blocks},
        .packaged_copies =
            evolution::patches::DeviceBlockCopies{exec, packaged_blocks}});
  }
}

void FdPatchElements::receive(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages) {
  if (not has_external_faces()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::FdPatchElements::receive"};
  if (device_reads_.empty()) {
    build_device_reads(exec);
  }
  if (device_messages.size() != device_neighbor_patches_.size()) {
    ERROR("Got " << device_messages.size()
                 << " notices of data in device memory instead of one from "
                    "each of the patches "
                 << device_neighbor_patches_);
  }
  for (const auto& [sender, buffer] : device_messages) {
    const auto it = std::ranges::find(device_neighbor_patches_, sender);
    if (it == device_neighbor_patches_.end() or buffer > 1) {
      ERROR("Got a notice of data in device memory from patch "
            << sender << " (buffer " << buffer
            << "), which isn't one of the patches "
            << device_neighbor_patches_);
    }
    const DeviceReads& reads = device_reads_[static_cast<size_t>(
        std::distance(device_neighbor_patches_.begin(), it))];
    reads.ghost_copies.apply(exec, received_ghost_data_,
                             gsl::at(reads.ghost_data, buffer));
    reads.packaged_copies.apply(exec, received_mortar_data_,
                                gsl::at(reads.packaged_data, buffer));
  }
  ghost_zones_.fill_from_external(exec, padded_ghost_variables_,
                                  received_ghost_data_);
}
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
