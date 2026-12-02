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
    const size_t dg_packaged_variables_offset, const bool compute_cell_geometry,
    const std::vector<bool>& local_patches)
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
  // The faces with neighbors in DG patches of this process exchange their
  // data in device memory, and the patch publishes its data for them
  const auto& external_faces = ghost_zones_.external_faces();
  device_faces_.assign(external_faces.size(), false);
  device_face_patches_.assign(external_faces.size(), 0);
  evolution::patches::DeviceOutbox outbox{.buffers = send_data_, .faces = {}};
  for (size_t f = 0; f < external_faces.size(); ++f) {
    const auto& face = external_faces[f];
    const auto location = patch_table.location(face.neighbor);
    if (not location.has_value() or location->patch >= local_patches.size() or
        not local_patches[location->patch] or
        patch_table.method(location->patch) !=
            evolution::patches::Method::DiscontinuousGalerkin) {
      continue;
    }
    device_faces_[f] = true;
    device_face_patches_[f] = location->patch;
    if (not alg::found(device_neighbor_patches_, location->patch)) {
      device_neighbor_patches_.push_back(location->patch);
    }
    outbox.faces.emplace(
        DirectionalId<3>{face.direction, elements()[face.slot].id()},
        std::pair{face.send_offset, face.send_size});
  }
  std::ranges::sort(device_neighbor_patches_);
  if (not device_neighbor_patches_.empty()) {
    evolution::patches::publish_device_outbox(patch, "fd_ghost_cells",
                                              std::move(outbox));
  }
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
  // Pinned, so that copies between them and the device don't wait for the
  // device
  const auto pinned_buffer = [&exec](const std::string& label,
                                     const size_t size) {
    return HostBuffer{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, label), size};
  };
  host_received_ghost_data_ = pinned_buffer(
      "FD patch received ghost data on the host", received_ghost_data_.size());
  host_received_mortar_data_ =
      pinned_buffer("FD patch received mortar data on the host",
                    received_mortar_data_.size());
  host_send_data_ =
      pinned_buffer("FD patch send data on the host", send_data_[0].size());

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
            exec, subcell_mesh_.number_of_grid_points(), number_of_elements};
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
  // The tags differ, but the layouts are the same
  Kokkos::deep_copy(exec, host_observation_cells_.view(), cells.view());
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
    PatchVariables<host_inertial_cell_tags, Kokkos::HostSpace> host_cells{
        logical_to_grid_.host_cells.view()};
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
  Kokkos::deep_copy(exec, host_send_data_, send_data);
}

std::vector<OutgoingBoundaryData<3>> FdPatchElements::boundary_data_to_send(
    const std::vector<RdmpTciData>& rdmp_tci_data,
    const TimeStepId& next_time_step_id, const int tci_status,
    const size_t integration_order) const {
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::FdPatchElements::boundary_data_to_send"};
  return pack_boundary_data(
      ghost_zones_,
      gsl::span<const double>{host_send_data_.data(), host_send_data_.size()},
      element_ids(), dg_mesh(), rdmp_tci_data, next_time_step_id, tci_status,
      integration_order, device_faces_);
}

std::vector<OutgoingInitialRdmpData<3>> FdPatchElements::initial_rdmp_data(
    const std::vector<RdmpTciData>& rdmp_tci_data) const {
  return initial_rdmp_data_for_dg_neighbors(ghost_zones_, element_ids(),
                                            rdmp_tci_data);
}

size_t FdPatchElements::number_of_dg_faces() const {
  return fd_patch::number_of_dg_faces(ghost_zones_);
}

bool FdPatchElements::received_all(
    const evolution::patches::Tags::BoundaryDataInbox<3>::messages_type&
        messages,
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages) const {
  return device_messages.size() >= device_neighbor_patches_.size() and
         received_all_boundary_data(ghost_zones_, element_ids(), messages,
                                    device_faces_);
}

void FdPatchElements::build_device_reads(
    const Kokkos::DefaultExecutionSpace& exec) {
  // The faces of each neighbor patch, as (external face, face of the
  // packaged data from DG)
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
    const auto ghost_variables = evolution::patches::published_device_outbox(
        neighbor_patch, "dg_ghost_variables");
    const auto packaged_data = evolution::patches::published_device_outbox(
        neighbor_patch, "dg_packaged");
    std::vector<evolution::patches::DeviceBlockCopies::Block> ghost_blocks{};
    std::vector<evolution::patches::DeviceBlockCopies::Block> packaged_blocks{};
    for (size_t f = 0; f < external_faces.size(); ++f) {
      const auto& face = external_faces[f];
      if (not device_faces_[f] or device_face_patches_[f] != neighbor_patch) {
        continue;
      }
      // The neighbor's face toward this element
      const DirectionalId<3> neighbor_face{face.direction_from_neighbor,
                                           face.neighbor};
      const ElementId<3>& element_id = elements()[face.slot].id();
      const auto ghost = ghost_variables.faces.find(neighbor_face);
      const auto packaged = packaged_data.faces.find(neighbor_face);
      const auto dg_face =
          packaged_faces.find(DirectionalId<3>{face.direction, element_id});
      if (ghost == ghost_variables.faces.end() or
          packaged == packaged_data.faces.end() or
          dg_face == packaged_faces.end()) {
        ERROR("The DG patch "
              << neighbor_patch << " doesn't publish the data of the face "
              << neighbor_face << " for the element " << element_id
              << " of an FD patch");
      }
      const auto& packaged_face = dg_faces[dg_face->second];
      if (ghost->second.second != face.data_size or
          packaged->second.second != packaged_face.data_size) {
        ERROR("The DG patch "
              << neighbor_patch << " publishes " << ghost->second.second
              << " ghost values and " << packaged->second.second
              << " packaged values of the face " << neighbor_face
              << " but the FD element " << element_id << " expects "
              << face.data_size << " and " << packaged_face.data_size);
      }
      ghost_blocks.push_back({.source = ghost->second.first,
                              .destination = face.data_offset,
                              .size = face.data_size});
      packaged_blocks.push_back({.source = packaged->second.first,
                                 .destination = packaged_face.data_offset,
                                 .size = packaged_face.data_size});
    }
    device_reads_.push_back(DeviceReads{
        .ghost_variables = ghost_variables.buffers,
        .packaged_data = packaged_data.buffers,
        .ghost_copies =
            evolution::patches::DeviceBlockCopies{exec, ghost_blocks},
        .packaged_copies =
            evolution::patches::DeviceBlockCopies{exec, packaged_blocks}});
  }
}

void FdPatchElements::receive(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::patches::Tags::BoundaryDataInbox<3>::messages_type&
        messages,
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages,
    const size_t number_of_rdmp_values) {
  if (not has_external_faces()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::FdPatchElements::receive"};
  const auto& host_ghost_data = host_received_ghost_data_;
  const auto& host_mortar_data = host_received_mortar_data_;
  unpack_boundary_data(
      gsl::span<double>{host_ghost_data.data(), host_ghost_data.size()},
      gsl::span<double>{host_mortar_data.data(), host_mortar_data.size()},
      ghost_zones_, packaged_data_from_dg_, dg_mesh(), element_ids(), messages,
      number_of_rdmp_values, device_faces_);
  Kokkos::deep_copy(exec, received_ghost_data_, host_ghost_data);
  Kokkos::deep_copy(exec, received_mortar_data_, host_mortar_data);
  // The data of the faces with neighbors in DG patches of the process, read
  // from their outboxes after the copies from the host, which overwrite
  // these faces
  if (not device_neighbor_patches_.empty()) {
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
                               gsl::at(reads.ghost_variables, buffer));
      reads.packaged_copies.apply(exec, received_mortar_data_,
                                  gsl::at(reads.packaged_data, buffer));
    }
  }
  ghost_zones_.fill_from_external(exec, padded_ghost_variables_,
                                  received_ghost_data_);
  // The host buffers mustn't change until the copies are done. They change
  // only in the next `receive()`, and the boundary data of the next substep
  // is sent before that, which waits for `exec`.
}
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
