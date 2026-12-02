// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/HostFaces.hpp"

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/OrientationMapHelpers.hpp"
#include "Evolution/DiscontinuousGalerkin/BoundaryData.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/Mortars.hpp"
#include "Evolution/DiscontinuousGalerkin/InterfaceDataPolicy.hpp"
#include "Evolution/DiscontinuousGalerkin/InterpolatedBoundaryData.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarData.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarInfo.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/MortarHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Projection.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::dg::dg_patch {
namespace HostFaces_detail {
// The values of `variables` as a `DataVector` that owns them
template <typename Tags>
DataVector to_data_vector(const Variables<Tags>& variables) {
  DataVector result(variables.size());
  std::copy(variables.data(), variables.data() + variables.size(),
            result.begin());
  return result;
}
}  // namespace HostFaces_detail

template <typename BoundaryCorrection, typename EvolvedTags>
HostFaces<BoundaryCorrection, EvolvedTags>::HostFaces(
    const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table,
    const std::vector<Element<3>>& elements, const Mesh<3>& mesh,
    const std::vector<std::pair<size_t, Direction<3>>>& host_faces,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const std::vector<std::array<size_t, 3>>& initial_extents,
    const Spectral::Quadrature quadrature, const bool interpolate_on_device,
    const std::vector<bool>& local_patches)
    : mesh_(mesh) {
  const Spectral::Basis i1_basis{Spectral::Basis::Legendre};
  const auto in_local_patch = [&patch_table,
                               &local_patches](const ElementId<3>& id) {
    const auto location = patch_table.location(id);
    return location.has_value() and location->patch < local_patches.size() and
           local_patches[location->patch];
  };
  // Whether the faces of the non-conforming interface of the face of
  // `element` in `direction` with several neighbors exchange their data in
  // device memory: the neighbors interpolate on the device, and all faces are
  // in DG patches of this process, the neighbors in patches other than the
  // element's. Both sides of the interface decide the same.
  const auto nonconforming_on_device = [&](const Element<3>& element,
                                           const Direction<3>& direction) {
    const auto& neighbors = element.neighbors().at(direction);
    if (not interpolate_on_device or neighbors.size() < 2 or
        neighbors.are_conforming() or not in_local_patch(element.id())) {
      return false;
    }
    const size_t patch = patch_table.location(element.id())->patch;
    const auto is_dg = [&patch_table](const size_t p) {
      return patch_table.method(p) ==
             evolution::patches::Method::DiscontinuousGalerkin;
    };
    return is_dg(patch) and
           alg::all_of(neighbors, [&](const ElementId<3>& neighbor) {
             if (not in_local_patch(neighbor)) {
               return false;
             }
             const size_t neighbor_patch =
                 patch_table.location(neighbor)->patch;
             return neighbor_patch != patch and is_dg(neighbor_patch);
           });
  };
  for (const auto& [slot, direction] : host_faces) {
    const Element<3>& element = elements[slot];
    if (element.external_boundaries().contains(direction)) {
      ERROR("DG patches don't support external boundaries yet, but the element "
            << element.id() << " has one in the direction " << direction);
    }
    // The neighbor meshes and the mortars of the element, as
    // `Initialization::Domain` and `Initialization::Mortars` set them up
    ::dg::MortarMap<3, Mesh<3>> neighbor_meshes{};
    for (const auto& [neighbor_direction, neighbors] : element.neighbors()) {
      for (const auto& neighbor : neighbors) {
        const auto& neighbor_block = domain.blocks()[neighbor.block_id()];
        if (neighbors.are_conforming()) {
          neighbor_meshes.emplace(
              DirectionalId<3>{neighbor_direction, neighbor},
              neighbors.orientation(neighbor).inverse_map()(
                  ::domain::create_initial_mesh(initial_extents, neighbor_block,
                                                neighbor, i1_basis,
                                                quadrature)));
        } else if (element.face_types().at(neighbor_direction) ==
                   ::domain::FaceType::SingleNonconforming) {
          neighbor_meshes.emplace(
              DirectionalId<3>{neighbor_direction, neighbor},
              ::domain::create_initial_mesh(initial_extents, neighbor_block,
                                            neighbor, i1_basis, quadrature));
        }
      }
    }
    auto mortar_infos = evolution::dg::Initialization::detail::mortar_infos(
        domain, element, mesh, neighbor_meshes, LtsMode::Off);
    const auto mortar_meshes =
        std::get<0>(evolution::dg::Initialization::detail::mortars_apply_impl(
            element, TimeStepId{}, mesh, neighbor_meshes));

    Face face{};
    face.slot = slot;
    face.element_id = element.id();
    face.direction = direction;
    face.face_mesh = mesh.on_interface(direction.dimension());
    const auto& neighbors = element.neighbors().at(direction);
    face.multiple_nonconforming =
        neighbors.size() > 1 and not neighbors.are_conforming();
    const auto add_mortar = [&](const ElementId<3>& neighbor,
                                const ElementId<3>& mortar_element) {
      Mortar mortar{};
      mortar.id = DirectionalId<3>{direction, mortar_element};
      mortar.neighbor = neighbor;
      mortar.orientation = neighbors.orientation(neighbor);
      mortar.info = std::move(mortar_infos.at(mortar.id));
      mortar.mortar_mesh = mortar_meshes.at(mortar.id);
      mortar.needs_projection =
          not face.multiple_nonconforming and
          mortar.info.interface_data_policy() !=
              InterfaceDataPolicy::NonconformingSelfInterpolates and
          Spectral::needs_projection(face.face_mesh, mortar.mortar_mesh,
                                     mortar.info.mortar_size());
      const auto location = patch_table.location(neighbor);
      mortar.neighbor_is_dg = not location.has_value();
      mortar.neighbor_is_fd = location.has_value() and
                              patch_table.method(location->patch) ==
                                  evolution::patches::Method::FiniteDifference;
      if (mortar.neighbor_is_fd and
          (neighbors.size() != 1 or
           mortar.info.interface_data_policy() !=
               InterfaceDataPolicy::CopyProject or
           Spectral::needs_projection(face.face_mesh, mortar.mortar_mesh,
                                      mortar.info.mortar_size()))) {
        ERROR(
            "DG patches only support FD neighbors that are the only neighbor"
            " of a face, aligned and with the same mesh, but the element "
            << element.id() << " has the FD neighbor " << neighbor
            << " in the direction " << direction);
      }
      mortar.interpolated_on_device =
          interpolate_on_device and not face.multiple_nonconforming and
          mortar.info.interface_data_policy() ==
              InterfaceDataPolicy::NonconformingSelfInterpolates;
      if (mortar.neighbor_is_fd) {
        face.exchanged_on_device = in_local_patch(neighbor);
      } else if (mortar.interpolated_on_device and neighbors.size() == 1 and
                 in_local_patch(neighbor)) {
        // The neighbor's face averages the data of its neighbors
        const Element<3> neighbor_element = ::domain::create_initial_element(
            neighbor, domain.blocks(), initial_refinement_levels);
        face.exchanged_on_device = nonconforming_on_device(
            neighbor_element, mortar.orientation(direction.opposite()));
      }
      face.mortars.push_back(std::move(mortar));
    };
    if (face.multiple_nonconforming) {
      add_mortar(*neighbors.begin(), element.id());
      for (const auto& neighbor : neighbors) {
        face.neighbors.push_back(neighbor);
        face.neighbor_orientations.push_back(neighbors.orientation(neighbor));
        face.neighbors_are_dg.push_back(
            not patch_table.location(neighbor).has_value());
      }
      face.exchanged_on_device = nonconforming_on_device(element, direction);
      if (not face.exchanged_on_device) {
        face.neighbors_received.resize(face.neighbors.size(), false);
        number_of_messages_ += face.neighbors.size();
        for (size_t n = 0; n < face.neighbors.size(); ++n) {
          outgoing_.emplace_back(faces_.size(), n);
        }
      }
    } else {
      for (const auto& neighbor : neighbors) {
        add_mortar(neighbor, neighbor);
      }
      if (not face.exchanged_on_device) {
        for (size_t m = 0; m < face.mortars.size(); ++m) {
          ++number_of_messages_;
          outgoing_.emplace_back(faces_.size(), m);
        }
      }
    }
    for (const Mortar& mortar : face.mortars) {
      if (mortar.info.time_stepping_policy() != LtsMode::Off) {
        ERROR("DG patches only support global time stepping, but the mortar "
              << mortar.id << " has the time stepping policy "
              << mortar.info.time_stepping_policy());
      }
    }
    face_indices_.emplace(DirectionalId<3>{direction, element.id()},
                          faces_.size());
    faces_.push_back(std::move(face));
  }
}

template <typename BoundaryCorrection, typename EvolvedTags>
std::vector<evolution::patches::OutgoingBoundaryData<3>>
HostFaces<BoundaryCorrection, EvolvedTags>::messages(
    const std::vector<PackagedData>& packaged_data,
    const TimeStepId& next_time_step_id, const size_t integration_order,
    const std::vector<gsl::span<const double>>& ghost_data) const {
  ASSERT(packaged_data.size() == faces_.size(),
         "Got the packaged data of " << packaged_data.size()
                                     << " faces instead of " << faces_.size());
  const Kokkos::Profiling::ScopedRegion loop_region{
      "dg_patch::HostFaces::messages"};
  // Elements of DG patches can't use FD: no ghost data, TCI status 0
  constexpr int tci_status = 0;
  // Each message is packed independently, on the PEs of the node that are
  // idle, into its place in the order of `outgoing_`
  std::vector<evolution::patches::OutgoingBoundaryData<3>> result(
      outgoing_.size());
  Parallel::parallel_for_on_node(outgoing_.size(), [&](const size_t m) {
    const auto [f, index] = outgoing_[m];
    const Face& face = faces_[f];
    const Direction<3>& direction = face.direction;
    const auto message = [&](const ElementId<3>& neighbor, const bool is_dg,
                             const OrientationMap<3>& orientation,
                             evolution::dg::BoundaryData<3> data) {
      // As `send_data_for_fluxes`
      return evolution::patches::OutgoingBoundaryData<3>{
          neighbor, is_dg,
          DirectionalId<3>{orientation(direction.opposite()), face.element_id},
          std::move(data)};
    };
    if (face.multiple_nonconforming) {
      const Mortar& mortar = face.mortars.front();
      result[m] = message(
          face.neighbors[index], face.neighbors_are_dg[index],
          face.neighbor_orientations[index],
          evolution::dg::BoundaryData<3>{
              mesh_, mesh_, mortar.mortar_mesh, std::nullopt,
              HostFaces_detail::to_data_vector(packaged_data[f]),
              next_time_step_id, tci_status, integration_order, std::nullopt});
      return;
    }
    const Mortar& mortar = face.mortars[index];
    Mesh<3> volume_mesh_for_neighbor = mesh_;
    Mesh<2> mortar_mesh_for_neighbor = mortar.mortar_mesh;
    DataVector data{};
    std::optional<InterpolatedBoundaryData<3>> interpolated_boundary_data{};
    // The packaged data on the mortar, as `internal_mortar_data`
    std::optional<PackagedData> projected{};
    if (mortar.needs_projection) {
      projected = ::dg::project_to_mortar(packaged_data[f], face.face_mesh,
                                          mortar.mortar_mesh,
                                          mortar.info.mortar_size());
    }
    const PackagedData& mortar_data =
        projected.has_value() ? *projected : packaged_data[f];
    switch (mortar.info.interface_data_policy()) {
      case InterfaceDataPolicy::CopyProject:
        data = HostFaces_detail::to_data_vector(mortar_data);
        break;
      case InterfaceDataPolicy::OrientCopyProject:
        volume_mesh_for_neighbor = mortar.orientation(mesh_);
        mortar_mesh_for_neighbor = orient_mesh_on_slice(
            mortar.mortar_mesh, direction.dimension(), mortar.orientation);
        // Oriented into the message's data without another copy
        data = DataVector{mortar_data.size()};
        orient_variables_on_slice(
            make_not_null(&data),
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
            DataVector{const_cast<double*>(mortar_data.data()),
                       mortar_data.size()},
            mortar.mortar_mesh.extents(), direction.dimension(),
            mortar.orientation);
        break;
      case InterfaceDataPolicy::NonconformingSelfInterpolates: {
        data = HostFaces_detail::to_data_vector(packaged_data[f]);
        const auto& interpolator = mortar.info.interpolator().value();
        interpolated_boundary_data = InterpolatedBoundaryData<3>{
            {.data = interpolator.interpolate_to_neighbor(data),
             .target_mesh = interpolator.neighbor_mortar_mesh(),
             .offsets = interpolator.interpolated_neighbor_data_offsets()}};
        break;
      }
      default:
        ERROR("Unexpected InterfaceDataPolicy "
              << mortar.info.interface_data_policy() << " of the mortar "
              << mortar.id);
    }
    // FD neighbors get the ghost variables of the element on its DG grid
    // and its RDMP data, as `prepare_neighbor_data` sends them
    std::optional<DataVector> ghost_cell_data{};
    if (mortar.neighbor_is_fd) {
      if (face.slot >= ghost_data.size() or ghost_data[face.slot].empty()) {
        ERROR("No ghost data for the FD neighbor "
              << mortar.neighbor << " of the element " << face.element_id);
      }
      const auto& element_ghost_data = ghost_data[face.slot];
      ghost_cell_data = DataVector(element_ghost_data.size());
      std::copy(element_ghost_data.begin(), element_ghost_data.end(),
                ghost_cell_data->begin());
    }
    result[m] =
        message(mortar.neighbor, mortar.neighbor_is_dg, mortar.orientation,
                evolution::dg::BoundaryData<3>{
                    volume_mesh_for_neighbor, mesh_, mortar_mesh_for_neighbor,
                    std::move(ghost_cell_data), std::move(data),
                    next_time_step_id, tci_status, integration_order,
                    std::move(interpolated_boundary_data)});
  });
  return result;
}

template <typename BoundaryCorrection, typename EvolvedTags>
void HostFaces<BoundaryCorrection, EvolvedTags>::receive(Messages messages) {
  const Kokkos::Profiling::ScopedRegion loop_region{
      "dg_patch::HostFaces::receive"};
  constexpr size_t number_of_components =
      PackagedData::number_of_independent_components;
  if (messages.size() != number_of_messages_) {
    ERROR("Got " << messages.size() << " messages instead of one from each of "
                 << number_of_messages_ << " neighbors of the faces");
  }
  // How many neighbors contribute to each point of the faces with multiple
  // non-conforming neighbors
  std::vector<std::vector<size_t>> contributors(faces_.size());
  for (size_t f = 0; f < faces_.size(); ++f) {
    Face& face = faces_[f];
    if (face.exchanged_on_device) {
      continue;
    }
    if (face.multiple_nonconforming) {
      const size_t number_of_points = face.face_mesh.number_of_grid_points();
      face.mortars.front().neighbor_data =
          DataVector{number_of_points * number_of_components, 0.0};
      contributors[f].assign(number_of_points, 0);
      face.neighbors_received.assign(face.neighbors.size(), false);
    } else {
      for (Mortar& mortar : face.mortars) {
        mortar.received = false;
      }
    }
  }
  // The messages for mortars of their own (by face and mortar), which are
  // stored after all messages are checked
  std::vector<std::tuple<size_t, size_t, size_t>> to_store{};
  for (size_t k = 0; k < messages.size(); ++k) {
    auto& [receiver, sender, data] = messages[k];
    const auto face_index =
        face_indices_.find(DirectionalId<3>{sender.direction(), receiver});
    if (face_index == face_indices_.end()) {
      ERROR("Got boundary data from " << sender << " for " << receiver
                                      << ", which has no such face");
    }
    const size_t f = face_index->second;
    Face& face = faces_[f];
    if (face.exchanged_on_device) {
      ERROR("Got boundary data from "
            << sender << " for " << receiver
            << ", which exchange it in device memory");
    }
    // As `receive_boundary_data`
    if (face.multiple_nonconforming) {
      // Summed in the order of the messages, as an element sums them
      const auto neighbor_it = alg::find(face.neighbors, sender.id());
      if (neighbor_it == face.neighbors.end()) {
        ERROR("Got boundary data from " << sender << " for " << receiver
                                        << ", which has no such neighbor");
      }
      const auto n = static_cast<size_t>(
          std::distance(face.neighbors.begin(), neighbor_it));
      if (face.neighbors_received[n]) {
        ERROR("Got boundary data from " << sender << " for " << receiver
                                        << " twice");
      }
      face.neighbors_received[n] = true;
      const size_t number_of_points = face.face_mesh.number_of_grid_points();
      const auto& interpolated = data.interpolated_boundary_data.value();
      const DataVector& interpolated_data = interpolated.boundary_data();
      const auto& offsets = interpolated.offsets();
      DataVector& target = face.mortars.front().neighbor_data;
      for (size_t i = 0; i < offsets.size(); ++i) {
        ++contributors[f][offsets[i]];
        for (size_t c = 0; c < number_of_components; ++c) {
          target[offsets[i] + c * number_of_points] +=
              interpolated_data[i + c * offsets.size()];
        }
      }
      continue;
    }
    const auto mortar_it = std::find_if(
        face.mortars.begin(), face.mortars.end(),
        [&](const Mortar& mortar) { return mortar.neighbor == sender.id(); });
    if (mortar_it == face.mortars.end()) {
      ERROR("Got boundary data from " << sender << " for " << receiver
                                      << ", which has no such mortar");
    }
    Mortar& mortar = *mortar_it;
    if (mortar.received) {
      ERROR("Got boundary data from " << sender << " for " << receiver
                                      << " twice");
    }
    mortar.received = true;
    if (mortar.neighbor_is_fd) {
      // The neighbor's ghost cells and RDMP data, as they arrived
      if (not data.ghost_cell_data.has_value()) {
        ERROR("Got no ghost data from the FD neighbor " << sender << " of "
                                                        << receiver);
      }
      mortar.neighbor_data = std::move(*data.ghost_cell_data);
      continue;
    }
    if (not data.boundary_correction_data.has_value()) {
      ERROR("Got no boundary correction data from " << sender << " for "
                                                    << receiver);
    }
    to_store.emplace_back(
        f, static_cast<size_t>(std::distance(face.mortars.begin(), mortar_it)),
        k);
  }
  // Each mortar's data is stored independently, on the PEs of the node that
  // are idle
  Parallel::parallel_for_on_node(to_store.size(), [&](const size_t s) {
    const auto [f, mortar_index, k] = to_store[s];
    const Face& face = faces_[f];
    Mortar& mortar = faces_[f].mortars[mortar_index];
    auto& data = std::get<2>(messages[k]);
    switch (mortar.info.interface_data_policy()) {
      case InterfaceDataPolicy::CopyProject:
        [[fallthrough]];
      case InterfaceDataPolicy::OrientCopyProject: {
        ASSERT(::dg::mortar_mesh(
                   face.face_mesh,
                   data.volume_mesh.on_interface(face.direction.dimension())) ==
                   mortar.mortar_mesh,
               "The mortar mesh of " << mortar.id << " changed");
        // Moved, so the data is used as it arrived unless it's projected
        MortarData<3> neighbor_mortar_data{};
        neighbor_mortar_data.face_mesh =
            data.volume_mesh.on_interface(face.direction.dimension());
        neighbor_mortar_data.mortar_mesh = data.boundary_correction_mesh;
        neighbor_mortar_data.mortar_data =
            std::move(data.boundary_correction_data);
        p_project_mortar_data(make_not_null(&neighbor_mortar_data),
                              mortar.mortar_mesh);
        mortar.neighbor_data = std::move(*neighbor_mortar_data.mortar_data);
        break;
      }
      case InterfaceDataPolicy::NonconformingSelfInterpolates:
        if (mortar.interpolated_on_device) {
          // As it arrived, for the caller to interpolate
          mortar.neighbor_data = std::move(*data.boundary_correction_data);
          ASSERT(mortar.neighbor_data.size() % mortar.info.interpolator()
                                                   ->neighbor_to_host_matrix()
                                                   .columns() ==
                     0,
                 "The data from the neighbor of " << mortar.id
                                                  << " has the wrong size");
        } else {
          mortar.neighbor_data =
              mortar.info.interpolator()->interpolate_to_host(
                  data.boundary_correction_data.value());
        }
        break;
      default:
        ERROR("Unexpected InterfaceDataPolicy "
              << mortar.info.interface_data_policy() << " of the mortar "
              << mortar.id);
    }
  });
  for (size_t f = 0; f < faces_.size(); ++f) {
    Face& face = faces_[f];
    if (face.exchanged_on_device) {
      continue;
    }
    if (face.multiple_nonconforming) {
      DataVector& target = face.mortars.front().neighbor_data;
      const size_t number_of_points = contributors[f].size();
      for (size_t i = 0; i < number_of_points; ++i) {
        ASSERT(contributors[f][i] > 0,
               "Not all points of the face of "
                   << face.element_id << " in the direction " << face.direction
                   << " were interpolated");
        for (size_t c = 0; c < number_of_components; ++c) {
          target[i + c * number_of_points] /=
              static_cast<double>(contributors[f][i]);
        }
      }
    }
    // The data as `Variables`, without copying it (the data that the caller
    // interpolates isn't at the face's points)
    for (Mortar& mortar : face.mortars) {
      if (not(mortar.interpolated_on_device or mortar.neighbor_is_fd)) {
        mortar.neighbor_variables.set_data_ref(mortar.neighbor_data.data(),
                                               mortar.neighbor_data.size());
      }
    }
  }
}

template <typename BoundaryCorrection, typename EvolvedTags>
void HostFaces<BoundaryCorrection, EvolvedTags>::exterior_data(
    const gsl::not_null<std::vector<PackagedData>*> exterior) const {
  exterior->resize(faces_.size());
  for (size_t f = 0; f < faces_.size(); ++f) {
    if (not(corrections_from_exterior(f) or corrections_on_mortar(f)) or
        interpolated_on_device(f) or neighbor_is_fd(f) or
        exchanged_on_device(f)) {
      continue;
    }
    PackagedData& face_exterior = (*exterior)[f];
    const PackagedData& neighbor_data =
        faces_[f].mortars.front().neighbor_variables;
    // Keeps the memory that the data refers to if it has the face's size
    face_exterior.initialize(neighbor_data.number_of_grid_points());
    std::copy(neighbor_data.data(), neighbor_data.data() + neighbor_data.size(),
              face_exterior.data());
  }
}

template <typename BoundaryCorrection, typename EvolvedTags>
void HostFaces<BoundaryCorrection, EvolvedTags>::boundary_corrections(
    const gsl::not_null<std::vector<Corrections>*> corrections,
    const std::vector<PackagedData>& packaged_data,
    const BoundaryCorrection& boundary_correction, const bool all_faces) const {
  corrections->resize(faces_.size());
  const auto boundary_terms = [&boundary_correction](
                                  const gsl::not_null<Corrections*> result,
                                  const PackagedData& local_data,
                                  const PackagedData& neighbor_data) {
    const Kokkos::Profiling::ScopedRegion region{
        "dg_patch::HostFaces::dg_boundary_terms"};
    [&]<typename... CorrectionTags, typename... PackagedTags>(
        tmpl::list<CorrectionTags...> /*meta*/,
        tmpl::list<PackagedTags...> /*meta*/) {
      boundary_correction.dg_boundary_terms(
          make_not_null(&get<CorrectionTags>(*result))...,
          get<PackagedTags>(local_data)..., get<PackagedTags>(neighbor_data)...,
          ::dg::Formulation::StrongInertial);
    }(EvolvedTags{}, packaged_tags{});
  };
  for (size_t f = 0; f < faces_.size(); ++f) {
    if (not all_faces and
        (corrections_from_exterior(f) or corrections_on_mortar(f))) {
      continue;
    }
    if (interpolated_on_device(f) or neighbor_is_fd(f) or
        exchanged_on_device(f)) {
      ERROR("The neighbor's data of face "
            << f << " is interpolated or reconstructed by the caller, so its "
            << "corrections aren't computed here");
    }
    const Face& face = faces_[f];
    Corrections& face_corrections = (*corrections)[f];
    const size_t number_of_points = face.face_mesh.number_of_grid_points();
    // Keeps the memory that the corrections refer to if it has their size
    face_corrections.initialize(number_of_points);
    // One mortar at the face's points: the corrections are computed in place
    if (face.mortars.size() == 1 and
        not face.mortars.front().needs_projection) {
      boundary_terms(make_not_null(&face_corrections), packaged_data[f],
                     face.mortars.front().neighbor_variables);
      continue;
    }
    face_corrections.initialize(number_of_points, 0.0);
    for (const Mortar& mortar : face.mortars) {
      // As `ApplyBoundaryCorrections::apply_impl` before lifting
      std::optional<PackagedData> projected{};
      if (mortar.needs_projection) {
        projected = ::dg::project_to_mortar(packaged_data[f], face.face_mesh,
                                            mortar.mortar_mesh,
                                            mortar.info.mortar_size());
      }
      Corrections mortar_corrections{
          mortar.mortar_mesh.number_of_grid_points()};
      boundary_terms(make_not_null(&mortar_corrections),
                     projected.has_value() ? *projected : packaged_data[f],
                     mortar.neighbor_variables);
      if (mortar.needs_projection) {
        face_corrections += ::dg::project_from_mortar(
            mortar_corrections, face.face_mesh, mortar.mortar_mesh,
            mortar.info.mortar_size());
      } else {
        face_corrections += mortar_corrections;
      }
    }
  }
}
}  // namespace evolution::dg::dg_patch
