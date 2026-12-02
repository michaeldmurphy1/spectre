// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DgSubcell/RdmpTciData.hpp"
#include "Evolution/DiscontinuousGalerkin/BoundaryData.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/OutgoingBoundaryData.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
template <size_t Dim>
class Mesh;
class TimeStepId;
namespace evolution::dg::subcell::fd_patch {
template <size_t Dim>
class GhostZones;
template <size_t Dim>
class PackagedDataFromDg;
}  // namespace evolution::dg::subcell::fd_patch
/// \endcond

namespace evolution::dg::subcell::fd_patch {
/// Boundary data that an element of a patch sends to a neighbor outside the
/// patch
template <size_t Dim>
using OutgoingBoundaryData = evolution::patches::OutgoingBoundaryData<Dim>;

/*!
 * \brief Whether the `messages` for a time step hold the boundary data of all
 * faces of the patch whose neighbor is outside the patch (see
 * `GhostZones::external_faces()`).
 *
 * `element_ids` are the elements of the patch in slot order. The external
 * faces for which `device_faces` (indexed like
 * `GhostZones::external_faces()`, or empty for none) is true exchange their
 * data in device memory, so they get no messages.
 */
template <size_t Dim>
bool received_all_boundary_data(
    const GhostZones<Dim>& ghost_zones,
    const std::vector<ElementId<Dim>>& element_ids,
    const typename evolution::patches::Tags::BoundaryDataInbox<
        Dim>::messages_type& messages,
    const std::vector<bool>& device_faces = {});

/*!
 * \brief Copy the received `messages` of a time step into the buffers of
 * `GhostZones::fill_from_external()` and `PackagedDataFromDg::apply()`.
 *
 * \details The ghost data sent by each neighbor ends with
 * `number_of_rdmp_values` values for the RDMP TCI, which FD patches don't use
 * since their elements never switch to DG. DG neighbors also send their
 * packaged data on the mortar. Errors if data is missing, has an unexpected
 * size or isn't on the mesh that it is projected or copied from: the
 * `dg_mesh` for the volume data of DG neighbors, its subcell mesh for the
 * ghost data of the FD elements of other patches, and its faces for the
 * mortar data. The data of the `device_faces` (see
 * `received_all_boundary_data`) and of the faces of `packaged_data_from_dg`
 * with the same element and direction is left alone.
 */
template <size_t Dim>
void unpack_boundary_data(
    gsl::span<double> ghost_data, gsl::span<double> mortar_data,
    const GhostZones<Dim>& ghost_zones,
    const PackagedDataFromDg<Dim>& packaged_data_from_dg,
    const Mesh<Dim>& dg_mesh, const std::vector<ElementId<Dim>>& element_ids,
    const typename evolution::patches::Tags::BoundaryDataInbox<
        Dim>::messages_type& messages,
    size_t number_of_rdmp_values, const std::vector<bool>& device_faces = {});

/*!
 * \brief The boundary data that the elements of a patch send to their
 * neighbors outside the patch, from the `send_data` computed by
 * `GhostZones::slice_for_external()`.
 *
 * \details The data has the layout that an FD element sends on the host (see
 * `evolution::dg::subcell::Actions::SendDataForReconstruction`): the sliced
 * ghost data followed by the maximum and then the minimum RDMP values of the
 * sending element, with the DG mesh `dg_mesh` and the subcell mesh of the
 * sender. No messages are sent for the `device_faces` (see
 * `received_all_boundary_data`).
 */
template <size_t Dim>
std::vector<OutgoingBoundaryData<Dim>> pack_boundary_data(
    const GhostZones<Dim>& ghost_zones, gsl::span<const double> send_data,
    const std::vector<ElementId<Dim>>& element_ids, const Mesh<Dim>& dg_mesh,
    const std::vector<RdmpTciData>& rdmp_tci_data,
    const TimeStepId& next_time_step_id, int tci_status,
    size_t integration_order, const std::vector<bool>& device_faces = {});

/// The initial RDMP data that an element of a patch sends to a DG neighbor
template <size_t Dim>
struct OutgoingInitialRdmpData {
  ElementId<Dim> receiver;
  /// The key of the data in the receiver's inbox (see `OutgoingBoundaryData`)
  DirectionalId<Dim> sender;
  RdmpTciData rdmp_tci_data;
};

/*!
 * \brief The RDMP data that the elements of a patch send to their DG neighbors
 * during initialization, as `SetAndCommunicateInitialRdmpData` does on the
 * host. Elements of other patches don't take part in the initial TCI.
 */
template <size_t Dim>
std::vector<OutgoingInitialRdmpData<Dim>> initial_rdmp_data_for_dg_neighbors(
    const GhostZones<Dim>& ghost_zones,
    const std::vector<ElementId<Dim>>& element_ids,
    const std::vector<RdmpTciData>& rdmp_tci_data);

/// The number of faces of a patch with a DG neighbor of the `DgElementArray`,
/// i.e. the number of messages that the patch receives for each temporal id of
/// the initial TCI (the elements of DG patches don't take part in it)
template <size_t Dim>
size_t number_of_dg_faces(const GhostZones<Dim>& ghost_zones);
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
