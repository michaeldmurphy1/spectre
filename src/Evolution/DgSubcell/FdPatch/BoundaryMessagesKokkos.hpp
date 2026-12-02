// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/ElementId.hpp"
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
 * \details DG neighbors also send their packaged data on the mortar. Errors if
 * data is missing, has an unexpected size or isn't on the mesh that it is
 * projected or copied from: the `dg_mesh` for the volume data of DG neighbors,
 * its subcell mesh for the ghost data of the FD elements of other patches, and
 * its faces for the mortar data. The data of the `device_faces` (see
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
    const std::vector<bool>& device_faces = {});

/*!
 * \brief The boundary data that the elements of a patch send to their
 * neighbors outside the patch, from the `send_data` computed by
 * `GhostZones::slice_for_external()`.
 *
 * \details The data has the layout that an FD element sends on the host (see
 * `evolution::dg::subcell::Actions::SendDataForReconstruction`) but without
 * the RDMP values, which no element of a patch uses: the sliced ghost data,
 * with the DG mesh `dg_mesh` and the subcell mesh of the sender. No messages
 * are sent for the `device_faces` (see `received_all_boundary_data`).
 */
template <size_t Dim>
std::vector<OutgoingBoundaryData<Dim>> pack_boundary_data(
    const GhostZones<Dim>& ghost_zones, gsl::span<const double> send_data,
    const std::vector<ElementId<Dim>>& element_ids, const Mesh<Dim>& dg_mesh,
    const TimeStepId& next_time_step_id, int tci_status,
    size_t integration_order, const std::vector<bool>& device_faces = {});
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
