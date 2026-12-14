// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "NumericalAlgorithms/FiniteDifference/TransfersKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
template <size_t VolumeDim>
class Element;
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
/// \endcond

namespace evolution::dg::subcell::fd_patch {
/*!
 * \brief Replaces the packaged data on the faces of a patch that border DG
 * elements (of DG patches) with the data the DG elements send, as
 * `evolution::dg::subcell::correct_package_data` does on the host.
 *
 * \details A DG neighbor sends its packaged data on the shared face (its
 * mortar data, already oriented for the receiver). `apply()` projects it onto
 * the subcell faces with `evolution::dg::subcell::fd::project` and overwrites
 * the packaged data of the side of the face that belongs to the neighbor: the
 * upper side on the last face of an element in an upper direction, and the
 * lower side on the first face in a lower direction.
 *
 * The packaged data of each side is a batch of `3 * number_of_elements` (in
 * 3d) face sets, ordered by direction and then element, as computed by
 * `grmhd::ValenciaDivClean::BoundaryCorrections::package_data_on_device`, in
 * the `PatchLayout` given to the constructor.
 *
 * The received data of all faces is in one buffer, laid out as described by
 * `Face`. The DG neighbor may send more components than the subcells use (e.g.
 * the GH and GRMHD corrections of a combined system, see
 * `correct_package_data`): `variables_to_offset_in_dg_grid` components are
 * skipped and the next `number_of_packaged_components` are used.
 *
 * \note The skipped components are still sent and copied to the device. For
 * GhValenciaDivClean, the FD elements only use the GRMHD part of the packaged
 * data because GH on FD uses FD derivatives without boundary corrections (a
 * subcell choice, not a patch one). Not sending the GH part would change the
 * generic DG to FD send path on the host as well. A clean next step is to send
 * only the components the receiver uses when it is a patch element, so the
 * offset would become zero.
 *
 * Patch elements always use the subcells, so the internal mortar data that
 * `correct_package_data` also handles (after a rollback from DG) never exists.
 * Only DG neighbors in the same block, with the same extents, are supported.
 */
template <size_t Dim>
class PackagedDataFromDg {
 public:
  /// A face whose packaged data comes from a DG neighbor
  struct Face {
    size_t slot;
    Direction<Dim> direction;
    ElementId<Dim> neighbor;
    /// Where the mortar data received from the neighbor starts in the buffer
    /// passed to `apply()`. It takes `data_size` values, component by
    /// component.
    size_t data_offset;
    size_t data_size;
  };

  PackagedDataFromDg() = default;

  /// `elements` are the elements of the `patch` in slot order. The DG
  /// neighbors send `number_of_dg_components` components. The packaged data
  /// batches have the `packaged_data_layout`. The transfers are copied to the
  /// device on `exec`.
  PackagedDataFromDg(const Kokkos::DefaultExecutionSpace& exec,
                     const std::vector<Element<Dim>>& elements,
                     const evolution::patches::PatchTable<Dim>& patch_table,
                     size_t patch, size_t number_of_packaged_components,
                     size_t number_of_dg_components,
                     size_t variables_to_offset_in_dg_grid,
                     PatchLayout packaged_data_layout = default_patch_layout());

  /// The faces that border DG elements, ordered by slot and then direction
  const std::vector<Face>& faces() const { return faces_; }

  /// The size of the buffer that holds the mortar data of all `faces()`
  size_t received_data_size() const { return received_data_size_; }

  /// Overwrite the packaged data of the `faces()` in the storage of the
  /// `lower_packaged_data` and `upper_packaged_data` batches (all their data,
  /// see `PatchVariables::span_view()`) with the projected `received_data`.
  /// Enqueued on `exec`. Does nothing if there are no `faces()`, also for a
  /// default-constructed object.
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             const Kokkos::View<double*>& lower_packaged_data,
             const Kokkos::View<double*>& upper_packaged_data,
             const Kokkos::View<const double*>& received_data) const;

 private:
  size_t number_of_packaged_components_ = 0;
  size_t packaged_data_size_ = 0;
  std::vector<Face> faces_{};
  size_t received_data_size_ = 0;
  ::fd::device::Transfers to_lower_{};
  ::fd::device::Transfers to_upper_{};
};
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
