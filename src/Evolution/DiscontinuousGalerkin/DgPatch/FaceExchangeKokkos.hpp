// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/*!
 * \brief The exchange of the packaged data on the
 * `DgPatchElements::exchanged_faces()` between DG patches of the same process
 * in device memory.
 *
 * \details Each patch writes the packaged data of its exchanged faces into one
 * of two outboxes in device memory (`write()`), alternating between them, and
 * publishes the outboxes in its process on construction. Its neighbor patches
 * (`neighbor_patches()`) are notified with the index of the outbox (the
 * `evolution::patches::Tags::DeviceDataInbox`), and gather the exterior data
 * of their faces from it (`gather()`).
 *
 * The patches synchronize through the device waits of their substeps: a patch
 * waits for the device after writing an outbox and before notifying its
 * neighbors, so the outbox is complete when they read it. A neighbor reads
 * the outbox of a substep before its next substep's wait, and so before it
 * notifies the patch of that substep, and only then the patch can write the
 * same outbox again (two substeps later). This needs the exchange to be
 * symmetric (the neighbors' exchanged faces are the patch's) and each patch
 * to wait for the device between reading the neighbors' outboxes and writing
 * its next outbox, as DG patches do in `prepare_send()`.
 */
class DeviceFaceExchange {
 public:
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;

  DeviceFaceExchange() = default;
  /// The exchange of the faces of the `patch` with the `elements`, whose
  /// packaged data has `number_of_components` components. Publishes the
  /// patch's outboxes in the process.
  DeviceFaceExchange(const Kokkos::DefaultExecutionSpace& exec, size_t patch,
                     const DgPatchElements& elements,
                     size_t number_of_components);

  /// The patches that read the faces of this patch, in increasing order
  const std::vector<size_t>& neighbor_patches() const {
    return neighbor_patches_;
  }

  /// Write the packaged data of the exchanged faces from the `packaged_data`
  /// of the faces in all directions (indexed by face point, component and
  /// element) into the next outbox, enqueued on `exec`. Returns the index of
  /// the outbox, for the notices to the neighbors. The patch must wait for
  /// the device before notifying them.
  size_t write(const Kokkos::DefaultExecutionSpace& exec,
               const std::vector<ConstView>& packaged_data);

  /// Gather the exterior data of the exchanged faces in the direction
  /// `face_directions()[face]` into the `exterior` (indexed by face point,
  /// component and element) from the outboxes of the neighbor patches that the
  /// `notices` (neighbor patch and outbox) name, enqueued on `exec`. Entries
  /// of other faces are left unchanged.
  void gather(const Kokkos::DefaultExecutionSpace& exec, const View& exterior,
              size_t face,
              const std::vector<std::pair<size_t, size_t>>& notices);

 private:
  // The faces of one direction whose exterior data is in one neighbor patch:
  // the neighbor's outboxes, the slots, the index of the neighbor's face in
  // its outboxes, and for each point of the faces the point of the neighbor's
  // face
  struct Gather {
    size_t neighbor_patch = 0;
    size_t face = 0;
    std::array<Kokkos::View<double***, Kokkos::LayoutLeft>, 2> outboxes{};
    Kokkos::View<size_t*> slots{};
    Kokkos::View<size_t*> sources{};
    Kokkos::View<size_t**> points{};
  };
  void build_gathers(const Kokkos::DefaultExecutionSpace& exec);

  size_t patch_ = 0;
  size_t next_buffer_ = 0;
  size_t number_of_faces_ = 0;
  std::vector<size_t> neighbor_patches_{};
  std::vector<DgPatchElements::ExchangedFace> exchanged_faces_{};
  // The slot and direction index of each face in the outboxes
  Kokkos::View<size_t*> slots_{};
  Kokkos::View<size_t*> faces_{};
  std::array<Kokkos::View<double***, Kokkos::LayoutLeft>, 2> outboxes_{};
  // Built at the first `gather()`, when the neighbors have published their
  // outboxes
  std::vector<Gather> gathers_{};
  bool gathers_built_ = false;
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
