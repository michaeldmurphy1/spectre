// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/*!
 * \brief The exchange of the packaged data on the
 * `DgPatchElements::exchanged_faces()` between DG patches in device memory.
 *
 * \details Each patch writes the packaged data of its exchanged faces on their
 * mortars (projected where `DgPatchElements::ExchangedFace::projected`) into
 * one of the two buffers of its outboxes in device memory (`write()`, see
 * `evolution::patches::DeviceOutbox`), alternating between them, and
 * publishes the outboxes in its process on construction: `"dg_faces"` with
 * the data of the faces with one mortar, keyed by the face, and `"dg_mortars"`
 * with the data of the faces with several mortars (h refinement) on each
 * mortar, keyed by the neighbor's face. Its neighbor patches
 * (`neighbor_patches()`) are notified with the index of the buffer (the
 * `evolution::patches::Tags::DeviceDataInbox`), or get the data if they are
 * remote (see `evolution::patches::RemoteOutboxes`), and gather the exterior
 * data on the mortars from it, oriented (`gather()`). The data of faces whose
 * neighbors are in the patch itself (mortars that need projections) isn't
 * written to the outbox: `gather()` reads it directly from the batch that the
 * neighbor's face would write it from. In the outboxes, the data of each
 * mortar is indexed by mortar point and component, with as many points for
 * each mortar as the largest mortar of the patch has.
 *
 * The patch keeps the batches of the data: each exchanged face `k` reads its
 * data from the element `sources[k].second` of the batch
 * `sources[k].first` in `write()`, and writes the neighbor's data into the
 * element `destinations[k].second` of the batch `destinations[k].first` in
 * `gather()`. The batches are indexed by point (of the face or mortar),
 * component and element.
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
 *
 * An exchange may hold only some of the exchanged faces (those of the
 * `included` faces), e.g. those with neighbors in patches with other step
 * sizes (local time stepping), in outboxes with another `outbox_prefix`. Such
 * neighbors read a substep's data only when they need it, after the patch
 * may have written several more substeps, so its outboxes hold the data of
 * `number_of_buffers` substeps (a ring, alternating between the two buffers
 * of the outboxes, each holding half of the ring) instead of two, and
 * `write()` returns the index in the ring. Both sides must use the same
 * number of buffers.
 */
class DeviceFaceExchange {
 public:
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;

  DeviceFaceExchange() = default;
  /// The exchange of the faces of the `patch` with the `elements`, whose
  /// packaged data has `number_of_components` components, with the `sources`
  /// and `destinations` of the data of each of the
  /// `elements.exchanged_faces()` (batch, element). Only the exchanged faces
  /// with `included` true are exchanged (all if `included` is empty), through
  /// outboxes named with the `outbox_prefix` that hold the data of
  /// `number_of_buffers` substeps (an even number, see the class description).
  /// Publishes the patch's outbox in the process.
  DeviceFaceExchange(const Kokkos::DefaultExecutionSpace& exec, size_t patch,
                     const DgPatchElements& elements,
                     size_t number_of_components,
                     const std::vector<std::pair<size_t, size_t>>& sources,
                     const std::vector<std::pair<size_t, size_t>>& destinations,
                     const std::vector<bool>& included = {},
                     std::string outbox_prefix = "dg",
                     size_t number_of_buffers = 2);

  /// The other patches that read the faces of this patch, in increasing order
  const std::vector<size_t>& neighbor_patches() const {
    return neighbor_patches_;
  }

  /// Write the packaged data of the exchanged faces on their mortars from the
  /// source `batches` into the next buffer of the outbox, enqueued on `exec`.
  /// Returns the index of the buffer, for the notices to the neighbors. The
  /// patch must wait for the device before notifying them.
  size_t write(const Kokkos::DefaultExecutionSpace& exec,
               const std::vector<ConstView>& batches);

  /// Gather the neighbors' data on the mortars of the exchanged faces whose
  /// destination is the batch `destination` into the `exterior` (that batch)
  /// from the buffers of the outboxes of the neighbor patches that the
  /// `notices` (neighbor patch and buffer) name, and for neighbors in the
  /// patch from the source `batches` (as in `write()`), enqueued on `exec`.
  /// Entries of other faces are left unchanged. With `only_noticed`, only the
  /// faces of the neighbor patches in the `notices` are gathered (and none
  /// in the patch); otherwise a missing notice is an error.
  void gather(const Kokkos::DefaultExecutionSpace& exec, const View& exterior,
              size_t destination, const std::vector<ConstView>& batches,
              const std::vector<std::pair<size_t, size_t>>& notices,
              bool only_noticed = false);

 private:
  // The faces of one destination batch whose exterior data is in one
  // neighbor patch: the buffers of the neighbor's outbox and the number of
  // points of each of its faces there, the elements in the destination, the
  // offset of the neighbor's face in its outbox, and for each point of the
  // mortars the point of the neighbor's data
  struct Gather {
    size_t neighbor_patch = 0;
    size_t destination = 0;
    std::array<Kokkos::View<double*>, 2> buffers{};
    size_t points_per_face = 0;
    Kokkos::View<size_t*> elements{};
    Kokkos::View<size_t*> sources{};
    Kokkos::View<size_t**> points{};
    // The number of points of each face if they differ (faces of patches with
    // several meshes, padded to the most points), else empty
    Kokkos::View<size_t*> number_of_points{};
  };
  // The faces of one destination batch whose neighbors are in the patch, with
  // their data in one source batch: their elements in the destination and in
  // the source, and for each point of the mortars the point of the source
  struct LocalGather {
    size_t destination = 0;
    size_t source = 0;
    Kokkos::View<size_t*> elements{};
    Kokkos::View<size_t*> source_elements{};
    Kokkos::View<size_t**> points{};
    // The number of points of each face if they differ, else empty
    Kokkos::View<size_t*> number_of_points{};
  };
  // The faces whose data is in one source batch: their indices in the
  // outboxes and their elements in the batch
  struct Write {
    size_t source = 0;
    Kokkos::View<size_t*> faces{};
    Kokkos::View<size_t*> elements{};
  };
  // The gathers of the faces whose neighbors are in the `neighbor_patches`
  // (whose outboxes must be there, e.g. the copies of those of remote
  // patches once their first data arrived)
  void build_gathers(const Kokkos::DefaultExecutionSpace& exec,
                     const std::vector<size_t>& neighbor_patches);
  void build_local_gathers(
      const Kokkos::DefaultExecutionSpace& exec,
      const std::vector<std::pair<size_t, size_t>>& sources);

  // The outbox of the face with the neighbor's data and its key (see
  // `neighbor_block()` in the .cpp)
  std::pair<std::string, DirectionalId<3>> neighbor_block(size_t k) const;
  // The buffer and the offset in it of the substep `ring_index` in the ring
  // of outboxes whose two buffers are `buffers` (see the class description)
  std::pair<Kokkos::View<double*>, size_t> ring_slot(
      const std::array<Kokkos::View<double*>, 2>& buffers,
      size_t ring_index) const;

  size_t patch_ = 0;
  std::string outbox_prefix_ = "dg";
  size_t number_of_buffers_ = 2;
  size_t next_buffer_ = 0;
  size_t last_buffer_ = 0;
  size_t number_of_faces_ = 0;
  size_t number_of_components_ = 0;
  std::vector<size_t> neighbor_patches_{};
  std::vector<DgPatchElements::ExchangedFace> exchanged_faces_{};
  // The direction and element of each exchanged face
  std::vector<DirectionalId<3>> face_ids_{};
  std::vector<std::pair<size_t, size_t>> destinations_{};
  // Whether the neighbor of each exchanged face is in the patch
  std::vector<bool> local_{};
  std::vector<LocalGather> local_gathers_{};
  std::vector<Write> writes_{};
  std::array<Kokkos::View<double*>, 2> buffers_{};
  size_t points_per_face_ = 0;
  // Built at the first `gather()` from each neighbor patch, when the
  // neighbor has published its outboxes
  std::vector<Gather> gathers_{};
  std::vector<size_t> gathered_patches_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
