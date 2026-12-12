// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
/*!
 * \brief Data that a patch writes into device memory for other patches to
 * read, e.g. the data of its faces with their elements.
 *
 * \details The patch writes one of the two `buffers` in each substep,
 * alternating between them, and notifies the reading patches of its process
 * with the index of the buffer (see `Tags::DeviceDataInbox`). The data of each
 * face of the writing patch, keyed by its direction and element, is at an
 * offset in the buffers and has a size (see `DeviceBlockCopies` to read it).
 * Patches in other processes read a copy of the data that they get in a
 * message (see `RemoteOutboxes` and `device_outbox()`).
 *
 * Alternating the buffers lets the readers read the data of a substep while
 * the patch writes that of the next one. The patch must wait for the device
 * after writing a buffer and before notifying the readers, and the readers
 * must read a buffer before they wait for the device in their next substep,
 * after which they notify the writing patch, which can only then write the
 * buffer again (two substeps later). So the patches must exchange data in
 * both directions every substep.
 */
struct DeviceOutbox {
  std::array<Kokkos::View<double*>, 2> buffers{};
  /// The offset and size of the data of each face in the buffers
  std::unordered_map<DirectionalId<3>, std::pair<size_t, size_t>> faces{};
  /// For faces whose data is at some of the points of the reader's face (e.g.
  /// interpolated to them across a non-conforming interface), those points,
  /// in the order of the data
  std::unordered_map<DirectionalId<3>, std::vector<size_t>> points{};
  /// Whether the `faces` are keyed by the direction and element of the
  /// reading face instead of the writing face, e.g. for faces of the writer
  /// with several neighbors (h refinement) whose data on each mortar is for
  /// one neighbor
  bool keyed_by_reader = false;
};

/// Publish the `outbox` of the `patch` with the `name` in the process, for
/// other patches to read (see `published_device_outbox()`). The device memory
/// is freed when Kokkos is finalized.
void publish_device_outbox(size_t patch, const std::string& name,
                           DeviceOutbox outbox);

/// The outbox with the `name` that the `patch` published in this process. An
/// error if it hasn't published one, e.g. because it isn't constructed yet.
DeviceOutbox published_device_outbox(size_t patch, const std::string& name);

/// The outboxes that the `patch` published in this process, with their names
std::vector<std::pair<std::string, DeviceOutbox>> published_device_outboxes(
    size_t patch);

/// Remove the outboxes that the `patch` published in this process and its
/// copies of the outboxes of patches in other processes (see
/// `receive_remote_data()`), e.g. before it is built again with other elements
/// (which publishes the outboxes it has then), so that no patch reads an
/// outbox it no longer writes
void withdraw_device_outboxes(size_t patch);

/// Set which patches (indexed by patch) are remote for the patches of this
/// process: the patches exchange data with them in messages (see
/// `RemoteOutboxes`) instead of reading their outboxes in device memory. These
/// are the patches in other processes, or for tests all patches. A patch is
/// never remote for itself.
void set_remote_patches(std::vector<bool> remote_patches);

/// Whether the patches exchange data in messages: whether one of them is
/// remote for the patches of this process (the other one is in this process,
/// see `set_remote_patches()`)
bool is_remote(size_t patch, size_t other_patch);

/// Whether any patch is remote for the patches of this process (see
/// `set_remote_patches()`)
bool has_remote_patches();

/// The outbox with the `name` of the `writer` patch as the `reader` patch
/// reads it: the outbox that the writer published, or the reader's copy of it
/// if the writer is remote (see `receive_remote_data()`). An error if there is
/// none, e.g. because the writer isn't constructed yet or no data of a remote
/// writer arrived yet.
DeviceOutbox device_outbox(size_t reader, size_t writer,
                           const std::string& name);

/// Set the `reader`'s copy of the outbox with the `name` of the remote
/// `writer` (see `receive_remote_data()`)
void set_remote_device_outbox(size_t reader, size_t writer,
                              const std::string& name, DeviceOutbox outbox);

/*!
 * \brief Copies of blocks of contiguous values from one array in device memory
 * into another, in one kernel.
 */
class DeviceBlockCopies {
 public:
  /// A block of `size` values from `source` in the source to `destination`
  /// in the destination
  struct Block {
    size_t source = 0;
    size_t destination = 0;
    size_t size = 0;
  };

  DeviceBlockCopies() = default;
  /// The copies of the `blocks`, whose offsets are copied to the device on
  /// `exec`, which is fenced
  DeviceBlockCopies(const Kokkos::DefaultExecutionSpace& exec,
                    const std::vector<Block>& blocks);

  /// Whether there are no blocks
  bool empty() const { return sources_.extent(0) == 0; }

  /// Enqueue copying the blocks from `source` to `destination` on `exec`
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             const Kokkos::View<double*>& destination,
             const Kokkos::View<const double*>& source) const;

 private:
  Kokkos::View<size_t*> sources_{};
  Kokkos::View<size_t*> destinations_{};
  Kokkos::View<size_t*> sizes_{};
};
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
