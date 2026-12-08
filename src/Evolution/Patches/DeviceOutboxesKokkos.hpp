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
 * \brief Data that a patch writes into device memory for other patches of
 * its process to read, e.g. the data of its faces with their elements.
 *
 * \details The patch writes one of the two `buffers` in each substep,
 * alternating between them, and notifies the reading patches with the index of
 * the buffer (see `Tags::DeviceDataInbox`). The data of each face of the
 * writing patch, keyed by its direction and element, is at an offset in the
 * buffers and has a size (see `DeviceBlockCopies` to read it).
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
};

/// Publish the `outbox` of the `patch` with the `name` in the process, for
/// other patches to read (see `published_device_outbox()`). The device memory
/// is freed when Kokkos is finalized.
void publish_device_outbox(size_t patch, const std::string& name,
                           DeviceOutbox outbox);

/// The outbox with the `name` that the `patch` published in this process. An
/// error if it hasn't published one, e.g. because it isn't constructed yet.
DeviceOutbox published_device_outbox(size_t patch, const std::string& name);

/// Remove the outboxes that the `patch` published in this process, e.g. before
/// it is built again with other elements (which publishes the outboxes it
/// has then), so that no patch reads an outbox it no longer writes
void withdraw_device_outboxes(size_t patch);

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
