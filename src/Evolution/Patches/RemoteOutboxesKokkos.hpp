// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

/// \cond
namespace PUP {
class er;
}  // namespace PUP
template <size_t Dim>
class Element;
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
/// \endcond

namespace evolution::patches {
/*!
 * \brief Where the faces of the outboxes of a patch are in the data that it
 * sends to a remote patch (see `RemoteOutboxes`).
 *
 * \details For each outbox (by name), the offset and size in the data of each
 * face (keyed as in the outbox, by direction and element) and the outbox's
 * `points` of the face, if it has them (which may be none, e.g. for a
 * non-conforming face that shares no points with its neighbor's face).
 */
struct RemoteLayout {
  struct Face {
    DirectionalId<3> key{};
    size_t offset = 0;
    size_t size = 0;
    std::optional<std::vector<size_t>> points{};
    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);
  };
  struct Outbox {
    std::string name{};
    std::vector<Face> faces{};
    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);
  };
  std::vector<Outbox> outboxes{};
  /// The size of the data
  size_t size = 0;
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);
};

/// The data of the outboxes of the `writer` patch that a remote patch reads in
/// a substep, with their `layout` in the first substep after the writer was
/// built (see `RemoteOutboxes`)
struct RemoteData {
  size_t writer = 0;
  std::optional<RemoteLayout> layout{};
  std::vector<double> data{};
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);
};

#ifdef SPECTRE_KOKKOS
/*!
 * \brief The data of the outboxes of a patch (see `DeviceOutbox`) that remote
 * patches read (see `set_remote_patches()`), e.g. those in other processes.
 *
 * \details The readers of a face of an outbox, keyed by its direction and
 * element, are the patches of the element's neighbors in that direction (or
 * the patch of the element if the outbox is keyed by the reading faces). For
 * each remote reader, `enqueue()` gathers the faces it reads (each block of
 * the outboxes once) into one contiguous buffer and copies it to the host,
 * and after the device finished, `data()` holds it, as one message for each
 * reader. The first message after the patch was built also has the layout of
 * the data, from which the reader makes its copy of the outboxes in device
 * memory (`receive_remote_data()`), which its device reads then read as they
 * read the outboxes of the patches of their process (`device_outbox()`).
 *
 * As the outboxes in device memory, this needs the patches to exchange data
 * in both directions every substep (see `DeviceOutbox`).
 */
class RemoteOutboxes {
 public:
  RemoteOutboxes() = default;
  /// The remote readers of the outboxes that the `patch` of the `patch_table`
  /// with the `elements` published in this process. All outboxes of the patch
  /// must be published. With `include_outbox`, only the outboxes whose names
  /// it accepts, and with `number_of_buffers` other than 2, outboxes that
  /// hold that many substeps (a ring in their two buffers, see
  /// `evolution::dg::dg_patch::DeviceFaceExchange`).
  RemoteOutboxes(
      const Kokkos::DefaultExecutionSpace& exec, size_t patch,
      const std::vector<Element<3>>& elements, const PatchTable<3>& patch_table,
      const std::function<bool(const std::string&)>& include_outbox = {},
      size_t number_of_buffers = 2);

  /// The remote patches that read the outboxes, in increasing order
  const std::vector<size_t>& readers() const { return readers_; }

  /// Error unless the remote patches among the `neighbor_patches` (with which
  /// the patch exchanges data in device memory) are the `readers()`, so that
  /// every patch gets the messages it waits for
  void check_readers(const std::vector<size_t>& neighbor_patches) const;

  /// Enqueue gathering the data of the readers from the `buffer` of the
  /// outboxes (the substep of the ring) and copying it to the host, on
  /// `exec`. The patch must wait for the device before `data()`.
  void enqueue(const Kokkos::DefaultExecutionSpace& exec, size_t buffer);

  /// The data of the last `enqueue()` for each reader, after the device
  /// finished it
  std::vector<std::pair<size_t, RemoteData>> data();

 private:
  // The faces of one outbox that a reader reads: the outbox's buffers and the
  // copies of the blocks into the reader's buffer
  struct Reads {
    std::array<Kokkos::View<double*>, 2> buffers{};
    DeviceBlockCopies copies{};
  };
  struct Reader {
    size_t patch = 0;
    std::vector<Reads> reads{};
    Kokkos::View<double*> buffer{};
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> host_buffer{};
    RemoteLayout layout{};
    bool layout_sent = false;
  };
  size_t patch_ = 0;
  size_t number_of_buffers_ = 2;
  std::vector<size_t> readers_{};
  std::vector<Reader> reader_data_{};
};

/*!
 * \brief Receive the `data` of a remote patch for the `reader` patch: copy it
 * into the reader's copy of the writer's outboxes in device memory, which the
 * `layout` of the data (see `RemoteOutboxes`) sets up, enqueued on `exec`.
 * Returns the notice that the data replaces (writer and buffer, see
 * `Tags::DeviceDataInbox`).
 *
 * \details The copy has one buffer, which the next data of the writer
 * overwrites: the reader's reads of the copy must be enqueued on `exec` before
 * that, as the patches' reads in a substep are. The host data is kept until the
 * next data of the writer arrives, so that the copy from it can complete
 * asynchronously, which the reader's wait for the device in its next substep
 * guarantees.
 */
std::pair<size_t, size_t> receive_remote_data(
    const Kokkos::DefaultExecutionSpace& exec, size_t reader, RemoteData data);

/// Remove the data that the `reader` patch received from remote patches (see
/// `receive_remote_data()`), e.g. before it is built again
void withdraw_remote_data(size_t reader);
#endif  // SPECTRE_KOKKOS
}  // namespace evolution::patches
