// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Info.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
/*!
 * \brief Prepare the exchange of the data of the `patch` with other patches
 * before it is built, given the processor of each patch (`procs`).
 *
 * \details The outboxes of the patch's previous build (e.g. before repatching
 * or a restart) and its copies of those of remote patches go: the new patch
 * publishes the ones it has, the other patches read them when they first
 * exchange data, after all patches are built, and remote patches send the
 * layout of their data again. The remote patches (see `set_remote_patches()`)
 * are those in other processes, or all with `Tags::TreatAllPatchesAsRemote`.
 */
template <typename Metavariables>
void prepare_exchange(const size_t patch, const std::vector<size_t>& procs,
                      const Parallel::GlobalCache<Metavariables>& cache) {
  withdraw_device_outboxes(patch);
  withdraw_remote_data(patch);
  const auto my_node = Parallel::my_node<size_t>(cache);
  const bool all_remote = Parallel::get<Tags::TreatAllPatchesAsRemote>(cache);
  std::vector<bool> remote(procs.size());
  for (size_t p = 0; p < procs.size(); ++p) {
    remote[p] =
        all_remote or Parallel::node_of<size_t>(procs[p], cache) != my_node;
  }
  set_remote_patches(std::move(remote));
}
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
