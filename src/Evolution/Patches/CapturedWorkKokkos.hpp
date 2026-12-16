// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
/*!
 * \brief Runs the device work of a part of a substep as a CUDA graph: the
 * kernels that a function enqueues are captured instead of launched, the
 * executable graph of the part is updated with them (or instantiated) and
 * launched with one call (a prototype, switched on by the environment
 * variable `SPECTRE_PATCH_GRAPHS=1`).
 *
 * \details The function runs as without graphs, including all its host work
 * (e.g. the time stepper's bookkeeping, the parameters it writes into pinned
 * buffers and the buffers it switches between), so only the launches change:
 * the arguments of the kernels of each call are those of that call
 * (`cudaGraphExecUpdate` puts them into the executable graph, whose topology
 * must stay the same, else it is instantiated again). The function must not
 * wait for the device, read device results on the host or allocate, so the
 * first `warmup` calls of each `key` (e.g. whether a substep completes a step)
 * run without capture, while their buffers are allocated.
 *
 * Without CUDA, or without the environment variable, `run()` calls the
 * function directly.
 */
class CapturedWork {
 public:
  CapturedWork();
  explicit CapturedWork(std::string label, size_t warmup = 4);
  CapturedWork(const CapturedWork&) = delete;
  CapturedWork& operator=(const CapturedWork&) = delete;
  CapturedWork(CapturedWork&&) noexcept;
  CapturedWork& operator=(CapturedWork&&) noexcept;
  ~CapturedWork();

  /// Run `enqueue(exec)`, captured into the graph of `key` (see above)
  template <typename Enqueue>
  void run(const Kokkos::DefaultExecutionSpace& exec, const size_t key,
           const Enqueue& enqueue) {
    if (not begin(exec, key)) {
      enqueue(exec);
      return;
    }
    enqueue(exec);
    end_and_launch(exec, key);
  }

  /// The calls with graphs, the graph updates and instantiations so far
  struct Counts {
    size_t launches = 0;
    size_t updates = 0;
    size_t instantiations = 0;
  };
  const Counts& counts() const { return counts_; }

 private:
  // Whether this call is captured; if so, starts the capture on the stream
  // of `exec`
  bool begin(const Kokkos::DefaultExecutionSpace& exec, size_t key);
  void end_and_launch(const Kokkos::DefaultExecutionSpace& exec, size_t key);

  struct Graphs;
  std::string label_{};
  size_t warmup_ = 4;
  bool enabled_ = false;
  std::unordered_map<size_t, size_t> calls_{};
  Counts counts_{};
  std::unique_ptr<Graphs> graphs_;
};
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
