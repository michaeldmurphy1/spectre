// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/CapturedWorkKokkos.hpp"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "Parallel/Printf/Printf.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
namespace {
constexpr bool graphs_available =
#ifdef KOKKOS_ENABLE_CUDA
    std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>;
#else
    false;
#endif

bool graphs_requested() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value = std::getenv("SPECTRE_PATCH_GRAPHS");
  return value != nullptr and std::string{value} == "1";
}
}  // namespace

struct CapturedWork::Graphs {
#ifdef KOKKOS_ENABLE_CUDA
  std::unordered_map<size_t, cudaGraphExec_t> executables{};
  ~Graphs() {
    // Not checked: at exit the CUDA context may be gone already
    for (auto& [key, executable] : executables) {
      cudaGraphExecDestroy(executable);
    }
  }
#endif  // KOKKOS_ENABLE_CUDA
};

CapturedWork::CapturedWork() : graphs_(std::make_unique<Graphs>()) {}

CapturedWork::CapturedWork(std::string label, const size_t warmup)
    : label_(std::move(label)),
      warmup_(warmup),
      enabled_(graphs_available and graphs_requested()),
      graphs_(std::make_unique<Graphs>()) {}

CapturedWork::CapturedWork(CapturedWork&&) noexcept = default;
CapturedWork& CapturedWork::operator=(CapturedWork&&) noexcept = default;
CapturedWork::~CapturedWork() = default;

bool CapturedWork::begin(const Kokkos::DefaultExecutionSpace& exec,
                         const size_t key) {
  if (not enabled_ or ++calls_[key] <= warmup_) {
    return false;
  }
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (graphs_available) {
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaStreamBeginCapture(
        exec.cuda_stream(), cudaStreamCaptureModeThreadLocal));
    return true;
  }
#endif  // KOKKOS_ENABLE_CUDA
  (void)exec;
  return false;
}

void CapturedWork::end_and_launch(const Kokkos::DefaultExecutionSpace& exec,
                                  const size_t key) {
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (graphs_available) {
    cudaGraph_t graph = nullptr;
    KOKKOS_IMPL_CUDA_SAFE_CALL(
        cudaStreamEndCapture(exec.cuda_stream(), &graph));
    auto& executable = graphs_->executables[key];
    bool updated = false;
    if (executable != nullptr) {
      cudaGraphExecUpdateResultInfo result_info{};
      updated =
          cudaGraphExecUpdate(executable, graph, &result_info) == cudaSuccess;
      if (not updated) {
        // Clear the error of the failed update
        (void)cudaGetLastError();
        KOKKOS_IMPL_CUDA_SAFE_CALL(cudaGraphExecDestroy(executable));
        executable = nullptr;
      }
    }
    if (updated) {
      ++counts_.updates;
    } else {
      KOKKOS_IMPL_CUDA_SAFE_CALL(
          cudaGraphInstantiateWithFlags(&executable, graph, 0));
      ++counts_.instantiations;
      if (counts_.instantiations <= 3 or
          (counts_.instantiations & (counts_.instantiations - 1)) == 0) {
        Parallel::printf(
            "%s: graph %zu instantiated (%zu instantiations, %zu "
            "updates so far)\n",
            label_, key, counts_.instantiations, counts_.updates);
      }
    }
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaGraphDestroy(graph));
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaGraphLaunch(executable, exec.cuda_stream()));
    ++counts_.launches;
    return;
  }
#endif  // KOKKOS_ENABLE_CUDA
  (void)exec;
  (void)key;
  ERROR("No graphs without CUDA");
}
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
