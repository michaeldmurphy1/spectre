// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Parallel/NodeLoopKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <atomic>
#include <converse.h>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>

#include "Parallel/ActionTiming.hpp"

namespace Parallel {
namespace {
// The Converse handler of the notices of loops, or -1 if it isn't registered
std::atomic<int>& notice_handler() {
  static std::atomic<int> result{-1};
  return result;
}

struct Loop {
  // The body lives on the stack of the PE that started the loop, which waits
  // until all of `body`'s calls are done. Later notices only find that no
  // index is left, so they don't call it.
  const std::function<void(size_t)>* body = nullptr;
  size_t size = 0;
  std::atomic<size_t> next{0};
  std::atomic<size_t> done{0};
  std::mutex mutex{};
  std::exception_ptr exception{};
};

// A Converse message that asks another PE to help with a loop. The loop is
// shared, since the PE may get the notice after the loop is done.
struct Notice {
  std::array<char, CmiMsgHeaderSizeBytes> header;
  std::shared_ptr<Loop> loop;
};

// Call the body for the indices that are left, one at a time, and return
// how many this PE took
size_t work_on(Loop& loop) {
  size_t taken = 0;
  for (size_t i = loop.next.fetch_add(1); i < loop.size;
       i = loop.next.fetch_add(1)) {
    try {
      (*loop.body)(i);
    } catch (...) {
      const std::scoped_lock lock{loop.mutex};
      if (loop.exception == nullptr) {
        loop.exception = std::current_exception();
      }
    }
    loop.done.fetch_add(1, std::memory_order_release);
    ++taken;
  }
  return taken;
}

void handle_notice(void* const message) {
  auto* const notice = static_cast<Notice*>(message);
  const std::shared_ptr<Loop> loop = std::move(notice->loop);
  std::destroy_at(notice);
  CmiFree(message);
  if (not action_timing::enabled()) {
    work_on(*loop);
    return;
  }
  // The time spent helping counts as busy time of this PE, as an action of a
  // `NodeLoop` object
  static const char helper{};
  // Never freed, because the timing is written at exit
  static const std::string* const help = new std::string("Help");
  const double start = action_timing::now();
  if (work_on(*loop) > 0) {
    if (not action_timing::has_name(&helper)) {
      action_timing::set_name(&helper, "NodeLoop");
    }
    action_timing::record(&helper, *help, CmiMyPe(), start,
                          action_timing::now());
  }
}
}  // namespace

void parallel_for_on_node(const size_t size,
                          const std::function<void(size_t)>& body) {
  const int handler = notice_handler().load();
  const auto node_size = static_cast<size_t>(CmiMyNodeSize());
  if (handler < 0 or size < 2 or node_size < 2) {
    for (size_t i = 0; i < size; ++i) {
      body(i);
    }
    return;
  }
  const auto loop = std::make_shared<Loop>();
  loop->body = &body;
  loop->size = size;
  // The PEs after this one on the node, as many as can get an index
  const auto my_rank = static_cast<size_t>(CmiMyRank());
  const size_t number_of_helpers = std::min(size - 1, node_size - 1);
  for (size_t helper = 1; helper <= number_of_helpers; ++helper) {
    void* const message = CmiAlloc(sizeof(Notice));
    auto* const notice = new (message) Notice{};
    notice->loop = loop;
    CmiSetHandler(message, handler);
    CmiPushPE(static_cast<int>((my_rank + helper) % node_size), message);
  }
  work_on(*loop);
  while (loop->done.load(std::memory_order_acquire) < size) {
    std::this_thread::yield();
  }
  if (loop->exception != nullptr) {
    std::rethrow_exception(loop->exception);
  }
}

namespace NodeLoop_detail {
void register_notice_handler() {
  // Each PE registers the handler in the same order, so it gets the same index
  notice_handler().store(CmiRegisterHandler(handle_notice));
}
}  // namespace NodeLoop_detail
}  // namespace Parallel
#endif  // SPECTRE_KOKKOS
