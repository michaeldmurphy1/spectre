// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cstddef>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::patches {
namespace {
// The outboxes published by the patches of the process
class Registry {
 public:
  // Never destroyed, as the finalize hook runs in an `std::atexit` handler
  // registered before the registry is constructed (see
  // `Parallel::device_execution_space()`)
  static Registry& instance() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    static auto* const registry = new Registry{};
    return *registry;
  }

  void publish(const size_t patch, const std::string& name,
               DeviceOutbox outbox) {
    const std::scoped_lock lock{mutex_};
    if (not finalize_hook_pushed_) {
      // The device memory must be freed before Kokkos is finalized
      Kokkos::push_finalize_hook([]() { Registry::instance().clear(); });
      finalize_hook_pushed_ = true;
    }
    outboxes_.insert_or_assign(std::pair{patch, name}, std::move(outbox));
  }

  DeviceOutbox published(const size_t patch, const std::string& name) {
    const std::scoped_lock lock{mutex_};
    const auto it = outboxes_.find(std::pair{patch, name});
    if (it == outboxes_.end()) {
      ERROR("The patch " << patch << " hasn't published the outbox '" << name
                         << "' in this process");
    }
    return it->second;
  }

  void withdraw(const size_t patch) {
    const std::scoped_lock lock{mutex_};
    std::erase_if(outboxes_, [&patch](const auto& entry) {
      return entry.first.first == patch;
    });
  }

  void clear() {
    const std::scoped_lock lock{mutex_};
    outboxes_.clear();
  }

 private:
  std::mutex mutex_{};
  std::map<std::pair<size_t, std::string>, DeviceOutbox> outboxes_{};
  bool finalize_hook_pushed_ = false;
};

Kokkos::View<size_t*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                                const std::vector<size_t>& values,
                                const std::string& label) {
  const Kokkos::View<size_t*> result{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, label),
      values.size()};
  const Kokkos::View<const size_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
      host{values.data(), values.size()};
  Kokkos::deep_copy(exec, result, host);
  return result;
}
}  // namespace

void publish_device_outbox(const size_t patch, const std::string& name,
                           DeviceOutbox outbox) {
  Registry::instance().publish(patch, name, std::move(outbox));
}

DeviceOutbox published_device_outbox(const size_t patch,
                                     const std::string& name) {
  return Registry::instance().published(patch, name);
}

void withdraw_device_outboxes(const size_t patch) {
  Registry::instance().withdraw(patch);
}

DeviceBlockCopies::DeviceBlockCopies(const Kokkos::DefaultExecutionSpace& exec,
                                     const std::vector<Block>& blocks) {
  std::vector<size_t> sources(blocks.size());
  std::vector<size_t> destinations(blocks.size());
  std::vector<size_t> sizes(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    sources[i] = blocks[i].source;
    destinations[i] = blocks[i].destination;
    sizes[i] = blocks[i].size;
  }
  sources_ = to_device(exec, sources, "DeviceBlockCopies sources");
  destinations_ =
      to_device(exec, destinations, "DeviceBlockCopies destinations");
  sizes_ = to_device(exec, sizes, "DeviceBlockCopies sizes");
  exec.fence("DeviceBlockCopies");
}

void DeviceBlockCopies::apply(const Kokkos::DefaultExecutionSpace& exec,
                              const Kokkos::View<double*>& destination,
                              const Kokkos::View<const double*>& source) const {
  if (empty()) {
    return;
  }
  const auto sources = sources_;
  const auto destinations = destinations_;
  const auto sizes = sizes_;
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  // A team for each block, with consecutive threads copying consecutive
  // values
  Kokkos::parallel_for(
      "evolution::patches::DeviceBlockCopies::apply",
      TeamPolicy(exec, static_cast<int>(sources.extent(0)), Kokkos::AUTO),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const auto block = static_cast<size_t>(team.league_rank());
        const size_t from = sources(block);
        const size_t to = destinations(block);
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, sizes(block)),
            [&](const size_t i) { destination(to + i) = source(from + i); });
      });
}
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
