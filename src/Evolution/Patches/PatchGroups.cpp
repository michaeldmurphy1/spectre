// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/PatchGroups.hpp"

#include <cstddef>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "Evolution/Patches/PatchTable.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::patches {
bool group_dg_patches() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value = std::getenv("SPECTRE_GROUP_DG_PATCHES");
  return value != nullptr and std::string{value} == "1";
}

PatchGroups::PatchGroups(const PatchTable<3>& patch_table,
                         const bool group_dg_patches) {
  const size_t number_of_patches = patch_table.number_of_patches();
  group_of_patch_.resize(number_of_patches);
  // The group of the DG patches of each partition
  std::map<size_t, size_t> dg_group_of_partition{};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    if (group_dg_patches and
        patch_table.method(patch) == Method::DiscontinuousGalerkin) {
      const size_t partition = patch_table.partition(patch);
      const auto [entry, inserted] =
          dg_group_of_partition.emplace(partition, patches_.size());
      if (inserted) {
        patches_.emplace_back();
      }
      group_of_patch_[patch] = entry->second;
      patches_[entry->second].push_back(patch);
    } else {
      group_of_patch_[patch] = patches_.size();
      patches_.push_back({patch});
    }
  }
}

size_t PatchGroups::group(const size_t patch) const {
  ASSERT(patch < group_of_patch_.size(),
         "Patch " << patch << " is not among the " << group_of_patch_.size()
                  << " patches of the groups");
  return group_of_patch_[patch];
}

const std::vector<size_t>& PatchGroups::patches(const size_t group) const {
  ASSERT(group < patches_.size(), "Group " << group << " is not among the "
                                           << patches_.size() << " groups");
  return patches_[group];
}

std::vector<size_t> PatchGroups::procs(
    const std::vector<size_t>& patch_procs) const {
  if (patch_procs.size() != number_of_patches()) {
    ERROR("Got the processors of " << patch_procs.size()
                                   << " patches instead of "
                                   << number_of_patches());
  }
  std::vector<size_t> result(patch_procs.size());
  for (size_t patch = 0; patch < result.size(); ++patch) {
    result[patch] = patch_procs[patches(group(patch)).front()];
  }
  return result;
}

void PatchGroups::pup(PUP::er& p) {
  p | group_of_patch_;
  p | patches_;
}

namespace {
struct Registry {
  std::mutex mutex{};
  std::optional<PatchGroups> groups{};
};
Registry& registry() {
  // Leaked, so that it outlives everything that uses it at exit
  static auto* const result = new Registry{};
  return *result;
}
}  // namespace

void set_patch_groups(PatchGroups patch_groups) {
  Registry& groups_registry = registry();
  const std::lock_guard lock(groups_registry.mutex);
  if (groups_registry.groups.has_value() and
      *groups_registry.groups != patch_groups) {
    ERROR("The members of the patch array set different groups of patches");
  }
  groups_registry.groups = std::move(patch_groups);
}

size_t array_member_of_patch(const size_t patch) {
  Registry& groups_registry = registry();
  const std::lock_guard lock(groups_registry.mutex);
  return groups_registry.groups.has_value()
             ? groups_registry.groups->group(patch)
             : patch;
}

size_t group_option(const std::string& name, const size_t default_value) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value = std::getenv(name.c_str());
  return value == nullptr ? default_value : std::stoul(std::string{value});
}

#ifdef SPECTRE_KOKKOS
void make_wait(const Kokkos::DefaultExecutionSpace& waiting,
               const Kokkos::DefaultExecutionSpace& on) {
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>) {
    if (waiting.cuda_stream() == on.cuda_stream()) {
      return;
    }
    cudaEvent_t event{};
    KOKKOS_IMPL_CUDA_SAFE_CALL(
        cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaEventRecord(event, on.cuda_stream()));
    KOKKOS_IMPL_CUDA_SAFE_CALL(
        cudaStreamWaitEvent(waiting.cuda_stream(), event, 0));
    // The wait above holds on to the event's work
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaEventDestroy(event));
    return;
  }
#endif  // KOKKOS_ENABLE_CUDA
  (void)waiting;
  on.fence("evolution::patches::make_wait");
}
#endif  // SPECTRE_KOKKOS

size_t first_patch_of_array_member(const size_t array_member) {
  Registry& groups_registry = registry();
  const std::lock_guard lock(groups_registry.mutex);
  return groups_registry.groups.has_value()
             ? groups_registry.groups->patches(array_member).front()
             : array_member;
}
}  // namespace evolution::patches
