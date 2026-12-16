// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "Utilities/Kokkos/KokkosCore.hpp"

/// \cond
namespace PUP {
class er;
}  // namespace PUP
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
/// \endcond

namespace evolution::patches {
/// Whether DG patches are grouped (see `PatchGroups`): set by the environment
/// variable `SPECTRE_GROUP_DG_PATCHES` to 1 (a prototype switch, so that the
/// inputs don't change)
bool group_dg_patches();

/*!
 * \brief Groups of the patches of a `PatchTable`, each evolved by one member
 * of the `PatchElementArray` that holds the state of all its patches in one
 * allocation (see `PatchGroup`).
 *
 * \details With `group_dg_patches`, all DG patches of each partition form one
 * group (a patch of each DG mesh), and each FD patch is a group of its own;
 * without, each patch is a group of its own, i.e. the groups are the patches.
 * Groups are numbered in the order of their first patches, and the patches of
 * a group are in increasing order. Patches stay the units of the exchange of
 * the data of faces (outboxes, notices, neighbors), so a group only changes
 * which member of the array evolves a patch and where its state is.
 *
 * Every process computes the same groups from the same table.
 */
class PatchGroups {
 public:
  PatchGroups() = default;
  PatchGroups(const PatchTable<3>& patch_table, bool group_dg_patches);

  size_t number_of_groups() const { return patches_.size(); }
  size_t number_of_patches() const { return group_of_patch_.size(); }

  /// The group of the `patch`
  size_t group(size_t patch) const;

  /// The patches of the `group`, in increasing order
  const std::vector<size_t>& patches(size_t group) const;

  /// Whether each group is a single patch
  bool groups_are_patches() const {
    return number_of_groups() == number_of_patches();
  }

  /// The processor of each patch: that of the first patch of its group in
  /// `patch_procs` (the processors of the patches, see `PatchTable::procs()`),
  /// so that the patches of a group are on the processor of its array member
  std::vector<size_t> procs(const std::vector<size_t>& patch_procs) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  bool operator==(const PatchGroups& rhs) const = default;

 private:
  std::vector<size_t> group_of_patch_{};
  std::vector<std::vector<size_t>> patches_{};
};

/// @{
/*!
 * \brief The groups of the patches in this process (see `PatchGroups`), for
 * the actions that send data to the array member that evolves a patch.
 *
 * \details Set by the systems' actions that set up the patches (every member
 * sets the same groups). Until set, each patch is its own group, i.e. its own
 * array member.
 */
void set_patch_groups(PatchGroups patch_groups);
size_t array_member_of_patch(size_t patch);
size_t first_patch_of_array_member(size_t array_member);
/// @}

/// The value of the environment variable `name` (a number), or
/// `default_value` (prototype switches of `PatchGroup`)
size_t group_option(const std::string& name, size_t default_value);

#ifdef SPECTRE_KOKKOS
/// Make the work enqueued on `waiting` from now on wait for the work enqueued
/// on `on` so far, without waiting on the host where the backend allows it
/// (CUDA events), else by fencing `on`
void make_wait(const Kokkos::DefaultExecutionSpace& waiting,
               const Kokkos::DefaultExecutionSpace& on);
#endif  // SPECTRE_KOKKOS
}  // namespace evolution::patches
