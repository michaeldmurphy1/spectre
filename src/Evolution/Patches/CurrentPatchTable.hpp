// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "Evolution/Patches/PatchTable.hpp"

namespace evolution::patches {
namespace Tags {
/*!
 * \brief The patch table of the elements now, in the DataBox of each patch.
 *
 * \details Initially the table of `Metavariables::patch_table_tag`, which is
 * in the global cache. Rebuilding the patches from the states of their
 * elements (see `Actions::SendElementStates`) may move elements between
 * patches, which changes the table of the patches but not that of the cache.
 */
template <size_t Dim>
struct CurrentPatchTable : db::SimpleTag {
  using type = PatchTable<Dim>;
};

/// The patch table after the patches are rebuilt, while they are (see
/// `Actions::SendElementStates`)
template <size_t Dim>
struct NextPatchTable : db::SimpleTag {
  using type = PatchTable<Dim>;
};
}  // namespace Tags

/// The patch table of the elements now: `Tags::CurrentPatchTable` if the
/// DataBox has it (that of a patch), else `Metavariables::patch_table_tag`
template <typename Metavariables, typename DbTagsList>
decltype(auto) current_patch_table(const db::DataBox<DbTagsList>& box) {
  if constexpr (db::tag_is_retrievable_v<
                    Tags::CurrentPatchTable<Metavariables::volume_dim>,
                    db::DataBox<DbTagsList>>) {
    return db::get<Tags::CurrentPatchTable<Metavariables::volume_dim>>(box);
  } else {
    return db::get<typename Metavariables::patch_table_tag>(box);
  }
}
}  // namespace evolution::patches
