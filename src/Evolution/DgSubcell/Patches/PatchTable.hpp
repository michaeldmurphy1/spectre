// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Domain.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/DiscontinuousGalerkin/OnlyDgBlockIds.hpp"
#include "Evolution/DiscontinuousGalerkin/OptionTags.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
template <size_t VolumeDim>
class Block;
namespace Spectral {
enum class Quadrature : uint8_t;
}  // namespace Spectral
/// \endcond

/// Running FD elements in patches on the device (see `evolution::patches`)
namespace evolution::dg::subcell::patches {
/*!
 * \brief The `evolution::patches::PatchTable` of the FD elements: the
 * elements that use the subcell (FD) grid for the whole evolution, i.e. for
 * which `evolution::dg::subcell::starts_on_subcell_grid()` is true (this
 * assumes `AlwaysUseSubcells`).
 *
 * \details The DG meshes of the elements are Legendre meshes with
 * `i1_quadrature`, as `domain::create_initial_mesh()` creates them. The
 * elements of the `only_dg_block_ids` are never FD elements.
 */
template <size_t Dim>
evolution::patches::PatchTable<Dim> patch_table(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    Spectral::Quadrature i1_quadrature,
    const std::vector<size_t>& only_dg_block_ids,
    bool subcell_enabled_at_external_boundary, bool dg_patches,
    const std::optional<size_t>& max_elements_per_patch = std::nullopt,
    bool dedicated_procs = false, bool dg_patches = false,
    const std::vector<std::unordered_set<Direction<Dim>>>&
        dg_patch_external_boundaries = {},
    const std::optional<size_t>& max_elements_per_dg_patch = std::nullopt,
    size_t number_of_partitions = 1);

/*!
 * \brief The patch table of `initial_table` (a table of `patch_table()`, with
 * the elements that may use subcell in FD patches) with the elements of
 * `dg_elements` that may use subcell held on DG, in DG patches.
 *
 * \details The DG patches support elements that may use subcell only as they
 * support those that never use it (see `patch_table()`): without external
 * boundaries, without neighbors outside patches, and with FD neighbors only
 * if each is the only neighbor in its direction, in the same block and with
 * the same mesh. They also need a DG patch of their mesh in their partition
 * of `initial_table` to move to. The elements of
 * `dg_elements` that don't satisfy this (also after others are left FD for the
 * same reason) stay FD. The table has the patches of `initial_table` (see the
 * `layout` of `evolution::patches::PatchTable`), some of which may be empty,
 * so that the patches keep their kinds and their number. The elements outside
 * patches stay there, and since they find their neighbors in patches in the
 * initial table, those must stay in their patches.
 */
template <size_t Dim>
evolution::patches::PatchTable<Dim> reassign(
    const evolution::patches::PatchTable<Dim>& initial_table,
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::unordered_set<ElementId<Dim>>& dg_elements);

namespace Tags {
/// \ingroup DataBoxTagsGroup
/// \brief Which FD elements belong to which patch. See `patch_table()`.
///
/// Uses `Metavariables::SubcellOptions::subcell_enabled_at_external_boundary`.
template <size_t Dim>
struct PatchTable : db::SimpleTag {
  using type = evolution::patches::PatchTable<Dim>;
  template <typename Metavariables>
  using option_tags =
      tmpl::list<::domain::OptionTags::DomainCreator<Dim>,
                 evolution::dg::OptionTags::OnlyDgBlocksAndGroups,
                 evolution::dg::OptionTags::Quadrature,
                 evolution::patches::OptionTags::MaxElementsPerPatch>;

  static constexpr bool pass_metavariables = true;
  template <typename Metavariables>
  static type create_from_options(
      const std::unique_ptr<::DomainCreator<Dim>>& domain_creator,
      const std::optional<std::vector<std::string>>&
          only_dg_block_and_group_names,
      const Spectral::Quadrature i1_quadrature,
      const std::optional<size_t>& max_elements_per_patch) {
    const auto domain = domain_creator->create_domain();
    return patch_table(
        domain.blocks(), domain_creator->initial_refinement_levels(),
        domain_creator->initial_extents(), i1_quadrature,
        evolution::dg::compute_only_dg_block_ids(
            only_dg_block_and_group_names, domain_creator->block_names(),
            domain_creator->block_groups(), domain.blocks()),
        Metavariables::SubcellOptions::subcell_enabled_at_external_boundary,
        max_elements_per_patch);
  }
};
}  // namespace Tags
}  // namespace evolution::dg::subcell::patches
