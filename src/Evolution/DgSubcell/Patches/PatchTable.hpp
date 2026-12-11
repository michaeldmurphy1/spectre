// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/DiscontinuousGalerkin/OnlyDgBlockIds.hpp"
#include "Evolution/DiscontinuousGalerkin/OptionTags.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "Utilities/System/ParallelInfo.hpp"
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
 * \brief The `evolution::patches::PatchTable` of all elements of a system
 * with FD (and, with `dg_patches`, DG) patches.
 *
 * \details The elements that use the subcell (FD) grid for the whole
 * evolution, i.e. for which `evolution::dg::subcell::starts_on_subcell_grid()`
 * is true (this assumes `AlwaysUseSubcells`), are in FD patches. The elements
 * that never use subcell (see
 * `evolution::dg::subcell::subcell_allowed_in_element()`: those in or
 * bordering one of the `only_dg_block_ids`, or whose meshes don't support it)
 * are in DG patches (`evolution::patches::Method` is `DiscontinuousGalerkin`,
 * see `evolution::dg::dg_patch`). The DG meshes of the elements are Legendre
 * meshes with `i1_quadrature`, as `domain::create_initial_mesh()` creates
 * them.
 *
 * Every element must be in a patch, so this ERRORs for an element that
 * - may switch between DG and FD (neither of the above);
 * - never uses subcell without `dg_patches`;
 * - is in a DG patch and has an external boundary that isn't among the
 *   `dg_patch_external_boundaries` of its block (by direction in the block),
 *   i.e. whose boundary condition DG patches don't support;
 * - is in a DG patch and has an FD neighbor that isn't the only neighbor in its
 *   direction, in the same block and with the same mesh.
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
    const std::vector<std::unordered_set<Direction<Dim>>>&
        dg_patch_external_boundaries = {},
    const std::optional<size_t>& max_elements_per_dg_patch = std::nullopt,
    size_t number_of_partitions = 1);

namespace Tags {
/// \ingroup DataBoxTagsGroup
/// \brief Which FD elements belong to which patch. See `patch_table()`.
///
/// The number of partitions is one per node (`sys::number_of_nodes()`)
/// unless the `Partitions` option gives it. Uses
/// `Metavariables::SubcellOptions::subcell_enabled_at_external_boundary`.
/// Executables with DG patches set
/// `Metavariables::dg_patch_boundary_conditions` to the list of the types of
/// boundary conditions that DG patches support (possibly empty); without it,
/// the executable has only FD patches.
template <size_t Dim>
struct PatchTable : db::SimpleTag {
  using type = evolution::patches::PatchTable<Dim>;
  template <typename Metavariables>
  using option_tags =
      tmpl::list<::domain::OptionTags::DomainCreator<Dim>,
                 evolution::dg::OptionTags::OnlyDgBlocksAndGroups,
                 evolution::dg::OptionTags::Quadrature,
                 evolution::patches::OptionTags::MaxElementsPerPatch,
                 evolution::patches::OptionTags::MaxElementsPerDgPatch,
                 evolution::patches::OptionTags::Partitions>;

  static constexpr bool pass_metavariables = true;
  template <typename Metavariables>
  static type create_from_options(
      const std::unique_ptr<::DomainCreator<Dim>>& domain_creator,
      const std::optional<std::vector<std::string>>&
          only_dg_block_and_group_names,
      const Spectral::Quadrature i1_quadrature,
      const std::optional<size_t>& max_elements_per_patch,
      const std::optional<size_t>& max_elements_per_dg_patch,
      const std::optional<size_t>& number_of_partitions) {
    constexpr bool dg_patches =
        requires { typename Metavariables::dg_patch_boundary_conditions; };
    const auto domain = domain_creator->create_domain();
    // The external boundaries with boundary conditions that DG patches support
    std::vector<std::unordered_set<Direction<Dim>>>
        dg_patch_external_boundaries(domain.blocks().size());
    if constexpr (dg_patches) {
      const auto boundary_conditions =
          domain_creator->external_boundary_conditions();
      for (size_t block = 0; block < boundary_conditions.size(); ++block) {
        for (const auto& [direction, condition] : boundary_conditions[block]) {
          bool supported = false;
          tmpl::for_each<typename Metavariables::dg_patch_boundary_conditions>(
              [&supported, &condition]<typename Condition>(
                  tmpl::type_<Condition> /*meta*/) {
                supported = supported or dynamic_cast<const Condition*>(
                                             condition.get()) != nullptr;
              });
          if (supported) {
            dg_patch_external_boundaries[block].insert(direction);
          }
        }
      }
    }
    return patch_table(
        domain.blocks(), domain_creator->initial_refinement_levels(),
        domain_creator->initial_extents(), i1_quadrature,
        evolution::dg::compute_only_dg_block_ids(
            only_dg_block_and_group_names, domain_creator->block_names(),
            domain_creator->block_groups(), domain.blocks()),
        Metavariables::SubcellOptions::subcell_enabled_at_external_boundary,
        dg_patches, max_elements_per_patch, dg_patch_external_boundaries,
        max_elements_per_dg_patch,
        number_of_partitions.value_or(
            static_cast<size_t>(sys::number_of_nodes())));
  }
};
}  // namespace Tags
}  // namespace evolution::dg::subcell::patches
