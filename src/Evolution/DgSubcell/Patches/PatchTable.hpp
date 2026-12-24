// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/DiscontinuousGalerkin/OnlyDgBlockIds.hpp"
#include "Evolution/DiscontinuousGalerkin/OptionTags.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "Time/LtsMode.hpp"
#include "Time/OptionTags/LocalTimeStepping.hpp"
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
 *
 * Without a maximum number of elements per patch, the elements of each kind
 * in a partition form patches of about equal cost, about
 * `patches_per_partition` per partition (see `evolution::patches::PatchTable`).
 *
 * With local time stepping, `region_of_element` gives the equal-rate region of
 * each element (see `evolution::patches::PatchTable::region()`); without it,
 * the elements are in none.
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
    size_t number_of_partitions = 1, size_t patches_per_partition = 1,
    const std::function<size_t(const ElementId<Dim>&)>& region_of_element = {});

/// The patches per partition (a GPU) without a maximum number of elements per
/// patch (see `patch_table()`): 4, with which the work of the patches on the
/// host overlaps that of the others on the device (measured for DG patches
/// on a GH200), or the value of the environment variable
/// `SPECTRE_PATCHES_PER_PARTITION` (for experiments)
size_t automatic_patches_per_partition();

/// The equal-rate region of each element in the `equal_rate_regions` (see
/// `evolution::patches::PatchTable::region()`): 0 for none, else one more than
/// the index of the region in the order of the regions' ids. ERRORs for
/// elements in several regions, as the elements do on the host.
template <size_t Dim>
std::function<size_t(const ElementId<Dim>&)> region_of_element(
    std::shared_ptr<const evolution::dg::EqualRateRegionsBase<Dim>>
        equal_rate_regions);

namespace PatchTable_detail {
// The equal-rate region generators of the executable, if it has them
template <typename Metavariables>
struct RegionGenerators {
  using type = tmpl::list<>;
};
template <typename Metavariables>
  requires requires { typename Metavariables::equal_rate_regions; }
struct RegionGenerators<Metavariables> {
  using type = typename Metavariables::equal_rate_regions;
};
template <size_t Dim, typename Generators>
struct RegionCreationTags {
  using type =
      typename evolution::dg::EqualRateRegions<Dim, Generators>::creation_tags;
};
template <size_t Dim>
struct RegionCreationTags<Dim, tmpl::list<>> {
  using type = tmpl::list<>;
};
}  // namespace PatchTable_detail

/*!
 * \brief The patch table of `initial_table` (a table of `patch_table()`, with
 * the elements that may use subcell in FD patches) with the elements of
 * `dg_elements` that may use subcell held on DG, in DG patches.
 *
 * \details The DG patches support elements that may use subcell only as they
 * support those that never use it (see `patch_table()`): without external
 * boundaries, and with FD neighbors only
 * if each is the only neighbor in its direction, in the same block and with
 * the same mesh. They also need a DG patch of their mesh in their partition
 * of `initial_table` to move to. The elements of
 * `dg_elements` that don't satisfy this (also after others are left FD for the
 * same reason) stay FD. The table has the patches of `initial_table` (see the
 * `layout` of `evolution::patches::PatchTable`), some of which may be empty,
 * so that the patches keep their kinds and their number.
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
  using region_generators =
      typename PatchTable_detail::RegionGenerators<Metavariables>::type;
  template <typename Metavariables>
  using option_tags = tmpl::append<
      tmpl::list<::domain::OptionTags::DomainCreator<Dim>,
                 evolution::dg::OptionTags::OnlyDgBlocksAndGroups,
                 evolution::dg::OptionTags::Quadrature,
                 evolution::patches::OptionTags::MaxElementsPerPatch,
                 evolution::patches::OptionTags::MaxElementsPerDgPatch,
                 evolution::patches::OptionTags::Partitions,
                 ::OptionTags::LocalTimeStepping>,
      typename PatchTable_detail::RegionCreationTags<
          Dim, region_generators<Metavariables>>::type>;

  static constexpr bool pass_metavariables = true;
  /// With local time stepping, the patches hold the elements of one
  /// equal-rate region (of `Metavariables::equal_rate_regions`, whose options
  /// are the `region_options`)
  template <typename Metavariables, typename... RegionOptions>
  static type create_from_options(
      const std::unique_ptr<::DomainCreator<Dim>>& domain_creator,
      const std::optional<std::vector<std::string>>&
          only_dg_block_and_group_names,
      const Spectral::Quadrature i1_quadrature,
      const std::optional<size_t>& max_elements_per_patch,
      const std::optional<size_t>& max_elements_per_dg_patch,
      const std::optional<size_t>& number_of_partitions, const LtsMode lts_mode,
      const RegionOptions&... region_options) {
    std::function<size_t(const ElementId<Dim>&)> region_of{};
    if constexpr (sizeof...(RegionOptions) > 0) {
      if (lts_mode != LtsMode::Off) {
        region_of = region_of_element<Dim>(
            std::make_shared<const evolution::dg::EqualRateRegions<
                Dim, region_generators<Metavariables>>>(region_options...));
      }
    } else {
      (void)lts_mode;
    }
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
            static_cast<size_t>(sys::number_of_nodes())),
        automatic_patches_per_partition(), region_of);
  }
};

/*!
 * \brief Which DG elements belong to which patch, for systems without subcell:
 * all elements are in DG patches (see `patch_table()` with all blocks DG-only).
 *
 * \details As `PatchTable`, without the options of subcell: the number of
 * partitions is one per node unless the `Partitions` option gives it, and
 * executables set `Metavariables::dg_patch_boundary_conditions` to the list of
 * the types of boundary conditions that DG patches support (possibly empty).
 */
template <size_t Dim>
struct DgOnlyPatchTable : db::SimpleTag {
  using type = evolution::patches::PatchTable<Dim>;
  template <typename Metavariables>
  using region_generators =
      typename PatchTable_detail::RegionGenerators<Metavariables>::type;
  template <typename Metavariables>
  using option_tags = tmpl::append<
      tmpl::list<::domain::OptionTags::DomainCreator<Dim>,
                 evolution::dg::OptionTags::Quadrature,
                 evolution::patches::OptionTags::MaxElementsPerDgPatch,
                 evolution::patches::OptionTags::Partitions,
                 ::OptionTags::LocalTimeStepping>,
      typename PatchTable_detail::RegionCreationTags<
          Dim, region_generators<Metavariables>>::type>;

  static constexpr bool pass_metavariables = true;
  template <typename Metavariables, typename... RegionOptions>
  static type create_from_options(
      const std::unique_ptr<::DomainCreator<Dim>>& domain_creator,
      const Spectral::Quadrature i1_quadrature,
      const std::optional<size_t>& max_elements_per_dg_patch,
      const std::optional<size_t>& number_of_partitions, const LtsMode lts_mode,
      const RegionOptions&... region_options) {
    std::function<size_t(const ElementId<Dim>&)> region_of{};
    if constexpr (sizeof...(RegionOptions) > 0) {
      if (lts_mode != LtsMode::Off) {
        region_of = region_of_element<Dim>(
            std::make_shared<const evolution::dg::EqualRateRegions<
                Dim, region_generators<Metavariables>>>(region_options...));
      }
    } else {
      (void)lts_mode;
    }
    const auto domain = domain_creator->create_domain();
    // The external boundaries with boundary conditions that DG patches support
    std::vector<std::unordered_set<Direction<Dim>>>
        dg_patch_external_boundaries(domain.blocks().size());
    const auto boundary_conditions =
        domain_creator->external_boundary_conditions();
    for (size_t block = 0; block < boundary_conditions.size(); ++block) {
      for (const auto& [direction, condition] : boundary_conditions[block]) {
        bool supported = false;
        tmpl::for_each<typename Metavariables::dg_patch_boundary_conditions>(
            [&supported,
             &condition]<typename Condition>(tmpl::type_<Condition> /*meta*/) {
              supported = supported or dynamic_cast<const Condition*>(
                                           condition.get()) != nullptr;
            });
        if (supported) {
          dg_patch_external_boundaries[block].insert(direction);
        }
      }
    }
    std::vector<size_t> all_blocks(domain.blocks().size());
    for (size_t block = 0; block < all_blocks.size(); ++block) {
      all_blocks[block] = block;
    }
    return patch_table(domain.blocks(),
                       domain_creator->initial_refinement_levels(),
                       domain_creator->initial_extents(), i1_quadrature,
                       all_blocks, false, true, std::nullopt,
                       dg_patch_external_boundaries, max_elements_per_dg_patch,
                       number_of_partitions.value_or(
                           static_cast<size_t>(sys::number_of_nodes())),
                       automatic_patches_per_partition(), region_of);
  }
};
}  // namespace Tags
}  // namespace evolution::dg::subcell::patches
