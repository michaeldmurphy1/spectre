// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/Tags/ChangeFixedLtsRatioTags.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Time/StepChoosers/StepChooser.hpp"
#include "Time/Tags/LtsStepChoosers.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::patches {
/// The patches of the equal-rate `region` (see `PatchTable::region()`), in
/// increasing order
template <size_t Dim>
std::vector<size_t> patches_in_region(const PatchTable<Dim>& patch_table,
                                      const size_t region) {
  std::vector<size_t> result{};
  for (size_t patch = 0; patch < patch_table.number_of_patches(); ++patch) {
    if (patch_table.region(patch) == region) {
      result.push_back(patch);
    }
  }
  return result;
}

namespace Tags {
/// For the first patch of each equal-rate region, which reduces the steps
/// that the patches of the region request with
/// `dg::Events::ChangeFixedLtsRatio` (see
/// `Actions::ReduceFixedLtsRatioStep`): by the step to change and the number
/// of the event among those of that step, the number of patches that sent
/// their step and the smallest of them.
struct FixedLtsRatioRequests : db::SimpleTag {
  using type = std::map<std::pair<std::pair<int64_t, uint64_t>, size_t>,
                        std::pair<size_t, double>>;
};

/// No step choosers for the steps of elements outside equal-rate regions,
/// for `::ChangeStepSize` in patches (see `ChangeStepSizeCacheTag`)
struct NoLtsStepChoosers : db::SimpleTag {
  using type =
      std::vector<std::unique_ptr<::StepChooser<StepChooserUse::LtsStep>>>;
  using option_tags = tmpl::list<>;
  static constexpr bool pass_metavariables = false;
  static type create_from_options() { return {}; }
};
}  // namespace Tags

namespace ChangeStepSize_detail {
template <typename Tag>
struct CacheTag {
  using type = Tag;
};
template <>
struct CacheTag<::Tags::LtsStepChoosers> {
  using type = Tags::NoLtsStepChoosers;
};
}  // namespace ChangeStepSize_detail

/*!
 * \brief The global cache tags of `::ChangeStepSize` in patches, as its
 * `CacheTagPrefix`.
 *
 * \details With local time stepping, patches hold only elements of equal-rate
 * regions, whose step `::ChangeStepSize` takes from `::Tags::FixedLtsRatio`
 * instead of from the `::Tags::LtsStepChoosers` (see
 * `check_local_time_stepping()`), so patches don't need those options:
 * `Tags::NoLtsStepChoosers` replaces them.
 */
template <typename Tag>
using ChangeStepSizeCacheTag = typename ChangeStepSize_detail::CacheTag<Tag>::type;

namespace Actions {
/*!
 * \brief Stores the step size that the patches of the equal-rate region of
 * the receiving patch requested for the step `step_to_change` with an
 * execution of `dg::Events::ChangeFixedLtsRatio`, for
 * `evolution::dg::Actions::ChangeFixedLtsRatio`, as
 * `dg::Events::ChangeFixedLtsRatio_detail::StoreNewStep` does for an element.
 */
struct StoreFixedLtsRatioStep {
  template <typename ParallelComponent, typename DbTagsList,
            typename Metavariables>
  static void apply(db::DataBox<DbTagsList>& box,
                    Parallel::GlobalCache<Metavariables>& /*cache*/,
                    const int /*array_index*/,
                    const std::pair<int64_t, uint64_t>& step_to_change,
                    const double new_step_size) {
    db::mutate<evolution::dg::Tags::ChangeFixedLtsRatio::NewStepSize>(
        [&](const gsl::not_null<
            std::map<std::pair<int64_t, uint64_t>, std::vector<double>>*>
                step_sizes) {
          (*step_sizes)[step_to_change].push_back(new_step_size);
        },
        make_not_null(&box));
  }
};

/*!
 * \brief Reduces the step sizes that the patches of the equal-rate `region`
 * request with an execution of `dg::Events::ChangeFixedLtsRatio` on the first
 * patch of the region, and sends the smallest to all of them
 * (`StoreFixedLtsRatioStep`) once all have sent theirs.
 *
 * \details The host reduces them over a section of the elements of the region
 * instead. All patches of a region run the same events at the same steps, so
 * `event_number`, the number of executions for the same `step_to_change`
 * before this one, identifies the execution.
 */
struct ReduceFixedLtsRatioStep {
  template <typename ParallelComponent, typename DbTagsList,
            typename Metavariables>
  static void apply(db::DataBox<DbTagsList>& box,
                    Parallel::GlobalCache<Metavariables>& cache,
                    const int /*array_index*/, const size_t region,
                    const std::pair<int64_t, uint64_t>& step_to_change,
                    const size_t event_number, const double step_size) {
    const auto patches = patches_in_region(
        db::get<Tags::CurrentPatchTable<Metavariables::volume_dim>>(box),
        region);
    std::optional<double> reduced_step_size{};
    db::mutate<Tags::FixedLtsRatioRequests>(
        [&](const gsl::not_null<Tags::FixedLtsRatioRequests::type*> requests) {
          const std::pair key{step_to_change, event_number};
          const auto entry =
              requests
                  ->try_emplace(key, 0, std::numeric_limits<double>::infinity())
                  .first;
          auto& [number_of_patches, smallest] = entry->second;
          ++number_of_patches;
          smallest = std::min(smallest, step_size);
          ASSERT(number_of_patches <= patches.size(),
                 "Received " << number_of_patches << " step sizes for "
                             << patches.size() << " patches.");
          if (number_of_patches == patches.size()) {
            reduced_step_size = smallest;
            requests->erase(entry);
          }
        },
        make_not_null(&box));
    if (reduced_step_size.has_value()) {
      auto& proxy = Parallel::get_parallel_component<ParallelComponent>(cache);
      for (const size_t patch : patches) {
        Parallel::simple_action<StoreFixedLtsRatioStep>(
            proxy[static_cast<int>(patch)], step_to_change, *reduced_step_size);
      }
    }
  }
};
}  // namespace Actions
}  // namespace evolution::patches
