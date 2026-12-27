// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Time/Tags/FixedLtsRatio.hpp"
#include "Time/Tags/HistoryEvolvedVariables.hpp"
#include "Time/Tags/StepperErrors.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>

namespace evolution::patches {
namespace ElementBoxes_detail {
template <typename Patch>
concept HasStepperErrors =
    requires(const Patch& patch) { patch.stepper_errors(); };

// Sets the `ErrorsTag` of the element `box` to the error estimates of the
// time stepper of the `patch`, if it has both
template <typename ErrorsTag, typename Patch, typename BoxType>
void set_stepper_errors(const Patch& patch, const gsl::not_null<BoxType*> box) {
  if constexpr (HasStepperErrors<Patch> and
                db::tag_is_retrievable_v<ErrorsTag, BoxType>) {
    db::mutate<ErrorsTag>(
        [&patch](const auto element_errors) {
          *element_errors = patch.stepper_errors();
        },
        box);
  } else {
    (void)patch, (void)box;
  }
}

// Sets the times and integration order of the history of the variables
// `VariablesTag` in the element `box` to those of the history of the patch in
// `patch_box`, without values (e.g. for `StepChoosers::PreventRapidIncrease`
// and the integration order of `Events::ObserveTimeStepVolume`), if the
// element box has it
template <typename VariablesTag, typename PatchDbTagsList, typename BoxType>
void set_history_times(const db::DataBox<PatchDbTagsList>& patch_box,
                       const gsl::not_null<BoxType*> box) {
  using HistoryTag = ::Tags::HistoryEvolvedVariables<VariablesTag>;
  if constexpr (db::tag_is_retrievable_v<HistoryTag, BoxType> and
                tmpl::size<::Tags::get_all_device_history_tags<
                        typename db::DataBox<PatchDbTagsList>::tags_list>>::
                        value > 0) {
    const auto& patch_history =
        db::get<evolution::patches::history_tag<PatchDbTagsList>>(patch_box);
    db::mutate<HistoryTag>(
        [&patch_history](const auto history) {
          history->clear();
          history->integration_order(patch_history.integration_order());
          // One point per record: the untyped access to the history (e.g. of
          // `StepChoosers::PreventRapidIncrease`) views the data of the
          // records, which an empty `Variables` doesn't have
          const db::prefix_variables<::Tags::dt, typename VariablesTag::type>
              placeholder{1, 0.0};
          for (size_t i = 0; i < patch_history.size(); ++i) {
            history->insert(patch_history.step_id(i),
                            HistoryTag::type::no_value, placeholder);
          }
        },
        box);
  } else {
    (void)patch_box, (void)box;
  }
}
}  // namespace ElementBoxes_detail

/// Where `for_each_element_box` gets the variables of the elements from
enum class ElementVariables {
  /// The right size but no meaningful values
  WithoutValues,
  /// The state of the elements at the current substep
  State,
  /// The last dense output of the patch (see `Patch::dense_output`)
  DenseOutput
};

/*!
 * \brief Calls `function(element_id, box)` with the DataBox of each element of
 * the patch in `PatchTag` (see `Patch::with_element_box`) at the time in the
 * DataBox of the patch, or of only the elements in the `slots` of the patch.
 *
 * \details The `variables_source` of the elements is copied from the device,
 * once for all elements. `ElementVariables::WithoutValues` is enough for
 * events whose `needs_evolved_variables()` is false (e.g. `ObserveTimeStep`
 * only counts the grid points) and saves most of the cost of the DataBoxes.
 */
template <typename PatchTag, typename DbTagsList, typename Metavariables,
          typename Function>
void for_each_element_box(const gsl::not_null<db::DataBox<DbTagsList>*> box_ptr,
                          Parallel::GlobalCache<Metavariables>& cache,
                          const ElementVariables variables_source,
                          const std::optional<std::vector<size_t>>& slots,
                          const Function& function) {
  constexpr size_t dim = Metavariables::volume_dim;
  const Kokkos::Profiling::ScopedRegion region{"patches::element_boxes"};
  const auto& box = *box_ptr;
  const auto& patch = db::get<PatchTag>(box);
  // Report failures of the last substep before anything sees its state
  patch.check_last_step(Parallel::device_execution_space());
  patch.prepare_element_boxes(
      Parallel::device_execution_space(), db::get<::Tags::Time>(box),
      Parallel::get<::domain::Tags::FunctionsOfTime>(cache));
  const auto& domain = db::get<::domain::Tags::Domain<dim>>(box);
  std::vector<typename std::decay_t<decltype(patch)>::ElementVariables>
      variables{};
  if (variables_source == ElementVariables::WithoutValues) {
    variables = patch.element_variables_without_values();
  } else {
    const Kokkos::Profiling::ScopedRegion copy_region{
        "patches::element_boxes::copy_variables"};
    const double time = db::get<::Tags::Time>(box);
    // The patch copies the variables into its host memory
    variables = with_state<PatchTag>(box, [&](const auto&... state) {
      return db::mutate<PatchTag>(
          [&](const auto mutable_patch) {
            return variables_source == ElementVariables::State
                       ? mutable_patch->element_variables(
                             Parallel::device_execution_space(), state...)
                       : mutable_patch->dense_element_variables(
                             Parallel::device_execution_space(), state...,
                             time);
          },
          box_ptr);
    });
  }
  // The elements step at the step of the patch (e.g. for
  // `evolution::dg::StepChoosers::FixedLtsRatio`), and have the error
  // estimates of the time stepper of the patch, the largest of its elements
  // (e.g. for `StepChoosers::ErrorControl`), and the times of its history
  const auto set_time_stepping = [&box, &patch](const auto element_box) {
    if constexpr (db::tag_is_retrievable_v<::Tags::FixedLtsRatio,
                                           db::DataBox<DbTagsList>>) {
      db::mutate<::Tags::FixedLtsRatio>(
          [](const gsl::not_null<std::optional<size_t>*> element_ratio,
             const std::optional<size_t>& patch_ratio) {
            *element_ratio = patch_ratio;
          },
          element_box, db::get<::Tags::FixedLtsRatio>(box));
    } else {
      (void)box;
    }
    ElementBoxes_detail::set_stepper_errors<
        ::Tags::StepperErrors<typename Metavariables::system::variables_tag>>(
        patch, element_box);
    ElementBoxes_detail::set_history_times<
        typename Metavariables::system::variables_tag>(box, element_box);
  };
  const auto& element_ids = patch.patch_elements().element_ids();
  for (size_t i = 0;
       i < (slots.has_value() ? slots->size() : element_ids.size()); ++i) {
    const size_t slot = slots.has_value() ? (*slots)[i] : i;
    std::optional<Kokkos::Profiling::ScopedRegion> make_box_region{
        "patches::element_boxes::make_box"};
    patch.with_element_box(cache, domain, slot, db::get<::Tags::Time>(box),
                           db::get<::Tags::TimeStepId>(box),
                           db::get<::Tags::TimeStep>(box),
                           std::move(variables[slot]), [&](auto& element_box) {
                             make_box_region.reset();
                             set_time_stepping(make_not_null(&element_box));
                             function(element_ids[slot], element_box);
                           });
  }
}

/// Calls `function(element_id, box)` with the DataBox of each element of the
/// patch in `PatchTag` (see the overload with `slots`)
template <typename PatchTag, typename DbTagsList, typename Metavariables,
          typename Function>
void for_each_element_box(const gsl::not_null<db::DataBox<DbTagsList>*> box_ptr,
                          Parallel::GlobalCache<Metavariables>& cache,
                          const ElementVariables variables_source,
                          const Function& function) {
  for_each_element_box<PatchTag>(box_ptr, cache, variables_source, std::nullopt,
                                 function);
}
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
