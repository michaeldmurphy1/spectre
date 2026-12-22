// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <utility>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/TaggedVariant.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Time/StepperErrorEstimate.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Tags/VariableOrderAlgorithm.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Time/VariableOrderAlgorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>

/// Actions of the patches (see `PatchElementArray`)
///
/// The actions don't depend on the method or the system: `PatchTag` holds the
/// patch of a system and a method (e.g.
/// `grmhd::ValenciaDivClean::fd_patch::Patch`), which provides the operations
/// that the actions call (see the patch section of the GPU support guide). The
/// state of the elements is in the DataBox with the patch's `state_tags` (see
/// `evolution::patches::with_state`), and the actions pass it to the patch.
/// This file has the actions of a step; see also `EventActionsKokkos.hpp`,
/// `SelfStartKokkos.hpp` and `RunOnZerothElement.hpp`.
namespace evolution::patches::Actions {
/*!
 * \brief Write the boundary data of the patch's elements for their neighbors
 * in other patches and notify these patches.
 *
 * \details The patch writes the data into its outboxes in device memory (see
 * `evolution::patches::DeviceOutbox`), given the current and next
 * `TimeStepId` and the functions of time, since DG patches compute the volume
 * terms of the substep before sending. The patches that read the data in
 * device memory get a notice of it (`Tags::DeviceDataInbox`), or the data
 * itself if they are remote (`Tags::RemoteDataInbox`, see
 * `evolution::patches::RemoteOutboxes`), with the current `TimeStepId`.
 */
template <typename PatchTag>
struct SendBoundaryData {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    const TimeStepId& next_time_step_id =
        db::get<::Tags::Next<::Tags::TimeStepId>>(box);
    const auto& functions_of_time =
        Parallel::get<::domain::Tags::FunctionsOfTime>(cache);
    with_state<PatchTag>(box, [&](const auto&... state) {
      db::mutate<PatchTag>(
          [&](const auto patch) {
            patch->prepare_send(Parallel::device_execution_space(), state...,
                                time_step_id, next_time_step_id,
                                functions_of_time);
          },
          make_not_null(&box));
    });
    const Kokkos::Profiling::ScopedRegion region{
        "patches::SendBoundaryData::send"};
    auto& patch_proxy =
        Parallel::get_parallel_component<ParallelComponent>(cache);
    // The patches of the process that read the data of their faces with this
    // patch's elements from device memory, and the remote patches that read
    // it from messages
    const auto patch_index = static_cast<size_t>(array_index);
    const auto& patch = db::get<PatchTag>(box);
    for (const size_t neighbor : patch.device_neighbor_patches()) {
      if (not is_remote(neighbor, patch_index)) {
        Parallel::receive_data<Tags::DeviceDataInbox>(
            patch_proxy[static_cast<int>(neighbor)], time_step_id,
            std::pair{patch_index, patch.device_data_buffer()});
      }
    }
    // With local time stepping, the neighbor patches of other equal-rate
    // regions in the process, and the remote ones
    if constexpr (requires { patch.lts_neighbor_patches(); }) {
      const size_t integration_order =
          db::get<history_tag<DbTagsList>>(box).integration_order();
      for (const size_t neighbor : patch.lts_neighbor_patches()) {
        Parallel::receive_data<Tags::LtsDataInbox>(
            patch_proxy[static_cast<int>(neighbor)], time_step_id,
            Tags::LtsNotice{.patch = patch_index,
                            .buffer = patch.lts_buffer(),
                            .integration_order = integration_order,
                            .next_time_step_id = next_time_step_id});
      }
      auto lts_remote_data = db::mutate<PatchTag>(
          [](const auto mutable_patch) {
            return mutable_patch->lts_remote_data();
          },
          make_not_null(&box));
      for (auto& [reader, data] : lts_remote_data) {
        Parallel::receive_data<Tags::LtsRemoteDataInbox>(
            patch_proxy[static_cast<int>(reader)], time_step_id,
            Tags::LtsRemoteData{.data = std::move(data),
                                .integration_order = integration_order,
                                .next_time_step_id = next_time_step_id});
      }
    }
    auto remote_data = db::mutate<PatchTag>(
        [](const auto mutable_patch) { return mutable_patch->remote_data(); },
        make_not_null(&box));
    for (auto& [reader, data] : remote_data) {
      Parallel::receive_data<Tags::RemoteDataInbox>(
          patch_proxy[static_cast<int>(reader)], time_step_id, std::move(data));
    }
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Wait for the notices of the neighbor patches of the current substep
 * (and the data of remote neighbor patches) and pass them to the patch
 * (`Patch::receive`).
 *
 * \details The data of remote patches is copied to the patch's copies of
 * their outboxes in device memory (`evolution::patches::receive_remote_data`)
 * and passed to the patch as notices, as from the patches of the process.
 */
template <typename PatchTag>
struct ReceiveBoundaryData {
  using inbox_tags = tmpl::list<Tags::DeviceDataInbox, Tags::RemoteDataInbox,
                                Tags::LtsDataInbox, Tags::LtsRemoteDataInbox>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box, tuples::TaggedTuple<InboxTags...>& inboxes,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int array_index, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    auto& device_inbox = tuples::get<Tags::DeviceDataInbox>(inboxes);
    auto& remote_inbox = tuples::get<Tags::RemoteDataInbox>(inboxes);
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    const auto device_messages = device_inbox.find(time_step_id);
    const auto remote_messages = remote_inbox.find(time_step_id);
    Tags::DeviceDataInbox::messages_type notices{};
    if (device_messages != device_inbox.end()) {
      notices = device_messages->second;
    }
    // The data of remote patches counts as their notices
    if (remote_messages != remote_inbox.end()) {
      for (const RemoteData& data : remote_messages->second) {
        notices.emplace_back(data.writer, 0);
      }
    }
    if (not db::get<PatchTag>(box).received_all(notices)) {
      return {Parallel::AlgorithmExecution::Retry, std::nullopt};
    }
    // With local time stepping, the data of the neighbor patches of other
    // equal-rate regions that the substep needs, which may have arrived in
    // earlier substeps
    if constexpr (requires(typename PatchTag::type& patch) {
                    patch.lts_neighbor_patches();
                  }) {
      auto& lts_inbox = tuples::get<Tags::LtsDataInbox>(inboxes);
      auto& lts_remote_inbox = tuples::get<Tags::LtsRemoteDataInbox>(inboxes);
      const bool received_lts = db::mutate<PatchTag>(
          [&](const auto patch, const TimeStepper& time_stepper,
              const TimeStepId& next_time_step_id) {
            return patch->receive_lts(
                Parallel::device_execution_space(), make_not_null(&lts_inbox),
                make_not_null(&lts_remote_inbox), time_stepper, time_step_id,
                next_time_step_id);
          },
          make_not_null(&box), db::get<::Tags::TimeStepper<TimeStepper>>(box),
          db::get<::Tags::Next<::Tags::TimeStepId>>(box));
      if (not received_lts) {
        return {Parallel::AlgorithmExecution::Retry, std::nullopt};
      }
    }
    if (remote_messages != remote_inbox.end()) {
      for (RemoteData& data : remote_messages->second) {
        receive_remote_data(Parallel::device_execution_space(),
                            static_cast<size_t>(array_index), std::move(data));
      }
      remote_inbox.erase(remote_messages);
    }
    db::mutate<PatchTag>(
        [&notices](const auto patch) {
          patch->receive(Parallel::device_execution_space(),
                         std::move(notices));
        },
        make_not_null(&box));
    if (device_messages != device_inbox.end()) {
      device_inbox.erase(device_messages);
    }
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Compute the time derivative of the current substep of all elements
 * of the patch and record it in the time stepper history (see
 * `Patch::compute_time_derivative`).
 *
 * \details The substep is completed by `UpdateVariables`. Dense output, which
 * needs the recorded history but not the update, goes in between, as on the
 * host.
 */
template <typename PatchTag>
struct ComputeTimeDerivative {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& cache,
      const int /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const Kokkos::Profiling::ScopedRegion region{
        "patches::ComputeTimeDerivative"};
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    mutate_with_state<PatchTag, history_tag<DbTagsList>>(
        make_not_null(&box),
        [&](const auto patch, const auto... state_and_history) {
          patch->compute_time_derivative(
              Parallel::device_execution_space(), state_and_history...,
              time_step_id,
              Parallel::get<::domain::Tags::FunctionsOfTime>(cache));
        });
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/// \brief Update the variables of all elements of the patch to the end of the
/// current substep (see `Patch::update_variables`), after
/// `ComputeTimeDerivative`.
template <typename PatchTag>
struct UpdateVariables {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const Kokkos::Profiling::ScopedRegion region{"patches::UpdateVariables"};
    const auto& time_stepper = db::get<::Tags::TimeStepper<TimeStepper>>(box);
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    const TimeStepId& next_time_step_id =
        db::get<::Tags::Next<::Tags::TimeStepId>>(box);
    const TimeDelta& time_step = db::get<::Tags::TimeStep>(box);
    mutate_with_state<PatchTag, history_tag<DbTagsList>>(
        make_not_null(&box),
        [&](const auto patch, const auto... state_and_history) {
          patch->update_variables(Parallel::device_execution_space(),
                                  state_and_history..., time_stepper,
                                  time_step_id, next_time_step_id, time_step);
        });
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Change the integration order of the time stepper history of the
 * patch with a variable-order time stepper, as `::ChangeTimeStepperOrder` does
 * for an element, after `UpdateVariables` and before `CleanHistory`.
 *
 * \details Only the `VariableOrderAlgorithm`s that don't need error estimates
 * (`GoalOrder`) are supported: the others choose the order of each element
 * from its estimates, but the elements of a patch share one history (and its
 * order) and one estimate.
 */
template <typename PatchTag>
struct ChangeTimeStepperOrder {
  using const_global_cache_tags = tmpl::list<::Tags::VariableOrderAlgorithm>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    if (db::get<::Tags::Next<::Tags::TimeStepId>>(box).substep() != 0) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    const auto order_variant =
        db::get<::Tags::TimeStepper<TimeStepper>>(box).order();
    const auto* const stepper_order =
        variants::get_if<TimeSteppers::Tags::VariableOrder>(&order_variant);
    if (stepper_order == nullptr) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    const auto& order_algorithm = db::get<::Tags::VariableOrderAlgorithm>(box);
    if (order_algorithm.required_estimates() !=
        StepperErrorTolerances::Estimates::None) {
      ERROR(
          "Patches support only the VariableOrderAlgorithms that don't need "
          "error estimates (GoalOrder).");
    }
    db::mutate<history_tag<DbTagsList>>(
        [&](const auto history) {
          // `choose_order` takes the histories of variables tags; the
          // bookkeeping of the device history is a `History<double>`
          struct Bookkeeping {
            using type = double;
          };
          const std::array<std::optional<StepperErrorEstimate>, 2> no_errors{};
          history->integration_order(
              std::clamp(order_algorithm.template choose_order<Bookkeeping>(
                             history->bookkeeping(), no_errors),
                         stepper_order->minimum, stepper_order->maximum));
        },
        make_not_null(&box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/// \brief Remove the entries of the time stepper history of the patch that
/// the time stepper no longer needs, as `::CleanHistory` does for an element,
/// after `UpdateVariables` (and `ChangeTimeStepperOrder`, since the new order
/// decides which entries are kept).
template <typename PatchTag>
struct CleanHistory {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    db::mutate<history_tag<DbTagsList>>(
        [](const auto history, const TimeStepper& time_stepper) {
          history->clean(time_stepper);
        },
        make_not_null(&box), db::get<::Tags::TimeStepper<TimeStepper>>(box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief At slab boundaries, report failures of the last substep of the patch
 * (see `Patch::check_last_step`).
 *
 * \details The patch checks each substep when it sends the boundary data of the
 * next one, so the last substep before a phase change, e.g. a checkpoint or
 * the end of the evolution, would go unchecked. Put this before
 * `PhaseControl::Actions::ExecutePhaseChange`. It waits for the device once
 * per slab.
 */
template <typename PatchTag>
struct CheckLastStepAtSlabBoundaries {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    if (db::get<::Tags::TimeStepId>(box).is_at_slab_boundary()) {
      db::get<PatchTag>(box).check_last_step(
          Parallel::device_execution_space());
    }
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};
}  // namespace evolution::patches::Actions
#endif  // SPECTRE_KOKKOS
