// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/OutgoingBoundaryData.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Parallel/Local.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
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
 * \brief Send the boundary data of the patch's elements to their neighbors in
 * other patches.
 *
 * The data is sent with the current `TimeStepId`, as elements send it. The
 * patch gets the current and next `TimeStepId` and the functions of time,
 * since DG patches compute the volume terms of the substep before sending.
 *
 * The messages are serialized on the idle PEs of the node
 * (`Parallel::parallel_for_on_node`), since a patch sends the data of many
 * elements. Messages to receivers on the PE that serializes them are sent
 * after the others, from the patch's PE, so that no receiver runs its actions
 * inside the loop.
 *
 * The patches that read data of the patch in device memory get a notice of
 * it (`Tags::DeviceDataInbox`), or the data itself if they are remote
 * (`Tags::RemoteDataInbox`, see `evolution::patches::RemoteOutboxes`).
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
    constexpr size_t dim = Metavariables::volume_dim;
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    const TimeStepId& next_time_step_id =
        db::get<::Tags::Next<::Tags::TimeStepId>>(box);
    const size_t integration_order =
        db::get<history_tag<DbTagsList>>(box).integration_order();
    const auto& functions_of_time =
        Parallel::get<::domain::Tags::FunctionsOfTime>(cache);
    auto outgoing = with_state<PatchTag>(box, [&](const auto&... state) {
      return db::mutate<PatchTag>(
          [&](const auto patch) {
            return patch->prepare_send(
                Parallel::device_execution_space(), state..., time_step_id,
                next_time_step_id, integration_order, functions_of_time);
          },
          make_not_null(&box));
    });
    const auto& patch_table = current_patch_table<Metavariables>(box);
    auto& patch_proxy =
        Parallel::get_parallel_component<ParallelComponent>(cache);
    const Kokkos::Profiling::ScopedRegion region{
        "patches::SendBoundaryData::send"};
    const auto receiver_proxy = [&](const OutgoingBoundaryData<dim>& message) {
      return patch_proxy[static_cast<int>(
          patch_table.location(message.receiver).patch)];
    };
    const auto send = [&](OutgoingBoundaryData<dim>& message) {
      Parallel::receive_data<Tags::BoundaryDataInbox<dim>>(
          receiver_proxy(message), time_step_id,
          std::tuple{message.receiver, message.sender,
                     std::move(message.data)});
    };
    // The messages are serialized for their receivers on the idle PEs of the
    // node. A receiver on the PE that sends would receive the message inline
    // (`receive_data` is an [inline] entry method) and run its actions there,
    // inside the loop, so those messages are sent after the loop.
    std::mutex mutex{};
    std::vector<size_t> to_local_receivers{};
    Parallel::parallel_for_on_node(outgoing.size(), [&](const size_t m) {
      OutgoingBoundaryData<dim>& message = outgoing[m];
      if (Parallel::local(receiver_proxy(message)) != nullptr) {
        const std::scoped_lock lock{mutex};
        to_local_receivers.push_back(m);
      } else {
        send(message);
      }
    });
    for (const size_t m : to_local_receivers) {
      send(outgoing[m]);
    }
    // The patches that read the data of their faces with this patch's
    // elements from device memory, and the remote patches that read it from
    // messages
    const auto patch_index = static_cast<size_t>(array_index);
    const auto& patch = db::get<PatchTag>(box);
    for (const size_t neighbor : patch.device_neighbor_patches()) {
      if (not is_remote(neighbor, patch_index)) {
        Parallel::receive_data<Tags::DeviceDataInbox>(
            patch_proxy[static_cast<int>(neighbor)], time_step_id,
            std::pair{patch_index, patch.device_data_buffer()});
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
 * \brief Wait for the boundary data of the current substep from the
 * neighbors outside the patch and pass it to the patch (`Patch::receive`).
 *
 * \details The data of remote patches is copied to the patch's copies of
 * their outboxes in device memory (`evolution::patches::receive_remote_data`)
 * and passed to the patch as notices, as from the patches of the process.
 */
template <size_t Dim, typename PatchTag>
struct ReceiveBoundaryData {
  using inbox_tags = tmpl::list<Tags::BoundaryDataInbox<Dim>,
                                Tags::DeviceDataInbox, Tags::RemoteDataInbox>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box, tuples::TaggedTuple<InboxTags...>& inboxes,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int array_index, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    auto& inbox = tuples::get<Tags::BoundaryDataInbox<Dim>>(inboxes);
    auto& device_inbox = tuples::get<Tags::DeviceDataInbox>(inboxes);
    auto& remote_inbox = tuples::get<Tags::RemoteDataInbox>(inboxes);
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    const auto messages = inbox.find(time_step_id);
    const auto device_messages = device_inbox.find(time_step_id);
    const auto remote_messages = remote_inbox.find(time_step_id);
    typename Tags::BoundaryDataInbox<Dim>::messages_type no_messages{};
    Tags::DeviceDataInbox::messages_type device_received{};
    auto& received = messages == inbox.end() ? no_messages : messages->second;
    if (device_messages != device_inbox.end()) {
      device_received = device_messages->second;
    }
    // The data of remote patches counts as their notices
    if (remote_messages != remote_inbox.end()) {
      for (const RemoteData& data : remote_messages->second) {
        device_received.emplace_back(data.writer, 0);
      }
    }
    if (not db::get<PatchTag>(box).received_all(received, device_received)) {
      return {Parallel::AlgorithmExecution::Retry, std::nullopt};
    }
    if (remote_messages != remote_inbox.end()) {
      for (RemoteData& data : remote_messages->second) {
        receive_remote_data(Parallel::device_execution_space(),
                            static_cast<size_t>(array_index), std::move(data));
      }
      remote_inbox.erase(remote_messages);
    }
    db::mutate<PatchTag>(
        [&received, &device_received](const auto patch) {
          // The patch may take the data out of the messages, which are erased
          patch->receive(Parallel::device_execution_space(),
                         std::move(received), std::move(device_received));
        },
        make_not_null(&box));
    if (messages != inbox.end()) {
      inbox.erase(messages);
    }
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
