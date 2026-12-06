// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
namespace Tags {
/// The inbox of a patch for the states of the elements that patches send it
/// when the patches are rebuilt (see `Actions::SendElementStates`), keyed by
/// `TimeStepId`
template <size_t Dim>
struct ElementStatesInbox {
  using temporal_id = TimeStepId;
  using stored_type = ElementStates<Dim>;
  using type = std::map<temporal_id, std::vector<stored_type>>;

  static bool insert_into_inbox(const gsl::not_null<type*> inbox,
                                const temporal_id& temporal_id_of_data,
                                stored_type&& data) {
    (*inbox)[temporal_id_of_data].push_back(std::move(data));
    return true;
  }

  static std::string output_inbox(const type& inbox,
                                  const size_t padding_size) {
    std::stringstream ss{};
    const std::string pad(padding_size, ' ');
    ss << pad << "ElementStatesInbox:\n";
    for (const auto& [temporal_id_of_data, messages] : inbox) {
      ss << pad << " Temporal id: " << temporal_id_of_data << "\n";
      for (const auto& message : messages) {
        ss << pad << "  From patch " << message.source_patch << ": "
           << message.elements.size() << " elements\n";
      }
    }
    return ss.str();
  }
};
}  // namespace Tags

namespace Actions {
/*!
 * \brief Send the states of the patch's elements (their batched state and
 * time stepper history, see `export_element_states()`) to the patches that
 * hold them after the patches are rebuilt, to be received by
 * `ReceiveElementStates`.
 *
 * \details For now the patches are rebuilt with the same patch table, so each
 * patch sends its elements to itself. The states go through the host and
 * messages, as they will when the table changes.
 */
template <typename PatchTag>
struct SendElementStates {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    constexpr size_t dim = Metavariables::volume_dim;
    const auto patch = static_cast<size_t>(array_index);
    const auto& table = db::get<typename Metavariables::patch_table_tag>(box);
    // The table after the rebuild: the same for now
    const auto& new_table = table;
    // The state is copied to the host after the work on the device
    Parallel::device_execution_space().fence();
    auto states = with_state<PatchTag>(box, [&](const auto&... state) {
      return export_element_states<dim>(table.element_ids(patch),
                                        db::get<history_tag<DbTagsList>>(box),
                                        state...);
    });
    std::map<size_t, ElementStates<dim>> messages{};
    for (auto& state : states) {
      const size_t destination = new_table.location(state.id).patch;
      if (const auto on_other_grid = states_on_other_grid.find(state.id);
          on_other_grid != states_on_other_grid.end()) {
        state.state = std::move(on_other_grid->second);
        state.state_on_other_grid = true;
      }
      const size_t bytes = number_of_bytes(state);
      auto& to_destination = messages[location->patch];
      auto& message_bytes = last_message_bytes[location->patch];
      if (to_destination.empty() or
          (location->patch != patch and message_bytes + bytes > max_bytes and
           not to_destination.back().elements.empty())) {
        auto& message = to_destination.emplace_back();
        message.source_patch = patch;
        message.next_table_hash = next_table_hash;
        message.history_bookkeeping = bookkeeping;
        message_bytes = 0;
      }
      to_destination.back().elements.push_back(std::move(state));
      message_bytes += bytes;
    }
    auto& patch_proxy =
        Parallel::get_parallel_component<ParallelComponent>(cache);
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    for (auto& [destination, message] : messages) {
      message.source_patch = patch;
      message.history_bookkeeping =
          db::get<history_tag<DbTagsList>>(box).bookkeeping();
      Parallel::receive_data<Tags::ElementStatesInbox<dim>>(
          patch_proxy[static_cast<int>(destination)], time_step_id,
          std::move(message));
    }
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Wait for the states of the patch's elements from the patches that
 * held them (see `SendElementStates`), then rebuild the patch from them with
 * `Rebuild::apply(box, cache, array_index, received)`.
 *
 * \details `Rebuild` builds the patch of the system anew and fills its state
 * and history with `import_element_states()`.
 */
template <size_t Dim, typename PatchTag, typename Rebuild>
struct ReceiveElementStates {
  using inbox_tags = tmpl::list<Tags::ElementStatesInbox<Dim>>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box, tuples::TaggedTuple<InboxTags...>& inboxes,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    const auto patch = static_cast<size_t>(array_index);
    const auto& table = db::get<typename Metavariables::patch_table_tag>(box);
    // The table after the rebuild: the same for now
    const auto& new_table = table;
    std::set<size_t> sources{};
    for (const auto& id : new_table.element_ids(patch)) {
      sources.insert(table.location(id)->patch);
    }
    auto& inbox = tuples::get<Tags::ElementStatesInbox<Dim>>(inboxes);
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    const auto messages = inbox.find(time_step_id);
    if (messages == inbox.end() or messages->second.size() < sources.size()) {
      return {Parallel::AlgorithmExecution::Retry, std::nullopt};
    }
    if (messages->second.size() > sources.size()) {
      ERROR("Patch " << patch << " received the element states of "
                     << messages->second.size() << " patches instead of "
                     << sources.size());
    }
    Rebuild::apply(box, cache, array_index, std::move(messages->second));
    inbox.erase(messages);
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};
}  // namespace Actions
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
