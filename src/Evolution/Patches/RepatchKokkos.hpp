// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/System/ParallelInfo.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
namespace Tags {
/// The inbox of a patch for the states of the elements that patches send it
/// when the patches are rebuilt (see `Actions::SendElementStates`), keyed by
/// the number of the rebuild (`Tags::NumberOfRepatches`)
template <size_t Dim>
struct ElementStatesInbox {
  using temporal_id = size_t;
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
      ss << pad << " Rebuild: " << temporal_id_of_data << "\n";
      for (const auto& message : messages) {
        ss << pad << "  From patch " << message.source_patch << ": "
           << message.elements.size() << " elements\n";
      }
    }
    return ss.str();
  }
};

/// The inbox of a patch for the elements that the troubled-cell indicator
/// marked in each patch before the patches are rebuilt (see
/// `Actions::SendTroubledElements`), keyed by the number of the rebuild
/// (`Tags::NumberOfRepatches`): the sending patch and its troubled elements
template <size_t Dim>
struct TroubledElementsInbox {
  using temporal_id = size_t;
  using stored_type = std::pair<size_t, std::vector<ElementId<Dim>>>;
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
    ss << pad << "TroubledElementsInbox:\n";
    for (const auto& [temporal_id_of_data, messages] : inbox) {
      ss << pad << " Rebuild: " << temporal_id_of_data << ", "
         << messages.size() << " patches\n";
    }
    return ss.str();
  }
};

/// The elements of all patches that the troubled-cell indicator marked
/// before the patches are rebuilt (see `Actions::ReceiveTroubledElements`)
template <size_t Dim>
struct TroubledElements : db::SimpleTag {
  using type = std::unordered_set<ElementId<Dim>>;
};

/// Whether rebuilding the patches moves elements between them (see
/// `Actions::ReceiveTroubledElements`); if not, the patches stay as they are
struct PatchesChange : db::SimpleTag {
  using type = bool;
};

/// How many times the patches have been through the rebuild (see
/// `Actions::FinishRepatch`), including the one before the evolution. Keys
/// the messages of the rebuild, since the time step isn't set before the
/// evolution.
struct NumberOfRepatches : db::SimpleTag {
  using type = size_t;
};

/// The wall time of each stage of rebuilding the patches, in seconds, printed
/// by `Actions::FinishRepatch`
struct RepatchTiming : db::SimpleTag {
  using type = std::vector<std::pair<std::string, double>>;
};
}  // namespace Tags

/// Add the wall time since `start` (see `sys::wall_time()`) of the stage
/// `name` of rebuilding the patches to `Tags::RepatchTiming`
template <typename DbTagsList>
void add_repatch_timing(const gsl::not_null<db::DataBox<DbTagsList>*> box,
                        std::string name, const double start) {
  db::mutate<Tags::RepatchTiming>(
      [&name, &start](const auto timing) {
        timing->emplace_back(std::move(name), sys::wall_time() - start);
      },
      box);
}

/// Whether the patches move elements between them in this rebuild: always
/// during the evolution, and before it (the first rebuild, which the default
/// phase order runs, see `Actions::FinishRepatch`) if
/// `Policy::repatch_initially()`
template <typename Policy, typename DbTagsList>
bool repatching(const db::DataBox<DbTagsList>& box) {
  return db::get<Tags::NumberOfRepatches>(box) > 0 or
         Policy::repatch_initially();
}

/// Whether two patch tables hold the same elements in each patch
template <size_t Dim>
bool same_elements(const PatchTable<Dim>& lhs, const PatchTable<Dim>& rhs) {
  if (lhs.number_of_patches() != rhs.number_of_patches()) {
    return false;
  }
  for (size_t patch = 0; patch < lhs.number_of_patches(); ++patch) {
    if (lhs.element_ids(patch) != rhs.element_ids(patch)) {
      return false;
    }
  }
  return true;
}

namespace Actions {
/*!
 * \brief Send the elements of the patch that the troubled-cell indicator
 * marks, `Policy::troubled_elements(box, cache, array_index)`, to all patches,
 * to be received by `ReceiveTroubledElements`, so that every patch can compute
 * the patch table after the patches are rebuilt.
 *
 * \details The `Policy` of rebuilding the patches also gives the table after
 * the rebuild (`Policy::next_table(box, cache, array_index)`, see
 * `ReceiveTroubledElements`) and whether the patches move elements before the
 * evolution (`Policy::repatch_initially()`, see `repatching()`). If they don't,
 * the actions of the rebuild do nothing.
 */
template <typename Policy>
struct SendTroubledElements {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    constexpr size_t dim = Metavariables::volume_dim;
    db::mutate<Tags::RepatchTiming>([](const auto timing) { timing->clear(); },
                                    make_not_null(&box));
    if (not repatching<Policy>(box)) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    const double start = sys::wall_time();
    const std::vector<ElementId<dim>> troubled =
        Policy::troubled_elements(box, cache, array_index);
    add_repatch_timing(make_not_null(&box), "TCI", start);
    auto& patch_proxy =
        Parallel::get_parallel_component<ParallelComponent>(cache);
    const size_t rebuild = db::get<Tags::NumberOfRepatches>(box);
    const size_t number_of_patches =
        db::get<Tags::CurrentPatchTable<dim>>(box).number_of_patches();
    for (size_t patch = 0; patch < number_of_patches; ++patch) {
      Parallel::receive_data<Tags::TroubledElementsInbox<dim>>(
          patch_proxy[static_cast<int>(patch)], rebuild,
          std::pair{static_cast<size_t>(array_index), troubled});
    }
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Wait for the troubled elements of all patches (see
 * `SendTroubledElements`), store them in `Tags::TroubledElements`, and compute
 * the patch table after the rebuild, `Policy::next_table(make_not_null(&box),
 * cache, array_index)` (which may keep its own state in the DataBox), in
 * `Tags::NextPatchTable`.
 *
 * \details Every patch computes the same table, which must have as many
 * patches as the `PatchArray` (the patches stay, elements move between them).
 * `Tags::PatchesChange` is whether any element moves; if not, the rest of the
 * rebuild does nothing (see `IfPatchesChange`).
 */
template <size_t Dim, typename Policy>
struct ReceiveTroubledElements {
  using inbox_tags = tmpl::list<Tags::TroubledElementsInbox<Dim>>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box, tuples::TaggedTuple<InboxTags...>& inboxes,
      const Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    if (not repatching<Policy>(box)) {
      db::mutate<Tags::PatchesChange>(
          [](const gsl::not_null<bool*> change) { *change = false; },
          make_not_null(&box));
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    auto& inbox = tuples::get<Tags::TroubledElementsInbox<Dim>>(inboxes);
    const auto messages = inbox.find(db::get<Tags::NumberOfRepatches>(box));
    const auto& table = db::get<Tags::CurrentPatchTable<Dim>>(box);
    if (messages == inbox.end() or
        messages->second.size() < table.number_of_patches()) {
      return {Parallel::AlgorithmExecution::Retry, std::nullopt};
    }
    db::mutate<Tags::TroubledElements<Dim>>(
        [&messages](const auto troubled) {
          troubled->clear();
          for (const auto& [patch, elements] : messages->second) {
            troubled->insert(elements.begin(), elements.end());
          }
        },
        make_not_null(&box));
    inbox.erase(messages);
    const double start = sys::wall_time();
    auto next_table =
        Policy::next_table(make_not_null(&box), cache, array_index);
    if (next_table.number_of_patches() != table.number_of_patches()) {
      ERROR("Rebuilding the patches would change their number from "
            << table.number_of_patches() << " to "
            << next_table.number_of_patches()
            << ", which isn't supported (the patches stay, only elements "
               "move between them).");
    }
    const bool change = not same_elements(next_table, table);
    db::mutate<Tags::NextPatchTable<Dim>, Tags::PatchesChange>(
        [&next_table, &change](const auto next_table_ptr,
                               const gsl::not_null<bool*> change_ptr) {
          *next_table_ptr = std::move(next_table);
          *change_ptr = change;
        },
        make_not_null(&box));
    add_repatch_timing(make_not_null(&box), "table", start);
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/// Run `Action` (an iterable action without inboxes) if the rebuild of the
/// patches moves elements between them (`Tags::PatchesChange`), e.g. to
/// deregister and register their elements with the observers
template <typename Action>
struct IfPatchesChange {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& inboxes,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      const ActionList meta, const ParallelComponent* const component) {
    if (not db::get<Tags::PatchesChange>(box)) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    const double start = sys::wall_time();
    auto result =
        Action::apply(box, inboxes, cache, array_index, meta, component);
    add_repatch_timing(make_not_null(&box), "observers", start);
    return result;
  }
};

/*!
 * \brief The end of rebuilding the patches: print the wall time of its
 * stages on this patch (`Tags::RepatchTiming`), and count the rebuild
 * (`Tags::NumberOfRepatches`; the default phase order runs one before the
 * evolution, see `repatching()`).
 */
template <typename Policy>
struct FinishRepatch {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int array_index, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    if (repatching<Policy>(box)) {
      std::stringstream timing{};
      for (const auto& [stage, seconds] : db::get<Tags::RepatchTiming>(box)) {
        timing << ", " << stage << " " << seconds << " s";
      }
      Parallel::printf(
          "Repatch timing of patch %d (%s)%s\n", array_index,
          db::get<Tags::PatchesChange>(box) ? "rebuilt" : "unchanged",
          timing.str());
    }
    db::mutate<Tags::NumberOfRepatches>(
        [](const gsl::not_null<size_t*> number) { ++(*number); },
        make_not_null(&box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Send the states of the patch's elements (their batched state and
 * time stepper history, see `export_element_states()`) to the patches that
 * hold them after the patches are rebuilt (`Tags::NextPatchTable`, see
 * `ReceiveTroubledElements`), to be received by `ReceiveElementStates`.
 *
 * \details The states go through the host and messages. Does nothing if no
 * element moves (`Tags::PatchesChange`).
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
    if (not db::get<Tags::PatchesChange>(box)) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    constexpr size_t dim = Metavariables::volume_dim;
    const auto patch = static_cast<size_t>(array_index);
    const auto& table = db::get<Tags::CurrentPatchTable<dim>>(box);
    const auto& new_table = db::get<Tags::NextPatchTable<dim>>(box);
    const double start = sys::wall_time();
    // The state is copied to the host after the work on the device
    Parallel::device_execution_space().fence();
    auto states = with_state<PatchTag>(box, [&](const auto&... state) {
      return export_element_states<dim>(table.element_ids(patch),
                                        db::get<history_tag<DbTagsList>>(box),
                                        state...);
    });
    std::map<size_t, ElementStates<dim>> messages{};
    for (auto& state : states) {
      const auto location = new_table.location(state.id);
      if (not location.has_value()) {
        ERROR("The element " << state.id
                             << " isn't in a patch after the rebuild");
      }
      auto& message = messages[location->patch];
      message.elements.push_back(std::move(state));
    }
    auto& patch_proxy =
        Parallel::get_parallel_component<ParallelComponent>(cache);
    const size_t rebuild = db::get<Tags::NumberOfRepatches>(box);
    for (auto& [destination, message] : messages) {
      message.source_patch = patch;
      message.history_bookkeeping =
          db::get<history_tag<DbTagsList>>(box).bookkeeping();
      Parallel::receive_data<Tags::ElementStatesInbox<dim>>(
          patch_proxy[static_cast<int>(destination)], rebuild,
          std::move(message));
    }
    add_repatch_timing(make_not_null(&box), "export", start);
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Wait for the states of the patch's elements from the patches that
 * held them (see `SendElementStates`), then rebuild the patch from them with
 * `Rebuild::apply(box, cache, array_index, received)`.
 *
 * \details `Rebuild` builds the patch of the system with the
 * `Tags::NextPatchTable`, fills its state and history with
 * `import_element_states()` (converting the elements that change between DG
 * and FD) and makes the next table the `Tags::CurrentPatchTable`. Does
 * nothing if no element moves (`Tags::PatchesChange`).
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
    if (not db::get<Tags::PatchesChange>(box)) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    const auto patch = static_cast<size_t>(array_index);
    const auto& table = db::get<Tags::CurrentPatchTable<Dim>>(box);
    const auto& new_table = db::get<Tags::NextPatchTable<Dim>>(box);
    std::set<size_t> sources{};
    for (const auto& id : new_table.element_ids(patch)) {
      sources.insert(table.location(id)->patch);
    }
    auto& inbox = tuples::get<Tags::ElementStatesInbox<Dim>>(inboxes);
    const auto messages = inbox.find(db::get<Tags::NumberOfRepatches>(box));
    // A patch without elements after the rebuild gets no messages
    if (sources.empty()) {
      Rebuild::apply(box, cache, array_index,
                     std::vector<ElementStates<Dim>>{});
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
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
