// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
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
#include "Time/LtsMode.hpp"
#include "Time/Tags/LtsMode.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/System/ParallelInfo.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif  // KOKKOS_ENABLE_CUDA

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
/// (`Tags::NumberOfRepatches`): the sending patch, its troubled elements, and
/// whether it keeps states on the grid of the other method
/// (`Tags::StatesOnOtherGrid`)
template <size_t Dim>
struct TroubledElementsInbox {
  using temporal_id = size_t;
  using stored_type = std::tuple<size_t, std::vector<ElementId<Dim>>, bool>;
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

/// Whether the patches have evaluated the troubled-cell indicator and computed
/// the table after the rebuild (`Actions::ReceiveTroubledElements`), but not
/// rebuilt yet (`Actions::FinishRepatch`)
struct RepatchPending : db::SimpleTag {
  using type = bool;
};

/// How many times the patches have been through the rebuild (see
/// `Actions::FinishRepatch`), including the one before the evolution. Keys
/// the messages of the rebuild, since the time step isn't set before the
/// evolution.
struct NumberOfRepatches : db::SimpleTag {
  using type = size_t;
};

/// The states of the elements that a patch keeps when the patches are rebuilt
/// (see `Actions::SendElementStates`), which it doesn't send to itself
template <size_t Dim>
struct OwnElementStates : db::SimpleTag {
  using type = std::vector<ElementStates<Dim>>;
};

/// For elements of the patch, their state (the batches, see
/// `ElementState::state`) on the grid of the other method (DG or FD), which
/// the patch sends instead of its state at the next rebuild (see
/// `Actions::SendElementStates`), e.g. the initial data on the FD grid of
/// elements that start on DG, whose state on the DG grid only holds their
/// place until then. If a patch keeps any, the patches are rebuilt even if no
/// element moves (see `Actions::ReceiveTroubledElements`). Cleared at every
/// rebuild.
template <size_t Dim>
struct StatesOnOtherGrid : db::SimpleTag {
  using type =
      std::unordered_map<ElementId<Dim>, std::vector<std::vector<double>>>;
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

/// The free and total memory in bytes of the GPU of this thread, or
/// `std::nullopt` without a GPU (e.g. with the Serial backend)
inline std::optional<std::pair<size_t, size_t>> device_memory_info() {
#ifdef KOKKOS_ENABLE_CUDA
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    return std::nullopt;
  }
  return std::pair{free_bytes, total_bytes};
#else
  return std::nullopt;
#endif  // KOKKOS_ENABLE_CUDA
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

/// The largest number of bytes of element states in a message between patches
/// (see `Actions::SendElementStates`): 1 GiB, or the environment variable
/// `SPECTRE_REPATCH_MAX_MESSAGE_BYTES` (for tests). Charm++ messages must be
/// smaller than 2 GB: the generated code sizes them with an `int`.
inline size_t max_message_bytes() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const text = std::getenv("SPECTRE_REPATCH_MAX_MESSAGE_BYTES");
  return text == nullptr
             ? size_t{1} << 30
             : static_cast<size_t>(std::strtoull(text, nullptr, 10));
}

/// A hash of the elements of each patch in a patch table, to check that all
/// patches computed the same table
template <size_t Dim>
size_t elements_hash(const PatchTable<Dim>& table) {
  size_t result = table.number_of_patches();
  for (size_t patch = 0; patch < table.number_of_patches(); ++patch) {
    for (const auto& id : table.element_ids(patch)) {
      result = result * 1000003 ^ (std::hash<ElementId<Dim>>{}(id) + patch);
    }
  }
  return result;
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
 * the patch table after the patches are rebuilt. Patch 0 prints the memory of
 * its GPU (see `device_memory_info()`) before the rebuild.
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
    if (db::get<Tags::RepatchPending>(box)) {
      ERROR("Patch " << array_index
                     << " evaluates the troubled-cell indicator to rebuild the "
                        "patches again before they were rebuilt: the phase "
                        "changes must visit EvaluateAmrCriteria and then "
                        "AdjustDomain.");
    }
    db::mutate<Tags::RepatchPending>(
        [](const gsl::not_null<bool*> pending) { *pending = true; },
        make_not_null(&box));
    // The memory of the layout since the last rebuild, after its patches
    // stepped (or set up their initial data)
    if (const auto memory = device_memory_info();
        array_index == 0 and memory.has_value()) {
      constexpr double gib = 1024.0 * 1024.0 * 1024.0;
      Parallel::printf(
          "Device memory before repatch %zu: %.2f GiB used, %.2f GiB free of "
          "%.2f GiB\n",
          db::get<Tags::NumberOfRepatches>(box),
          static_cast<double>(memory->second - memory->first) / gib,
          static_cast<double>(memory->first) / gib,
          static_cast<double>(memory->second) / gib);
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
    const bool keeps_states_on_other_grid =
        not db::get<Tags::StatesOnOtherGrid<dim>>(box).empty();
    for (size_t patch = 0; patch < number_of_patches; ++patch) {
      Parallel::receive_data<Tags::TroubledElementsInbox<dim>>(
          patch_proxy[static_cast<int>(patch)], rebuild,
          std::tuple{static_cast<size_t>(array_index), troubled,
                     keeps_states_on_other_grid});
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
 * patches as the `PatchElementArray` (the patches stay, elements move between
 * them). `Tags::PatchesChange` is whether any element moves (or a patch keeps
 * states on the grid of the other method, `Tags::StatesOnOtherGrid`); if not,
 * the rest of the rebuild does nothing (see `IfPatchesChange`).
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
    // Rebuilt patches would lose the histories of the boundary data of their
    // faces with neighbors of other equal-rate regions
    if constexpr (db::tag_is_retrievable_v<::Tags::LtsMode,
                                           db::DataBox<DbTagsList>>) {
      if (db::get<::Tags::LtsMode>(box) != LtsMode::Off) {
        ERROR("Repatching doesn't support local time stepping.");
      }
    }
    auto& inbox = tuples::get<Tags::TroubledElementsInbox<Dim>>(inboxes);
    const auto messages = inbox.find(db::get<Tags::NumberOfRepatches>(box));
    const auto& table = db::get<Tags::CurrentPatchTable<Dim>>(box);
    if (messages == inbox.end() or
        messages->second.size() < table.number_of_patches()) {
      return {Parallel::AlgorithmExecution::Retry, std::nullopt};
    }
    bool states_on_other_grid = false;
    db::mutate<Tags::TroubledElements<Dim>>(
        [&messages, &states_on_other_grid](const auto troubled) {
          troubled->clear();
          for (const auto& [patch, elements, keeps_states_on_other_grid] :
               messages->second) {
            troubled->insert(elements.begin(), elements.end());
            states_on_other_grid =
                states_on_other_grid or keeps_states_on_other_grid;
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
    const bool change =
        states_on_other_grid or not same_elements(next_table, table);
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
 * stages on this patch (`Tags::RepatchTiming`), drop the states on the grid of
 * the other method that the patch kept for it (`Tags::StatesOnOtherGrid`), and
 * count the rebuild (`Tags::NumberOfRepatches`; the default phase order runs
 * one before the evolution, see `repatching()`).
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
      if (not db::get<Tags::RepatchPending>(box)) {
        ERROR("Patch " << array_index
                       << " finishes rebuilding the patches without having "
                          "evaluated the troubled-cell indicator: the phase "
                          "changes must visit EvaluateAmrCriteria and then "
                          "AdjustDomain.");
      }
      db::mutate<Tags::RepatchPending>(
          [](const gsl::not_null<bool*> pending) { *pending = false; },
          make_not_null(&box));
      std::stringstream timing{};
      for (const auto& [stage, seconds] : db::get<Tags::RepatchTiming>(box)) {
        timing << ", " << stage << " " << seconds << " s";
      }
      Parallel::printf(
          "Repatch timing of patch %d (%s)%s\n", array_index,
          db::get<Tags::PatchesChange>(box) ? "rebuilt" : "unchanged",
          timing.str());
    }
    db::mutate<Tags::StatesOnOtherGrid<Metavariables::volume_dim>,
               Tags::NumberOfRepatches>(
        [](const auto states_on_other_grid,
           const gsl::not_null<size_t*> number) {
          states_on_other_grid->clear();
          ++(*number);
        },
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
 * \details The states go through the host. An element whose state the patch
 * kept on the grid of the other method (`Tags::StatesOnOtherGrid`) goes with
 * that state (see `ElementState::state_on_other_grid`). The patch keeps the
 * states of the
 * elements that stay in it (`Tags::OwnElementStates`) instead of sending them
 * to itself, and sends the others to each patch in messages of at most
 * `max_message_bytes()` (Charm++ messages must be smaller than 2 GB, and a
 * message to a local array member may still be packed, see
 * `Parallel::detail::max_inline_entry_methods_reached()`). Does nothing if no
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
    const auto& bookkeeping =
        db::get<history_tag<DbTagsList>>(box).bookkeeping();
    typename Tags::StatesOnOtherGrid<dim>::type states_on_other_grid{};
    db::mutate<Tags::StatesOnOtherGrid<dim>>(
        [&states_on_other_grid](const auto kept) {
          states_on_other_grid = std::move(*kept);
          kept->clear();
        },
        make_not_null(&box));
    const size_t next_table_hash = elements_hash(new_table);
    // The messages to each patch, each with at most `max_bytes` of states
    const size_t max_bytes = max_message_bytes();
    std::map<size_t, std::vector<ElementStates<dim>>> messages{};
    std::map<size_t, size_t> last_message_bytes{};
    for (auto& state : states) {
      const size_t destination = new_table.location(state.id).patch;
      if (const auto on_other_grid = states_on_other_grid.find(state.id);
          on_other_grid != states_on_other_grid.end()) {
        state.state = std::move(on_other_grid->second);
        state.state_on_other_grid = true;
      }
      const size_t bytes = number_of_bytes(state);
      auto& to_destination = messages[destination];
      auto& message_bytes = last_message_bytes[destination];
      if (to_destination.empty() or
          (destination != patch and message_bytes + bytes > max_bytes and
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
    const size_t rebuild = db::get<Tags::NumberOfRepatches>(box);
    for (auto& [destination, to_destination] : messages) {
      for (auto& message : to_destination) {
        message.number_of_messages = to_destination.size();
      }
      if (destination == patch) {
        db::mutate<Tags::OwnElementStates<dim>>(
            [&to_destination](const auto own) {
              *own = std::move(to_destination);
            },
            make_not_null(&box));
        continue;
      }
      for (auto& message : to_destination) {
        Parallel::receive_data<Tags::ElementStatesInbox<dim>>(
            patch_proxy[static_cast<int>(destination)], rebuild,
            std::move(message));
      }
    }
    add_repatch_timing(make_not_null(&box), "export", start);
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Wait for the states of the patch's elements from the patches that
 * held them (see `SendElementStates`), then rebuild the patch from them and
 * the states it kept (`Tags::OwnElementStates`) with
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
    // The other patches that send states to this one
    std::set<size_t> sources{};
    for (const auto& id : new_table.element_ids(patch)) {
      const size_t source = table.location(id).patch;
      if (source != patch) {
        sources.insert(source);
      }
    }
    auto& inbox = tuples::get<Tags::ElementStatesInbox<Dim>>(inboxes);
    const auto messages = inbox.find(db::get<Tags::NumberOfRepatches>(box));
    if (not sources.empty()) {
      if (messages == inbox.end()) {
        return {Parallel::AlgorithmExecution::Retry, std::nullopt};
      }
      // The messages received from each source, and how many it sends
      std::map<size_t, std::pair<size_t, size_t>> received_from{};
      const size_t next_table_hash = elements_hash(new_table);
      for (const auto& message : messages->second) {
        if (message.next_table_hash != next_table_hash) {
          ERROR("Patch " << message.source_patch << " computed a different "
                         << "patch table after the rebuild than patch " << patch
                         << ". All patches must compute the same table, e.g. "
                            "with the same environment variables.");
        }
        if (not sources.contains(message.source_patch)) {
          ERROR("Patch " << patch << " received element states from patch "
                         << message.source_patch
                         << ", which holds none of its elements");
        }
        auto& [received, expected] = received_from[message.source_patch];
        ++received;
        expected = message.number_of_messages;
      }
      for (const size_t source : sources) {
        const auto it = received_from.find(source);
        if (it == received_from.end() or it->second.first < it->second.second) {
          return {Parallel::AlgorithmExecution::Retry, std::nullopt};
        }
        if (it->second.first > it->second.second) {
          ERROR("Patch " << patch << " received " << it->second.first
                         << " messages of element states from patch " << source
                         << " instead of " << it->second.second);
        }
      }
    }
    std::vector<ElementStates<Dim>> received{};
    db::mutate<Tags::OwnElementStates<Dim>>(
        [&received](const auto own) {
          received = std::move(*own);
          own->clear();
        },
        make_not_null(&box));
    if (messages != inbox.end()) {
      for (auto& message : messages->second) {
        received.push_back(std::move(message));
      }
      inbox.erase(messages);
    }
    Rebuild::apply(box, cache, array_index, std::move(received));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};
}  // namespace Actions
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
