// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <iterator>
#include <pup.h>
#include <pup_stl.h>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/History.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
/*!
 * \brief The state of an element of a patch on the host, to move it to
 * another patch (see `export_element_states()`).
 *
 * \details `state` holds the data of each batch of the state of the patch
 * (e.g. the evolved and primitive variables), each in the layout of a
 * `Variables` (by component, then grid point), and `history` the data of the
 * element in each slot of the time stepper history of the patch.
 * `state_on_other_grid` is whether the `state` is on the grid of the other
 * method (DG or FD) than that of the patch that sends the element, e.g. the
 * initial data on the FD grid that an element starting on DG keeps (see
 * `Tags::StatesOnOtherGrid`); the `history` is always on the grid of the
 * sending patch.
 */
template <size_t Dim>
struct ElementState {
  ElementId<Dim> id{};
  std::vector<std::vector<double>> state{};
  std::vector<std::vector<double>> history{};
  bool state_on_other_grid = false;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) {
    p | id;
    p | state;
    p | history;
    p | state_on_other_grid;
  }
};

/// The states of (some of) the elements that a patch (`source_patch`) sends to
/// another, with the bookkeeping of their time stepper history, which the
/// elements of a patch share. A patch may send them in `number_of_messages`
/// messages, since a Charm++ message must be smaller than 2 GB.
/// `next_table_hash` identifies the patch table after the patches are rebuilt
/// that the source patch computed, which all patches must compute the same.
template <size_t Dim>
struct ElementStates {
  size_t source_patch = 0;
  size_t number_of_messages = 1;
  size_t next_table_hash = 0;
  TimeSteppers::History<double> history_bookkeeping{};
  std::vector<ElementState<Dim>> elements{};

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) {
    p | source_patch;
    p | number_of_messages;
    p | next_table_hash;
    p | history_bookkeeping;
    p | elements;
  }
};

/// The number of bytes of the data of an element state (see `ElementState`)
template <size_t Dim>
size_t number_of_bytes(const ElementState<Dim>& state) {
  size_t result = 0;
  for (const auto& data : state.state) {
    result += data.size() * sizeof(double);
  }
  for (const auto& data : state.history) {
    result += data.size() * sizeof(double);
  }
  return result;
}

/// The states of the elements `ids` of a patch, in slot order, from the
/// batches of its state, without the time stepper history (see
/// `export_element_states()`). Copies the data to the host, so it waits for
/// the device.
template <size_t Dim, typename... Batches>
std::vector<ElementState<Dim>> export_element_batches(
    const std::vector<ElementId<Dim>>& ids, const Batches&... state) {
  std::vector<ElementState<Dim>> result(ids.size());
  for (size_t slot = 0; slot < ids.size(); ++slot) {
    result[slot].id = ids[slot];
  }
  const auto export_batch = [&ids, &result](const auto& batch) {
    if (batch.number_of_elements() != ids.size()) {
      ERROR("A batch of the state has " << batch.number_of_elements()
                                        << " elements instead of "
                                        << ids.size());
    }
    const auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, batch.view());
    const size_t size = host.extent(0) * host.extent(1);
    const gsl::span<const double> data{host.data(), host.size()};
    for (size_t slot = 0; slot < ids.size(); ++slot) {
      const auto element = data.subspan(slot * size, size);
      result[slot].state.emplace_back(element.begin(), element.end());
    }
  };
  (export_batch(state), ...);
  return result;
}

/// The states of the elements `ids` of a patch, in slot order, from the
/// batches of its state and its time stepper history. Copies the data to the
/// host, so it waits for the device.
template <size_t Dim, typename... Batches>
std::vector<ElementState<Dim>> export_element_states(
    const std::vector<ElementId<Dim>>& ids,
    const TimeSteppers::DeviceHistory<>& history, const Batches&... state) {
  std::vector<ElementState<Dim>> result =
      export_element_batches<Dim>(ids, state...);
  const auto host_slots = history.host_slots();
  const size_t values = history.number_of_values();
  for (const auto& host_slot : host_slots) {
    for (size_t slot = 0; slot < ids.size(); ++slot) {
      const auto begin = std::next(host_slot.begin(),
                                   static_cast<std::ptrdiff_t>(slot * values));
      result[slot].history.emplace_back(
          begin, std::next(begin, static_cast<std::ptrdiff_t>(values)));
    }
  }
  return result;
}

/*!
 * \brief Fill the batches of the state and the time stepper history of a
 * patch whose elements are `ids` (in slot order) with the element states
 * `received` from other patches (see `export_element_states()`), in `exec`.
 *
 * \details The batches and the history are allocated anew, with
 * `number_of_grid_points` grid points per element. All elements must have the
 * same history bookkeeping, as with global time stepping, which a patch
 * without elements takes from its previous `history`, and the data of each
 * must have the size of the batches of this patch, i.e. the elements must
 * have the same grid as here. The time stepper history holds the derivatives
 * of the first batch of the state.
 */
template <size_t Dim, typename FirstBatch, typename... Batches>
void import_element_states(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<ElementId<Dim>>& ids,
    const std::vector<ElementStates<Dim>>& received,
    const size_t number_of_grid_points,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const gsl::not_null<FirstBatch*> first_state,
    const gsl::not_null<Batches*>... state) {
  std::unordered_map<ElementId<Dim>, const ElementState<Dim>*> states{};
  const TimeSteppers::History<double>* bookkeeping = nullptr;
  for (const auto& message : received) {
    if (bookkeeping == nullptr) {
      bookkeeping = &message.history_bookkeeping;
    } else if (not(message.history_bookkeeping == *bookkeeping)) {
      ERROR("The elements from patch "
            << message.source_patch
            << " have a different time stepper history bookkeeping than "
               "those from patch "
            << received.front().source_patch);
    }
    for (const auto& element : message.elements) {
      states.emplace(element.id, &element);
    }
  }
  std::vector<const ElementState<Dim>*> ordered(ids.size());
  for (size_t slot = 0; slot < ids.size(); ++slot) {
    const auto it = states.find(ids[slot]);
    if (it == states.end()) {
      ERROR("No state was received for the element " << ids[slot]);
    }
    ordered[slot] = it->second;
  }
  if (states.size() != ids.size()) {
    ERROR("Received the states of " << states.size() << " elements instead of "
                                    << ids.size());
  }
  const size_t values =
      number_of_grid_points * FirstBatch::number_of_independent_components;
  if (ids.empty()) {
    // The history keeps its bookkeeping and number of slots, without data
    const auto bookkeeping_of_patch = history->bookkeeping();
    const size_t number_of_slots = history->capacity();
    *first_state = FirstBatch{exec, number_of_grid_points, 0};
    ((*state = Batches{exec, number_of_grid_points, 0}), ...);
    *history = TimeSteppers::DeviceHistory<>{
        bookkeeping_of_patch.integration_order(), values, 0};
    history->assign(exec, bookkeeping_of_patch,
                    std::vector<std::vector<double>>(number_of_slots));
    return;
  }
  size_t batch_index = 0;
  const auto import_batch =
      [&exec, &ordered, &ids, &batch_index,
       &number_of_grid_points]<typename Batch>(
          const gsl::not_null<Batch*> batch) {
        constexpr size_t components = Batch::number_of_independent_components;
        const size_t size = number_of_grid_points * components;
        *batch = Batch{exec, number_of_grid_points, ids.size()};
        const auto host = Kokkos::create_mirror_view(batch->view());
        for (size_t slot = 0; slot < ids.size(); ++slot) {
          const auto& values = ordered[slot]->state.at(batch_index);
          if (values.size() != size) {
            ERROR("The state of the element " << ids[slot] << " has "
                                              << values.size()
                                              << " values instead of " << size);
          }
          std::copy(values.begin(), values.end(),
                    gsl::span<double>{host.data(), host.size()}
                        .subspan(slot * size, size)
                        .begin());
        }
        Kokkos::deep_copy(exec, batch->view(), host);
        // The host data must outlive the copy
        exec.fence();
        ++batch_index;
      };
  import_batch(first_state);
  (import_batch(state), ...);
  const size_t number_of_slots = ordered.front()->history.size();
  std::vector<std::vector<double>> host_slots(
      number_of_slots, std::vector<double>(values * ids.size()));
  for (size_t slot = 0; slot < ids.size(); ++slot) {
    if (ordered[slot]->history.size() != number_of_slots) {
      ERROR("The history of the element "
            << ids[slot] << " has " << ordered[slot]->history.size()
            << " slots instead of " << number_of_slots);
    }
    for (size_t h = 0; h < number_of_slots; ++h) {
      const auto& data = ordered[slot]->history[h];
      if (data.size() != values) {
        ERROR("A history slot of the element "
              << ids[slot] << " has " << data.size() << " values instead of "
              << values);
      }
      std::copy(data.begin(), data.end(),
                std::next(host_slots[h].begin(),
                          static_cast<std::ptrdiff_t>(slot * values)));
    }
  }
  *history = TimeSteppers::DeviceHistory<>{bookkeeping->integration_order(),
                                           values, ids.size()};
  history->assign(exec, *bookkeeping, host_slots);
}
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
