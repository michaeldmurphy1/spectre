// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/ObservationBox.hpp"
#include "DataStructures/DataBox/TagName.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/Tags/ChangeFixedLtsRatioTags.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/Tags/EqualRateRegions.hpp"
#include "Evolution/Patches/ChangeFixedLtsRatio.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/DeviceHorizonVariablesKokkos.hpp"
#include "Evolution/Patches/DeviceObservationsKokkos.hpp"
#include "Evolution/Patches/ElementBoxesKokkos.hpp"
#include "Evolution/Patches/ElementsWithPoints.hpp"
#include "Evolution/Patches/EventsOnElements.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "IO/Observer/Actions/ObserverRegistration.hpp"
#include "IO/Observer/Actions/RegisterEvents.hpp"
#include "IO/Observer/ObservationId.hpp"
#include "IO/Observer/ObserverComponent.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/ArrayComponentId.hpp"
#include "Parallel/ArrayIndex.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "ParallelAlgorithms/Actions/FunctionsOfTimeAreReady.hpp"
#include "ParallelAlgorithms/Actions/MutateApply.hpp"
#include "ParallelAlgorithms/Events/ChangeFixedLtsRatio.hpp"
#include "ParallelAlgorithms/Events/Completion.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/EventsAndDenseTriggers.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/WhenToCheck.hpp"
#include "ParallelAlgorithms/Interpolation/PointInfoTag.hpp"
#include "Time/ChangeSlabSize/Event.hpp"
#include "Time/EvolutionOrdering.hpp"
#include "Time/LtsMode.hpp"
#include "Time/Tags/LtsMode.hpp"
#include "Time/Tags/StepNumberWithinSlab.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeStepRequestProcessor.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/StdHelpers.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>

namespace evolution::patches::Actions {
namespace EventActions_detail {
// Contributes the time step of all elements of the patch to the
// `ObserveTimeStep` `event` once, from its first element (the only one
// registered for it, see `RegisterWithObservers`): it only counts the
// degrees of freedom of the elements, which all have the patch's step
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void observe_time_step(const Event& event, const db::DataBox<DbTagsList>& box,
                       Parallel::GlobalCache<Metavariables>& cache,
                       const Event::ObservationValue& observation_value) {
  const auto& patch = db::get<PatchTag>(box);
  const auto& element_ids = patch.patch_elements().element_ids();
  // A patch without elements isn't registered for the event
  if (element_ids.empty()) {
    return;
  }
  call_with_dynamic_type<void, observe_time_step_events<Metavariables>>(
      &event, [&]<typename EventType>(const EventType* const derived_event) {
        // The variables of the elements that the event counts (its argument
        // tags after the time step)
        size_t components = 0;
        tmpl::for_each<tmpl::pop_front<typename EventType::argument_tags>>(
            [&components]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
              components += Tag::type::number_of_independent_components;
            });
        derived_event->contribute(
            patch.element_variables_points() * components,
            db::get<::Tags::TimeStep>(box), cache, element_ids.front(),
            static_cast<const ParallelComponent*>(nullptr), observation_value);
      });
}

// The argument of the `ArgumentTag` of an interpolation event: the target
// `points` of the patch for the `PointInfoTag`, and else the item of the
// `observation_box` of the element
template <typename ArgumentTag, typename PointInfoTag, typename ObservationBox>
decltype(auto) interpolation_argument(
    const ObservationBox& observation_box,
    const typename PointInfoTag::type& points) {
  if constexpr (std::is_same_v<ArgumentTag, PointInfoTag>) {
    return points;
  } else {
    return get<ArgumentTag>(observation_box);
  }
}

// Sets `::Tags::PreviousTriggerTime` of the DataBox of an element to the time
// that the trigger of the events about to run fired before (for dense
// triggers, else `std::nullopt`), as `EventsAndDenseTriggers::run_events`
// does for an element. Set before the events' `ObservationBox` is made, whose
// compute items (e.g. `::Tags::TimeAndPreviousCompute`) are evaluated once.
template <typename ElementBox>
void set_previous_trigger_time(
    const gsl::not_null<ElementBox*> element_box,
    const std::optional<double>& previous_trigger_time) {
  if (db::get<::Tags::PreviousTriggerTime>(*element_box) !=
      previous_trigger_time) {
    db::mutate<::Tags::PreviousTriggerTime>(
        [&previous_trigger_time](
            const gsl::not_null<std::optional<double>*> previous_time) {
          *previous_time = previous_trigger_time;
        },
        element_box);
  }
}

// Runs the interpolation `events` (see `IsInterpolationEvent`) as on the
// elements of a `DgElementArray`, on only the elements of the patch that
// contain target points (see `elements_with_points`), since the others don't
// send anything. The target points are in the DataBox of the patch, to which
// the target sends them as to elements (`intrp::Tags::PointInfo`), and the
// events get them from there instead of from the DataBoxes of the elements.
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void run_interpolation_events(
    const std::vector<const Event*>& events,
    const gsl::not_null<db::DataBox<DbTagsList>*> box,
    Parallel::GlobalCache<Metavariables>& cache,
    const Event::ObservationValue& observation_value, const bool dense_output,
    const std::optional<double>& previous_trigger_time) {
  constexpr size_t dim = Metavariables::volume_dim;
  for (const Event* const event : events) {
    call_with_dynamic_type<void, interpolation_events<Metavariables>>(
        event, [&]<typename EventType>(const EventType* const derived_event) {
          const Kokkos::Profiling::ScopedRegion region{
              "patches::run_interpolation_events"};
          using point_info_tag = intrp::Tags::PointInfo<
              typename IsInterpolationEvent<EventType>::target_tag,
              tmpl::size_t<dim>>;
          const auto& points = db::get<point_info_tag>(*box);
          std::optional<Kokkos::Profiling::ScopedRegion> find_region{
              "patches::run_interpolation_events::elements_with_points"};
          const std::vector<size_t> slots = elements_with_points(
              db::get<::domain::Tags::Domain<dim>>(*box),
              db::get<PatchTag>(*box).patch_elements().element_ids(), points,
              db::get<::Tags::Time>(*box),
              Parallel::get<::domain::Tags::FunctionsOfTime>(cache));
          find_region.reset();
          if (slots.empty()) {
            return;
          }
          for_each_element_box<PatchTag>(
              box, cache,
              dense_output ? ElementVariables::DenseOutput
                           : ElementVariables::State,
              slots, [&](const auto& element_id, auto& element_box) {
                set_previous_trigger_time(make_not_null(&element_box),
                                          previous_trigger_time);
                auto observation_box =
                    make_observation_box<element_observation_compute_tags<
                        Metavariables, std::decay_t<decltype(element_box)>>>(
                        make_not_null(&element_box));
                const Kokkos::Profiling::ScopedRegion interpolate_region{
                    "patches::run_interpolation_events::interpolate"};
                [&]<typename... ArgumentTags>(
                    tmpl::list<ArgumentTags...> /*meta*/) {
                  (*derived_event)(
                      interpolation_argument<ArgumentTags, point_info_tag>(
                          observation_box, points)...,
                      cache, element_id,
                      static_cast<const ParallelComponent*>(nullptr),
                      observation_value);
                }(typename EventType::argument_tags{});
              });
        });
  }
}

// The slots of the elements of the patch that the `event` sends data from at
// the `time`, if it decides that before its data is computed (an event with
// `sends_data(time, element, cache)`, e.g. `ah::Events::FindApparentHorizon`,
// which only sends from the elements near the previous horizon), and else
// `std::nullopt` (all elements)
template <typename Metavariables, typename Patch>
std::optional<std::vector<size_t>> sending_slots(
    const Event& event, const Patch& patch, const double time,
    Parallel::GlobalCache<Metavariables>& cache) {
  std::optional<std::vector<size_t>> result{};
  if constexpr (requires { patch.patch_elements().elements(); }) {
    const auto& elements = patch.patch_elements().elements();
    call_with_dynamic_type<void,
                           tmpl::remove_if<events_on_elements<Metavariables>,
                                           IsInterpolationEvent<tmpl::_1>>>(
        &event, [&]<typename EventType>(const EventType* const derived_event) {
          if constexpr (requires {
                          derived_event->sends_data(time, elements[0], cache);
                        }) {
            result.emplace();
            for (size_t slot = 0; slot < elements.size(); ++slot) {
              if (derived_event->sends_data(time, elements[slot], cache)) {
                result->push_back(slot);
              }
            }
          }
        });
  } else {
    (void)event;
    (void)patch;
    (void)time;
    (void)cache;
  }
  return result;
}

// Runs the horizon finds `events` (see `IsHorizonFind`) of the elements of the
// patch with their data in the inertial frame computed on the device (see
// `device_compute::device_horizon_variables`): only for the elements that
// send data (see `sending_slots`), whose DataBoxes (without the variables)
// give the time of the horizon find and the mesh, as for an element.
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void find_horizons_on_device(
    const std::vector<const Event*>& events,
    const gsl::not_null<db::DataBox<DbTagsList>*> box,
    Parallel::GlobalCache<Metavariables>& cache, const bool dense_output,
    const std::optional<double>& previous_trigger_time) {
  const Kokkos::Profiling::ScopedRegion region{
      "patches::find_horizons_on_device"};
  const auto& exec = Parallel::device_execution_space();
  const double time = db::get<::Tags::Time>(*box);
  std::vector<std::vector<size_t>> event_slots{};
  event_slots.reserve(events.size());
  std::vector<size_t> slots{};
  for (const Event* const event : events) {
    std::optional<std::vector<size_t>> sending = sending_slots<Metavariables>(
        *event, db::get<PatchTag>(*box), time, cache);
    ASSERT(sending.has_value(),
           "Horizon finds decide which elements send data.");
    slots.insert(slots.end(), sending->begin(), sending->end());
    event_slots.push_back(std::move(*sending));
  }
  std::sort(slots.begin(), slots.end());
  slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
  if (slots.empty()) {
    return;
  }
  using Sources = typename PatchTag::type::device_observable_sources;
  const Sources sources = with_state<PatchTag>(*box, [&](const auto&... state) {
    return db::mutate<PatchTag>(
        [&](const auto mutable_patch) {
          return mutable_patch->observable_sources(
              exec, state..., dense_output, time,
              Parallel::get<::domain::Tags::FunctionsOfTime>(cache));
        },
        box);
  });
  const std::vector<device_compute::horizon_variables> horizon_variables =
      device_compute::device_horizon_variables<Metavariables>(exec, sources,
                                                              slots);
  // The elements in the order of `slots`
  size_t position = 0;
  for_each_element_box<PatchTag>(
      box, cache, ElementVariables::WithoutValues, slots,
      [&](const auto& element_id, auto& element_box) {
        const size_t slot = slots[position];
        set_previous_trigger_time(make_not_null(&element_box),
                                  previous_trigger_time);
        auto observation_box =
            make_observation_box<element_observation_compute_tags<
                Metavariables, std::decay_t<decltype(element_box)>>>(
                make_not_null(&element_box));
        for (size_t k = 0; k < events.size(); ++k) {
          if (not std::binary_search(event_slots[k].begin(),
                                     event_slots[k].end(), slot)) {
            continue;
          }
          call_with_dynamic_type<void, horizon_find_events<Metavariables>>(
              events[k],
              [&]<typename EventType>(const EventType* const derived_event) {
                using time_tag = typename EventType::horizon_metavars::time_tag;
                const Kokkos::Profiling::ScopedRegion send_region{
                    "patches::find_horizons_on_device::send"};
                derived_event->send(
                    get<time_tag>(observation_box),
                    get<::Events::Tags::ObserverMesh<3>>(observation_box),
                    element_id, horizon_variables[position], cache);
              });
        }
        ++position;
      });
}

// Runs the `events` on each element of the patch, as
// `EventsAndTriggers::run_events` does for an element (the interpolation
// events on only the elements with target points, see
// `run_interpolation_events`). With `dense_output`, the variables of the
// elements are the last dense output of the patch.
//
// The patch contributes to `ObserveTimeStep` events once for all its elements
// (see `observe_time_step`). With `Tags::ObserveOnDevice`, the events that the
// patch can observe on the device run there instead (see
// `observe_norms_on_device` and `observe_fields_on_device`). The events of
// dense triggers run with the time their trigger fired before (the
// `previous_trigger_time`, see `set_previous_trigger_time`).
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void run_events_on_elements(
    const std::vector<const Event*>& events,
    const gsl::not_null<db::DataBox<DbTagsList>*> box,
    Parallel::GlobalCache<Metavariables>& cache,
    const Event::ObservationValue& observation_value,
    const bool dense_output = false,
    const std::optional<double>& previous_trigger_time = std::nullopt) {
  using Patch = typename PatchTag::type;
  std::vector<const Event*> host_events{};
  std::vector<const Event*> element_events{};
  std::vector<const Event*> interpolations{};
  for (const Event* const event : events) {
    if (is_observe_time_step<Metavariables>(*event)) {
      observe_time_step<PatchTag, ParallelComponent>(*event, *box, cache,
                                                     observation_value);
    } else if (is_interpolation_event<Metavariables>(*event)) {
      interpolations.push_back(event);
    } else {
      element_events.push_back(event);
    }
  }
  run_interpolation_events<PatchTag, ParallelComponent>(
      interpolations, box, cache, observation_value, dense_output,
      previous_trigger_time);
  if constexpr (ComputesDeviceObservables<Patch>) {
    std::vector<const Event*> device_events{};
    std::vector<const Event*> device_field_events{};
    for (const Event* const event : element_events) {
      if (Parallel::get<Tags::ObserveOnDevice>(cache) and
          observes_on_device<Patch, Metavariables>(*event)) {
        device_events.push_back(event);
      } else if (Parallel::get<Tags::ObserveOnDevice>(cache) and
                 observes_fields_on_device<Patch, Metavariables>(*event)) {
        device_field_events.push_back(event);
      } else {
        host_events.push_back(event);
      }
    }
    if (not device_events.empty()) {
      observe_norms_on_device<PatchTag, ParallelComponent>(
          device_events, box, cache, observation_value, dense_output);
    }
    // With the observations on the device, the data of the horizon finds too
    if constexpr (tmpl::size<horizon_find_events<Metavariables>>::value > 0) {
      if (Parallel::get<Tags::ObserveOnDevice>(cache)) {
        std::vector<const Event*> horizon_finds{};
        std::erase_if(host_events, [&horizon_finds](const Event* const event) {
          if (EventsOnElements_detail::is_one_of<
                  horizon_find_events<Metavariables>>(*event)) {
            horizon_finds.push_back(event);
            return true;
          }
          return false;
        });
        if (not horizon_finds.empty()) {
          find_horizons_on_device<PatchTag, ParallelComponent>(
              horizon_finds, box, cache, dense_output, previous_trigger_time);
        }
      }
    }
    if (not device_field_events.empty()) {
      observe_fields_on_device<PatchTag, ParallelComponent>(
          device_field_events, box, cache, observation_value, dense_output);
    }
  } else {
    host_events = std::move(element_events);
  }
  if (host_events.empty()) {
    return;
  }
  // The elements that each event runs on: events that send data from only some
  // elements (see `sending_slots`) skip the others before their data (e.g.
  // derivatives) is computed, and elements without events get no DataBox
  std::vector<std::optional<std::vector<size_t>>> event_slots{};
  event_slots.reserve(host_events.size());
  for (const Event* const event : host_events) {
    event_slots.push_back(sending_slots<Metavariables>(
        *event, db::get<PatchTag>(*box), db::get<::Tags::Time>(*box), cache));
  }
  std::optional<std::vector<size_t>> slots{};
  if (alg::all_of(event_slots, [](const auto& event_slot) {
        return event_slot.has_value();
      })) {
    slots.emplace();
    for (const auto& event_slot : event_slots) {
      slots->insert(slots->end(), event_slot->begin(), event_slot->end());
    }
    std::sort(slots->begin(), slots->end());
    slots->erase(std::unique(slots->begin(), slots->end()), slots->end());
    if (slots->empty()) {
      return;
    }
  }
  const auto& element_ids =
      db::get<PatchTag>(*box).patch_elements().element_ids();
  const auto runs_on =
      [&event_slots, &element_ids](
          const size_t event_index,
          const ElementId<Metavariables::volume_dim>& element_id) {
        if (not event_slots[event_index].has_value()) {
          return true;
        }
        return alg::any_of(*event_slots[event_index],
                           [&element_ids, &element_id](const size_t slot) {
                             return element_ids[slot] == element_id;
                           });
      };
  const bool needs_variables =
      alg::any_of(host_events, [](const Event* const event) {
        return event->needs_evolved_variables();
      });
  for_each_element_box<PatchTag>(
      box, cache,
      not needs_variables ? ElementVariables::WithoutValues
      : dense_output      ? ElementVariables::DenseOutput
                          : ElementVariables::State,
      slots, [&](const auto& element_id, auto& element_box) {
        const Kokkos::Profiling::ScopedRegion events_region{
            "patches::element_boxes::run_events"};
        set_previous_trigger_time(make_not_null(&element_box),
                                  previous_trigger_time);
        std::optional<Kokkos::Profiling::ScopedRegion> observation_box_region{
            "patches::element_boxes::observation_box"};
        auto observation_box =
            make_observation_box<element_observation_compute_tags<
                Metavariables, std::decay_t<decltype(element_box)>>>(
                make_not_null(&element_box));
        observation_box_region.reset();
        for (size_t event_index = 0; event_index < host_events.size();
             ++event_index) {
          if (not runs_on(event_index, element_id)) {
            continue;
          }
          call_with_dynamic_type<
              void, tmpl::remove_if<events_on_elements<Metavariables>,
                                    IsInterpolationEvent<tmpl::_1>>>(
              host_events[event_index],
              [&]<typename EventType>(EventType* const derived_event) {
                // One profiling region per type of event, named without its
                // template arguments
                static const std::string region_name = []() {
                  const std::string name = pretty_type::name<EventType>();
                  return "patches::element_boxes::event::" +
                         name.substr(0, name.find('<'));
                }();
                const Kokkos::Profiling::ScopedRegion event_region{region_name};
                mutate_apply(*derived_event, make_not_null(&observation_box),
                             cache, element_id,
                             static_cast<const ParallelComponent*>(nullptr),
                             observation_value);
              });
        }
      });
}

// Runs the `events` that the patch runs once for all its elements, on its own
// DataBox (see `RunsOnPatch`), with the patch as the array index, so that the
// patch contributes once to their reductions over the members of the
// `ParallelComponent`
template <typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void run_events_on_patch(const std::vector<const Event*>& events,
                         const gsl::not_null<db::DataBox<DbTagsList>*> box,
                         Parallel::GlobalCache<Metavariables>& cache,
                         const int array_index,
                         const Event::ObservationValue& observation_value) {
  for (const Event* const event : events) {
    call_with_dynamic_type<void, events_on_patch<Metavariables>>(
        event, [&]<typename EventType>(const EventType* const derived_event) {
          auto observation_box = make_observation_box<
              typename EventType::compute_tags_for_observation_box>(box);
          mutate_apply(*derived_event, make_not_null(&observation_box), cache,
                       array_index,
                       static_cast<const ParallelComponent*>(nullptr),
                       observation_value);
        });
  }
}

// Runs the `events` that reduce over the elements (see `ReducesOverElements`):
// the patch combines the values of its elements and contributes once, with
// the patch as the sender
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void run_reductions_over_elements(
    const std::vector<const Event*>& events,
    const gsl::not_null<db::DataBox<DbTagsList>*> box,
    Parallel::GlobalCache<Metavariables>& cache, const int array_index) {
  const double time = db::get<::Tags::Time>(*box);
  const auto sender =
      Parallel::get_parallel_component<ParallelComponent>(cache)[array_index];
  for (const Event* const event : events) {
    call_with_dynamic_type<void, reduction_events<Metavariables>>(
        event, [&]<typename EventType>(const EventType* const /*meta*/) {
          const Kokkos::Profiling::ScopedRegion region{
              "patches::run_reductions_over_elements"};
          typename EventType::element_reduction_type value{};
          for_each_element_box<PatchTag>(
              box, cache, ElementVariables::State,
              [&](const auto& /*element_id*/, auto& element_box) {
                auto observation_box =
                    make_observation_box<element_observation_compute_tags<
                        Metavariables, std::decay_t<decltype(element_box)>>>(
                        make_not_null(&element_box));
                EventType::combine(make_not_null(&value),
                                   EventType::element_value(observation_box));
              });
          EventType::contribute(cache, sender, time, value);
        });
  }
}

// Runs the `events` that integrate tensors over the volume of the elements
// (see `IntegratesOverVolume`), e.g. the measurements of
// control systems, each with the time its trigger fired before: the patch
// integrates over all its elements and contributes the sum once, as the
// event of an element contributes the integrals over the element. The
// integrals are evaluated on the device if `Tags::ObserveOnDevice` and the
// patch can evaluate the integrands there, and else on the DataBox of each
// element. With `dense_output`, from the last dense output of the patch.
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void run_volume_integrals_events(
    const std::vector<std::pair<const Event*, std::optional<double>>>& events,
    const gsl::not_null<db::DataBox<DbTagsList>*> box,
    Parallel::GlobalCache<Metavariables>& cache, const int array_index,
    const bool dense_output) {
  using Patch = typename PatchTag::type;
  const Kokkos::Profiling::ScopedRegion region{
      "patches::run_volume_integrals_events"};
  const double time = db::get<::Tags::Time>(*box);
  const auto sender =
      Parallel::get_parallel_component<ParallelComponent>(cache)[array_index];
  for (const auto& [event, previous_trigger_time] : events) {
    call_with_dynamic_type<void, volume_integrals_events<Metavariables>>(
        event, [&]<typename EventType>(const EventType* const /*meta*/) {
          typename EventType::integrals_type integrals{};
          bool on_device = false;
          if constexpr (ComputesDeviceObservables<Patch>) {
            using Sources = typename Patch::device_observable_sources;
            using Universe = device_compute::universe<Metavariables, Sources>;
            constexpr bool evaluable = []<typename... Tags>(
                                           tmpl::list<Tags...> /*meta*/) {
              return (... and
                      device_compute::is_provided<device_compute::base_of<Tags>,
                                                  Sources, Universe>);
            }(typename EventType::volume_integrand_tags{});
            if constexpr (evaluable) {
              if (Parallel::get<Tags::ObserveOnDevice>(cache)) {
                on_device = true;
                integrals = volume_integrals_on_device<PatchTag, EventType>(
                    box, cache, dense_output);
              }
            }
          }
          if (not on_device) {
            for_each_element_box<PatchTag>(
                box, cache,
                dense_output ? ElementVariables::DenseOutput
                             : ElementVariables::State,
                [&](const auto& /*element_id*/, auto& element_box) {
                  auto observation_box =
                      make_observation_box<element_observation_compute_tags<
                          Metavariables, std::decay_t<decltype(element_box)>>>(
                          make_not_null(&element_box));
                  add_integrals(make_not_null(&integrals),
                                EventType::integrals(observation_box));
                });
          }
          EventType::contribute(cache, sender, time, previous_trigger_time,
                                integrals);
        });
  }
}

// Requests a slab size for the elements of the patch as
// `Events::ChangeSlabSize` does for each element, with the step choosers on
// the DataBox of each element, and contributes it to the reduction over the
// patches
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void change_slab_size(const ::Events::ChangeSlabSize& event,
                      const gsl::not_null<db::DataBox<DbTagsList>*> box,
                      Parallel::GlobalCache<Metavariables>& cache,
                      const int array_index) {
  for (const auto& step_chooser : event.step_choosers()) {
    // ErrorControl of the slab size uses the previous error estimate of each
    // element, but the patches have the largest of their elements (it may
    // choose the step of local time stepping, which uses only the latest
    // estimate, e.g. in `evolution::dg::StepChoosers::FixedLtsRatio`).
    if (const std::string name =
            pretty_type::get_runtime_type_name(*step_chooser);
        name.starts_with("ErrorControl")) {
      ERROR("Patches don't support the "
            << pretty_type::get_runtime_type_name(*step_chooser)
            << " step chooser in ChangeSlabSize.");
    }
  }
  const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(*box);
  TimeStepRequestProcessor step_requests(time_step_id.time_runs_forward());
  // The step choosers (e.g. `Cfl`) may use the variables. With local time
  // stepping, `evolution::dg::StepChoosers::FixedLtsRatio` requests the slab
  // size from the step of the patch's equal-rate region, as on the host.
  for_each_element_box<PatchTag>(
      box, cache, ElementVariables::State,
      [&](const auto& /*element_id*/, const auto& element_box) {
        event.request_step_sizes(make_not_null(&step_requests), time_step_id,
                                 db::get<::Tags::LtsMode>(*box), element_box);
      });
  event.template send_requests<ParallelComponent>(
      box, cache, array_index, event.slab_to_change(time_step_id),
      step_requests);
}

// Requests the step of the equal-rate region of the patch for the step
// `(slab, step within slab + DelayChange)` as `dg::Events::ChangeFixedLtsRatio`
// does for each element of the region, with the step choosers on the DataBox
// of each element, and sends the smallest to the first patch of the region,
// which reduces them over the region (see
// `Actions::ReduceFixedLtsRatioStep`)
template <typename PatchTag, typename ParallelComponent, typename DbTagsList,
          typename Metavariables>
void change_fixed_lts_ratio(
    const ::dg::Events::ChangeFixedLtsRatio<Metavariables::volume_dim>& event,
    const gsl::not_null<db::DataBox<DbTagsList>*> box,
    Parallel::GlobalCache<Metavariables>& cache, const int array_index) {
  constexpr size_t dim = Metavariables::volume_dim;
  const auto& patch_table = db::get<Tags::CurrentPatchTable<dim>>(*box);
  const size_t region = patch_table.region(static_cast<size_t>(array_index));
  // As on the host, only the elements of equal-rate regions change their ratio
  if (db::get<::Tags::LtsMode>(*box) == LtsMode::Off or region == 0) {
    return;
  }
  if (event.regions().has_value()) {
    const auto& equal_rate_regions =
        Parallel::get<evolution::dg::Tags::ConcreteEqualRateRegions<
            dim, typename Metavariables::equal_rate_regions>>(cache);
    const evolution::dg::EqualRateRegionId region_id =
        std::next(equal_rate_regions.region_names().begin(),
                  static_cast<std::ptrdiff_t>(region - 1))
            ->first;
    const auto& region_map = equal_rate_regions.regions();
    bool active = false;
    for (const auto& region_name : *event.regions()) {
      const auto region_it = region_map.find(region_name);
      if (region_it == region_map.end()) {
        ERROR_NO_TRACE("Unknown region name in ChangeFixedLtsRatio: "
                       << region_name
                       << ".  Known regions: " << keys_of(region_map));
      }
      active = active or region_it->second == region_id;
    }
    if (not active) {
      return;
    }
  }
  const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(*box);
  const double current_step = db::get<::Tags::TimeStep>(*box).value();
  double step_size = std::numeric_limits<double>::infinity();
  // The step choosers (e.g. `Cfl`) may use the variables
  for_each_element_box<PatchTag>(
      box, cache, ElementVariables::State,
      [&](const auto& /*element_id*/, const auto& element_box) {
        TimeStepRequestProcessor step_requests(
            time_step_id.time_runs_forward());
        for (const auto& step_chooser : event.step_choosers()) {
          step_requests.process(
              step_chooser->desired_step(current_step, element_box));
        }
        step_size = std::min(
            step_size, std::abs(step_requests.step_size(
                           time_step_id.step_time().value(), current_step)));
      });
  const std::pair step_to_change{
      time_step_id.slab_number(),
      db::get<::Tags::StepNumberWithinSlab>(*box) + event.delay_change()};
  size_t event_number = 0;
  db::mutate<
      evolution::dg::Tags::ChangeFixedLtsRatio::NumberOfExpectedMessages>(
      [&](const gsl::not_null<std::map<std::pair<int64_t, uint64_t>, size_t>*>
              expected) { event_number = (*expected)[step_to_change]++; },
      box);
  Parallel::simple_action<Actions::ReduceFixedLtsRatioStep>(
      Parallel::get_parallel_component<ParallelComponent>(
          cache)[static_cast<int>(patches_in_region(patch_table, region)[0])],
      region, step_to_change, event_number, step_size);
}
}  // namespace EventActions_detail

/*!
 * \brief Register the elements of the patch with the observers for their
 * events, as `observers::Actions::RegisterEventsWithObservers` does for an
 * element (or deregister them with
 * `observers::Actions::DeregisterContributorWithObserver` as the
 * `ObserverAction`, e.g. before elements move to other patches).
 *
 * \details Each element of the patch is a contributor with its `ElementId`,
 * and its registration is that of the events on its DataBox (see
 * `Patch::make_element_box`), so its data is written and reduced like that of
 * an element of a `DgElementArray`. The exceptions are the events that the
 * patch observes on the device (see `Tags::ObserveOnDevice`) and
 * `ObserveTimeStep`: the patch contributes to them once per subfile, for all
 * its elements that contribute to it, so only the first of these registers.
 * The events at checkpoints and at cleanup register if the patch runs them
 * (see `RunEventsAndTriggers` and `RunEventsOnFailure`), as on the host.
 */
template <typename PatchTag,
          typename ObserverAction =
              observers::Actions::RegisterContributorWithObserver>
struct RegisterWithObservers {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    constexpr size_t dim = Metavariables::volume_dim;
    if (std::is_same_v<ObserverAction,
                       observers::Actions::RegisterContributorWithObserver> and
        array_index == 0 and Parallel::get<Tags::ObserveOnDevice>(cache)) {
      report_device_observations<typename PatchTag::type, Metavariables>(box);
    }
    auto& observer = *Parallel::local_branch(
        Parallel::get_parallel_component<observers::Observer<Metavariables>>(
            cache));
    using Patch = typename PatchTag::type;
    // The events that the patch contributes to once for all its elements:
    // those it observes on the device and `ObserveTimeStep`
    const auto contributes_once = [&cache](const Event& event) {
      if (is_observe_time_step<Metavariables>(event)) {
        return true;
      }
      if constexpr (ComputesDeviceObservables<Patch>) {
        return Parallel::get<Tags::ObserveOnDevice>(cache) and
               evolution::patches::observes_on_device<Patch, Metavariables>(
                   event);
      } else {
        (void)cache;
        return false;
      }
    };
    // The events that the patch contributes to once and the subfiles that an
    // element has registered for
    std::vector<std::pair<const Event*, observers::ObservationKey>>
        registered_once{};
    // Registration doesn't use the variables
    for_each_element_box<PatchTag>(
        make_not_null(&box), cache, ElementVariables::WithoutValues,
        [&](const ElementId<dim>& element_id, const auto& element_box) {
          const auto register_event = [&](const Event& event) {
            if (not runs_on_elements<Metavariables>(event)) {
              return;
            }
            if (const auto type_and_key =
                    observers::get_registration_observation_type_and_key(
                        event, element_box);
                type_and_key.has_value()) {
              if (contributes_once(event)) {
                std::pair event_and_key{&event, type_and_key->second};
                if (alg::found(registered_once, event_and_key)) {
                  return;
                }
                registered_once.push_back(std::move(event_and_key));
              }
              Parallel::simple_action<ObserverAction>(
                  observer, type_and_key->second,
                  Parallel::ArrayComponentId{
                      std::add_pointer_t<ParallelComponent>{nullptr},
                      Parallel::ArrayIndex<ElementId<dim>>{element_id}},
                  type_and_key->first);
            }
          };
          db::get<::Tags::EventsAndTriggers<Triggers::WhenToCheck::AtSteps>>(
              box)
              .for_each_event(register_event);
          db::get<::Tags::EventsAndTriggers<Triggers::WhenToCheck::AtSlabs>>(
              box)
              .for_each_event(register_event);
          db::get<::Tags::EventsAndDenseTriggers>(box).for_each_event(
              register_event);
          if constexpr (db::tag_is_retrievable_v<
                            ::Tags::EventsAndTriggers<
                                Triggers::WhenToCheck::AtCheckpoints>,
                            db::DataBox<DbTagsList>>) {
            db::get<::Tags::EventsAndTriggers<
                Triggers::WhenToCheck::AtCheckpoints>>(box)
                .for_each_event(register_event);
          }
          if constexpr (db::tag_is_retrievable_v<::Tags::EventsRunAtCleanup,
                                                 db::DataBox<DbTagsList>>) {
            for (const auto& event : db::get<::Tags::EventsRunAtCleanup>(box)) {
              register_event(*event);
            }
          }
        });
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Run the events of the patch whose trigger fires, at the start of a
 * step.
 *
 * \details
 * - `Events::Completion` stops the evolution of the patch.
 * - Events that each element contributes data to (see
 *   `RunsOnElements`) run on the DataBox of each element of the patch
 *   (see `Patch::make_element_box`), as on the elements of a
 *   `DgElementArray`, except those the patch observes on the device (see
 *   `Tags::ObserveOnDevice`) and `Events::ObserveTimeStep`, to which the
 *   patch contributes once for all its elements, since they share its step.
 *   Interpolation events (`intrp::Events::InterpolateWithoutInterpComponent`)
 *   run only on the elements that contain target points, with the target
 *   points that the patch received (see `elements_with_points`).
 * - `Events::ChangeSlabSize` evaluates its step choosers on the DataBox of
 *   each element, and the patch contributes the requests of its elements to
 *   the reduction over the patches. `::Actions::ChangeSlabSize` changes the
 *   slab size.
 * - With local time stepping, `dg::Events::ChangeFixedLtsRatio` evaluates its
 *   step choosers on the DataBox of each element too, and the patches of each
 *   equal-rate region reduce the steps they request over the region (see
 *   `ReduceFixedLtsRatioStep`), as the elements of the region do on the
 *   host. `evolution::dg::Actions::ChangeFixedLtsRatio` changes the ratio.
 * - Events that reduce over the members of the parallel component (see
 *   `RunsOnPatch`, e.g. `control_system::CleanFunctionsOfTime`) run once on
 *   the DataBox of the patch, which contributes once to their reductions.
 * - Events that reduce a value of each element (see `ReducesOverElements`,
 *   e.g. `gh::bbh::Events::CheckConstraintThresholds`) evaluate it on the
 *   DataBox of each element, and the patch contributes the combined value of
 *   its elements once.
 *
 * Other events and `Triggers::OnSubsteps` are an error. The observation value
 * is the time.
 */
template <Triggers::WhenToCheck WhenToCheck, typename PatchTag>
struct RunEventsAndTriggers {
  using const_global_cache_tags =
      tmpl::list<::Tags::EventsAndTriggers<WhenToCheck>>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    // As on the host, the events at slabs run at slab boundaries, which with
    // local time stepping aren't at every step
    if (const auto& time_step_id = db::get<::Tags::TimeStepId>(box);
        time_step_id.substep() != 0 or
        (WhenToCheck == Triggers::WhenToCheck::AtSlabs and
         not time_step_id.is_at_slab_boundary())) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    const Kokkos::Profiling::ScopedRegion region{
        "patches::RunEventsAndTriggers"};
    const TriggeredEvents events = triggered_events<Metavariables>(
        db::get<::Tags::EventsAndTriggers<WhenToCheck>>(box), box);
    const Event::ObservationValue observation_value{
        db::tag_name<::Tags::Time>(), db::get<::Tags::Time>(box)};
    EventActions_detail::run_events_on_elements<PatchTag, ParallelComponent>(
        events.on_elements, make_not_null(&box), cache, observation_value);
    EventActions_detail::run_events_on_patch<ParallelComponent>(
        events.on_patch, make_not_null(&box), cache, array_index,
        observation_value);
    EventActions_detail::run_reductions_over_elements<PatchTag,
                                                      ParallelComponent>(
        events.reductions_over_elements, make_not_null(&box), cache,
        array_index);
    for (const auto* const change_slab_size : events.slab_size_changes) {
      EventActions_detail::change_slab_size<PatchTag, ParallelComponent>(
          *change_slab_size, make_not_null(&box), cache, array_index);
    }
    // Patches without the state of local time stepping (e.g. those that don't
    // support it) don't change the ratio, as elements without local time
    // stepping don't
    if constexpr (db::tag_is_retrievable_v<
                      evolution::dg::Tags::ChangeFixedLtsRatio::
                          NumberOfExpectedMessages,
                      db::DataBox<DbTagsList>> and
                  db::tag_is_retrievable_v<
                      Tags::CurrentPatchTable<Metavariables::volume_dim>,
                      db::DataBox<DbTagsList>>) {
      for (const auto* const change_fixed_lts_ratio :
           events.fixed_lts_ratio_changes) {
        EventActions_detail::change_fixed_lts_ratio<PatchTag,
                                                    ParallelComponent>(
            dynamic_cast<const ::dg::Events::ChangeFixedLtsRatio<
                Metavariables::volume_dim>&>(*change_fixed_lts_ratio),
            make_not_null(&box), cache, array_index);
      }
    }
    if (events.completed) {
      return {Parallel::AlgorithmExecution::Pause, std::nullopt};
    }
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Run the events of `::Tags::EventsRunAtCleanup` on the elements of the
 * patch, as `::Actions::RunEventsOnFailure` does for an element.
 *
 * \details Goes in the `Parallel::Phase::PostFailureCleanup` phase. As on the
 * host, floating point exceptions are disabled, since the data may be bad.
 * The events run on the DataBox of each element with the state of the patch,
 * as in `RunEventsAndTriggers`, with the observation value
 * `::Tags::EventsRunAtCleanupObservationValue`. Patches only run the events
 * that run on the elements (see `RunsOnElements`), and the first patch prints
 * which others they skip, since an error would hide the failure.
 */
template <typename PatchTag>
struct RunEventsOnFailure {
  using const_global_cache_tags =
      tmpl::list<::Tags::EventsRunAtCleanup,
                 ::Tags::EventsRunAtCleanupObservationValue>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    disable_floating_point_exceptions();
    std::vector<const Event*> events{};
    for (const auto& event : db::get<::Tags::EventsRunAtCleanup>(box)) {
      if (runs_on_elements<Metavariables>(*event)) {
        events.push_back(event.get());
      } else if (array_index == 0) {
        Parallel::printf("Patches skip the event %s at cleanup.\n",
                         pretty_type::get_runtime_type_name(*event));
      }
    }
    EventActions_detail::run_events_on_elements<PatchTag, ParallelComponent>(
        events, make_not_null(&box), cache,
        Event::ObservationValue{
            db::tag_name<::Tags::Time>(),
            db::get<::Tags::EventsRunAtCleanupObservationValue>(box)});
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Run the events of the dense triggers whose times are in the current
 * step, on the elements of the patch, as
 * `evolution::Actions::RunEventsAndDenseTriggers` does for an element.
 *
 * \details Goes between `ComputeTimeDerivative` and `UpdateVariables`, where
 * the host does dense output. Patches use global time stepping, so the
 * triggers are checked once for all elements of the patch, with the DataBox of
 * the patch, whose `::Tags::Time` is the time of the trigger while they are
 * checked and the events run. For each time:
 * - If an event needs the evolved variables, the patch computes them by dense
 *   output (see `Patch::dense_output`), into its scratch data, after checking
 *   that the functions of time are ready at that time. If dense output isn't
 *   possible yet in this substep, e.g. before the corrector of
 *   `TimeSteppers::AdamsMoultonPc`, the events run at a later substep of the
 *   step, as on the host.
 * - `Events::Completion` stops the evolution of the patch.
 * - `ObserveFields` and `ObserveNorms` run on the DataBox of each element of
 *   the patch at the time of the trigger (see `Patch::make_element_box`), with
 *   the dense output, and interpolation events on those of the elements that
 *   contain target points (see `RunEventsAndTriggers`). The observation value
 *   is the time.
 * - Events that integrate tensors over the volume of the elements, e.g. the
 *   measurements of control systems
 *   (`control_system::measurements::VolumeIntegralsEvent`), are integrated
 *   over all elements of the patch (on the device if `Tags::ObserveOnDevice`
 *   and the patch can evaluate the integrands there), and the patch
 *   contributes the sum once with the time the trigger fired before (see
 *   `EventActions_detail::run_volume_integrals_events`).
 *
 * Other events are an error. Dense triggers are skipped during the self
 * start, as on the host.
 */
template <typename PatchTag>
struct RunEventsAndDenseTriggers {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const component) {
    constexpr size_t dim = Metavariables::volume_dim;
    const TimeStepId& time_step_id = db::get<::Tags::TimeStepId>(box);
    if (time_step_id.slab_number() < 0) {
      // As the elements, skip dense output during the self start
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    const Kokkos::Profiling::ScopedRegion region{
        "patches::RunEventsAndDenseTriggers"};
    auto& events_and_dense_triggers =
        db::get_mutable_reference<::Tags::EventsAndDenseTriggers>(
            make_not_null(&box));
    // The events are checked whether or not they trigger, so that a run fails
    // early
    events_and_dense_triggers.for_each_event([](const Event& event) {
      if (dynamic_cast<const Events::Completion*>(&event) == nullptr and
          not runs_dense_on_elements<Metavariables>(event) and
          not integrates_over_volume<Metavariables>(event)) {
        error_about_unsupported_dense_event<Metavariables>(event);
      }
    });

    const double step_end =
        (time_step_id.step_time() + db::get<::Tags::TimeStep>(box)).value();
    const evolution_less_equal<double> before_equal{
        time_step_id.time_runs_forward()};
    // The time of the substep, restored on every return
    const double substep_time = db::get<::Tags::Time>(box);
    const auto set_time = [&box](const double time) {
      if (db::get<::Tags::Time>(box) != time) {
        db::mutate<::Tags::Time>(
            [&time](const gsl::not_null<double*> box_time) {
              *box_time = time;
            },
            make_not_null(&box));
      }
    };
    bool completed = false;
    // Whether this call made a dense output, after which the device must be
    // waited for before the next (see `TimeSteppers::dense_update_u_on_device`)
    bool made_dense_output = false;
    const auto finish = [&](const Parallel::AlgorithmExecution execution)
        -> Parallel::iterable_action_return_t {
      set_time(substep_time);
      return {completed ? Parallel::AlgorithmExecution::Pause : execution,
              std::nullopt};
    };

    for (;;) {
      const double next_trigger = events_and_dense_triggers.next_trigger(box);
      if (before_equal(step_end, next_trigger)) {
        return finish(Parallel::AlgorithmExecution::Continue);
      }
      set_time(next_trigger);

      const auto triggered = events_and_dense_triggers.is_ready(
          make_not_null(&box), cache, array_index, component);
      using TriggeringState = std::decay_t<decltype(triggered)>;
      if (triggered == TriggeringState::NotReady) {
        return finish(Parallel::AlgorithmExecution::Retry);
      }
      const bool dense_output =
          triggered == TriggeringState::NeedsEvolvedVariables;
      if (dense_output) {
        // As `domain::CheckFunctionsOfTimeAreReadyPostprocessor` on the host
        if (not ::domain::functions_of_time_are_ready_algorithm_callback<
                ::domain::Tags::FunctionsOfTime, dim>(
                cache, array_index, component, next_trigger)) {
          return finish(Parallel::AlgorithmExecution::Retry);
        }
        const auto& time_stepper =
            db::get<::Tags::TimeStepper<TimeStepper>>(box);
        // The events of an earlier dense output of the step (e.g. with local
        // time stepping, whose steps can hold several trigger times) may not
        // have waited for the device, e.g. if they all ran on the device or
        // had nothing to do in this patch
        if (made_dense_output) {
          Parallel::device_execution_space().fence(
              "patches::RunEventsAndDenseTriggers");
        }
        const bool dense_output_succeeded =
            with_state<PatchTag>(box, [&](const auto&... state) {
              return db::mutate<PatchTag, history_tag<DbTagsList>>(
                  [&](const auto patch, const auto history) {
                    return patch->dense_output(
                        Parallel::device_execution_space(), state..., history,
                        time_stepper, next_trigger);
                  },
                  make_not_null(&box));
            });
        if (not dense_output_succeeded) {
          // The events run at a later substep of the step
          return finish(Parallel::AlgorithmExecution::Continue);
        }
        made_dense_output = true;
      }

      // The events on the elements, grouped by the time their trigger fired
      // before, in the order of the triggers
      std::vector<std::pair<std::optional<double>, std::vector<const Event*>>>
          element_events{};
      std::vector<std::pair<const Event*, std::optional<double>>>
          volume_integrals_events{};
      events_and_dense_triggers.for_each_triggered_event(
          [&](const Event& event,
              const std::optional<double>& previous_trigger_time) {
            if (dynamic_cast<const Events::Completion*>(&event) != nullptr) {
              completed = true;
            } else if (integrates_over_volume<Metavariables>(event)) {
              volume_integrals_events.emplace_back(&event,
                                                   previous_trigger_time);
            } else {
              const auto group = alg::find_if(
                  element_events, [&previous_trigger_time](const auto& entry) {
                    return entry.first == previous_trigger_time;
                  });
              if (group == element_events.end()) {
                element_events.emplace_back(previous_trigger_time,
                                            std::vector<const Event*>{&event});
              } else {
                group->second.push_back(&event);
              }
            }
          });
      for (const auto& [previous_trigger_time, events] : element_events) {
        EventActions_detail::run_events_on_elements<PatchTag,
                                                    ParallelComponent>(
            events, make_not_null(&box), cache,
            Event::ObservationValue{db::tag_name<::Tags::Time>(), next_trigger},
            dense_output, previous_trigger_time);
      }
      EventActions_detail::run_volume_integrals_events<PatchTag,
                                                       ParallelComponent>(
          volume_integrals_events, make_not_null(&box), cache, array_index,
          dense_output);
      if (not events_and_dense_triggers.reschedule(make_not_null(&box), cache,
                                                   array_index, component)) {
        return finish(Parallel::AlgorithmExecution::Retry);
      }
    }
  }
};
}  // namespace evolution::patches::Actions
#endif  // SPECTRE_KOKKOS
