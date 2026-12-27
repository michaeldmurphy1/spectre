// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Subitems.hpp"
#include "ParallelAlgorithms/Events/ChangeFixedLtsRatio.hpp"
#include "ParallelAlgorithms/Events/Completion.hpp"
#include "ParallelAlgorithms/Events/ErrorIfDataTooBig.hpp"
#include "ParallelAlgorithms/Events/ObserveFields.hpp"
#include "ParallelAlgorithms/Events/ObserveNorms.hpp"
#include "ParallelAlgorithms/Events/ObserveTimeStep.hpp"
#include "ParallelAlgorithms/Events/ObserveTimeStepVolume.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/EventsAndTriggers.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Trigger.hpp"
#include "ParallelAlgorithms/Interpolation/Events/InterpolateWithoutInterpComponent.hpp"
#include "Time/ChangeSlabSize/Event.hpp"
#include "Time/Triggers/OnSubsteps.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
namespace ah::Events {
template <typename HorizonMetavars>
class FindApparentHorizon;
template <typename HorizonMetavars, typename Tensors,
          typename NonTensorComputeTagsList>
class FindCommonHorizon;
}  // namespace ah::Events
template <typename FactoryCreatableClass>
struct NonFactoryCreatableWrapper;
namespace control_system {
class CleanFunctionsOfTime;
}  // namespace control_system
/// \endcond

namespace evolution::patches {
/// The events that the elements of a patch run as the elements of the
/// `DgElementArray` do, on their DataBox (see `Patch::make_element_box`):
/// events that each element contributes data to. The events that control
/// systems wrap in `NonFactoryCreatableWrapper` run as those they wrap.
template <typename T>
struct RunsOnElements : std::false_type {};
/// \cond
template <typename T>
struct RunsOnElements<NonFactoryCreatableWrapper<T>> : RunsOnElements<T> {};
template <typename HorizonMetavars>
struct RunsOnElements<ah::Events::FindApparentHorizon<HorizonMetavars>>
    : std::true_type {};
template <typename HorizonMetavars, typename Tensors,
          typename NonTensorComputeTagsList>
struct RunsOnElements<ah::Events::FindCommonHorizon<HorizonMetavars, Tensors,
                                                    NonTensorComputeTagsList>>
    : std::true_type {};
template <size_t Dim, typename Fields, typename NonTensorComputeTags,
          typename ArraySectionIdTag>
struct RunsOnElements<::dg::Events::ObserveFields<
    Dim, Fields, NonTensorComputeTags, ArraySectionIdTag>> : std::true_type {};
template <typename Fields, typename NonTensorComputeTags,
          typename ArraySectionIdTag, typename OptionName>
struct RunsOnElements<::Events::ObserveNorms<Fields, NonTensorComputeTags,
                                             ArraySectionIdTag, OptionName>>
    : std::true_type {};
template <typename System, typename VariablesTags>
struct RunsOnElements<::Events::ObserveTimeStep<System, VariablesTags>>
    : std::true_type {};
template <typename System>
struct RunsOnElements<::dg::Events::ObserveTimeStepVolume<System>>
    : std::true_type {};
template <size_t Dim, typename Fields, typename NonTensorComputeTags>
struct RunsOnElements<
    ::Events::ErrorIfDataTooBig<Dim, Fields, NonTensorComputeTags>>
    : std::true_type {};
template <size_t Dim, typename InterpolationTargetTag, typename SourceVarTags>
struct RunsOnElements<intrp::Events::InterpolateWithoutInterpComponent<
    Dim, InterpolationTargetTag, SourceVarTags>> : std::true_type {};
/// \endcond

/// Whether `T` is an `ah::Events::FindApparentHorizon` (also as the events of
/// control systems wrap it), whose data patches can compute on the device (see
/// `EventActions_detail::find_horizons_on_device`)
template <typename T>
struct IsHorizonFind : std::false_type {};
/// \cond
template <typename T>
struct IsHorizonFind<NonFactoryCreatableWrapper<T>> : IsHorizonFind<T> {};
template <typename HorizonMetavars>
struct IsHorizonFind<ah::Events::FindApparentHorizon<HorizonMetavars>>
    : std::true_type {};
/// \endcond

/// The events that the elements of a patch run at the times of dense
/// triggers, on their DataBox with the dense output (a subset of
/// `RunsOnElements`)
template <typename T>
struct RunsDenseOnElements : std::false_type {};
/// \cond
template <typename T>
struct RunsDenseOnElements<NonFactoryCreatableWrapper<T>>
    : RunsDenseOnElements<T> {};
template <typename HorizonMetavars>
struct RunsDenseOnElements<ah::Events::FindApparentHorizon<HorizonMetavars>>
    : std::true_type {};
template <size_t Dim, typename Fields, typename NonTensorComputeTags,
          typename ArraySectionIdTag>
struct RunsDenseOnElements<::dg::Events::ObserveFields<
    Dim, Fields, NonTensorComputeTags, ArraySectionIdTag>> : std::true_type {};
template <typename Fields, typename NonTensorComputeTags,
          typename ArraySectionIdTag, typename OptionName>
struct RunsDenseOnElements<::Events::ObserveNorms<
    Fields, NonTensorComputeTags, ArraySectionIdTag, OptionName>>
    : std::true_type {};
template <size_t Dim, typename InterpolationTargetTag, typename SourceVarTags>
struct RunsDenseOnElements<intrp::Events::InterpolateWithoutInterpComponent<
    Dim, InterpolationTargetTag, SourceVarTags>> : std::true_type {};
/// \endcond

/// The events of the executable that the elements of a patch run (see
/// `RunsOnElements`)
template <typename Metavariables>
using events_on_elements = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    RunsOnElements<tmpl::_1>>;

/// The events that a patch runs once for all its elements, on its own
/// DataBox: events that reduce over the members of the parallel component
/// that runs them, to which each patch contributes once (e.g.
/// `control_system::CleanFunctionsOfTime`, which deletes old data of the
/// functions of time once all members reached the time)
template <typename T>
struct RunsOnPatch : std::false_type {};
/// \cond
template <>
struct RunsOnPatch<control_system::CleanFunctionsOfTime> : std::true_type {};
/// \endcond

/// The events of the executable that a patch runs once (see `RunsOnPatch`)
template <typename Metavariables>
using events_on_patch = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    RunsOnPatch<tmpl::_1>>;

/*!
 * \brief Whether `EventType` reduces a value of each element over the members
 * of the parallel component that runs it (e.g. the maxima of the constraints
 * in `gh::bbh::Events::CheckConstraintThresholds`), which it defines by
 * `element_reduction_type`.
 *
 * \details A patch combines the values of all its elements and contributes
 * once. The event provides
 * - `static element_reduction_type element_value(const ObservationBox& box)`,
 *   the value of an element from the `ObservationBox` of its DataBox (with
 *   the event's `compute_tags_for_observation_box`),
 * - `static void combine(gsl::not_null<element_reduction_type*> result, const
 *   element_reduction_type& value)`, which combines the `value` of an element
 *   into the `result`, starting from a value-initialized
 *   `element_reduction_type`, and
 * - `static void contribute(Parallel::GlobalCache<Metavariables>& cache, const
 *   Sender& sender, double time, const element_reduction_type& value)`, which
 *   contributes the combined `value` with the proxy `sender` of the member at
 *   the `time`.
 */
template <typename EventType>
concept ReducesOverElements =
    requires { typename EventType::element_reduction_type; };

namespace EventsOnElements_detail {
template <typename EventType>
struct IsReductionOverElements
    : std::bool_constant<ReducesOverElements<EventType>> {};
}  // namespace EventsOnElements_detail

/// The events of the executable that reduce over the elements (see
/// `ReducesOverElements`)
template <typename Metavariables>
using reduction_events = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    EventsOnElements_detail::IsReductionOverElements<tmpl::_1>>;

/// The horizon finds of the executable (see `IsHorizonFind`)
template <typename Metavariables>
using horizon_find_events = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    IsHorizonFind<tmpl::_1>>;

/// Whether `T` is an `Events::ObserveNorms`
template <typename T>
struct IsObserveNorms : std::false_type {};
/// \cond
template <typename Fields, typename NonTensorComputeTags,
          typename ArraySectionIdTag, typename OptionName>
struct IsObserveNorms<::Events::ObserveNorms<Fields, NonTensorComputeTags,
                                             ArraySectionIdTag, OptionName>>
    : std::true_type {};
/// \endcond

/// The `ObserveNorms` events of the executable
template <typename Metavariables>
using observe_norms_events = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    IsObserveNorms<tmpl::_1>>;

/// Whether `T` is a `dg::Events::ObserveFields`
template <typename T>
struct IsObserveFields : std::false_type {};
/// \cond
template <size_t VolumeDim, typename Tensors, typename NonTensorComputeTags,
          typename ArraySectionIdTag>
struct IsObserveFields<::dg::Events::ObserveFields<
    VolumeDim, Tensors, NonTensorComputeTags, ArraySectionIdTag>>
    : std::true_type {};
/// \endcond

/// The `ObserveFields` events of the executable
template <typename Metavariables>
using observe_fields_events = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    IsObserveFields<tmpl::_1>>;

/// Whether `T` is an `intrp::Events::InterpolateWithoutInterpComponent`,
/// which patches run on only the elements that contain target points (see
/// `elements_with_points`)
template <typename T>
struct IsInterpolationEvent : std::false_type {};
/// \cond
template <typename T>
struct IsInterpolationEvent<NonFactoryCreatableWrapper<T>>
    : IsInterpolationEvent<T> {};
template <size_t Dim, typename InterpolationTargetTag, typename SourceVarTags>
struct IsInterpolationEvent<intrp::Events::InterpolateWithoutInterpComponent<
    Dim, InterpolationTargetTag, SourceVarTags>> : std::true_type {
  using target_tag = InterpolationTargetTag;
};
/// \endcond

/// The interpolation events of the executable (see `IsInterpolationEvent`)
template <typename Metavariables>
using interpolation_events = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    IsInterpolationEvent<tmpl::_1>>;

/// Whether `T` is an `Events::ObserveTimeStep`
template <typename T>
struct IsObserveTimeStep : std::false_type {};
/// \cond
template <typename System, typename VariablesTags>
struct IsObserveTimeStep<::Events::ObserveTimeStep<System, VariablesTags>>
    : std::true_type {};
/// \endcond

/// The `ObserveTimeStep` events of the executable, which a patch contributes
/// to once for all its elements, since they step together (see
/// `Actions::RunEventsAndTriggers`)
template <typename Metavariables>
using observe_time_step_events = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    IsObserveTimeStep<tmpl::_1>>;

/// Whether `EventType` integrates tensors over the volume of the elements
/// (e.g. `control_system::measurements::VolumeIntegralsEvent`), which it
/// defines by the compute tags `volume_integrand_tags`
template <typename EventType>
concept IntegratesOverVolume =
    requires { typename EventType::volume_integrand_tags; };

namespace EventsOnElements_detail {
template <typename EventType>
struct IsVolumeIntegralsEvent
    : std::bool_constant<IntegratesOverVolume<EventType>> {};

template <typename EventType>
struct get_observation_compute_tags {
  using type = typename EventType::compute_tags_for_observation_box;
};

// Whether the DataBox of the elements (see `Patch::make_element_box`) has the
// item of the `ComputeTag` or one of its subitems, e.g. the geometry for
// observations, which the events then don't compute again
//
// (A partial specialization rather than a lambda in the template argument,
// since nvcc's front end crashes on the lambda.)
template <typename ElementBox, typename Subitems>
struct any_in_element_box;

template <typename ElementBox, typename... Subitems>
struct any_in_element_box<ElementBox, tmpl::list<Subitems...>>
    : std::bool_constant<(false or ... or
                          db::tag_is_retrievable_v<Subitems, ElementBox>)> {};

template <typename ComputeTag, typename ElementBox>
struct in_element_box
    : std::bool_constant<
          db::tag_is_retrievable_v<typename ComputeTag::base, ElementBox> or
          any_in_element_box<ElementBox,
                             typename db::Subitems<ComputeTag>::type>::value> {
};

// Whether `event` is of one of the `EventTypes`
template <typename EventTypes>
bool is_one_of(const Event& event) {
  bool result = false;
  tmpl::for_each<EventTypes>(
      [&]<typename EventType>(tmpl::type_<EventType> /*meta*/) {
        result = result or dynamic_cast<const EventType*>(&event) != nullptr;
      });
  return result;
}
}  // namespace EventsOnElements_detail

/// The events of the executable that integrate tensors over the volume of the
/// elements (see `IntegratesOverVolume`)
template <typename Metavariables>
using volume_integrals_events = tmpl::filter<
    tmpl::at<typename Metavariables::factory_creation::factory_classes, Event>,
    EventsOnElements_detail::IsVolumeIntegralsEvent<tmpl::_1>>;

/// The compute tags of the `ObservationBox` of the events that run on the
/// elements or reduce over them, as `EventsAndTriggers::run_events`
template <typename Metavariables>
using observation_compute_tags = tmpl::remove_duplicates<tmpl::filter<
    tmpl::flatten<tmpl::transform<
        tmpl::append<events_on_elements<Metavariables>,
                     reduction_events<Metavariables>>,
        EventsOnElements_detail::get_observation_compute_tags<tmpl::_1>>>,
    db::is_compute_tag<tmpl::_1>>>;

/// The `observation_compute_tags` of the items that the DataBox
/// `ElementBox` of the elements doesn't have (see `Patch::make_element_box`)
template <typename Metavariables, typename ElementBox>
using element_observation_compute_tags = tmpl::remove_if<
    observation_compute_tags<Metavariables>,
    EventsOnElements_detail::in_element_box<tmpl::_1, tmpl::pin<ElementBox>>>;

/// Whether the `event` is an `ObserveTimeStep` (see
/// `observe_time_step_events`)
template <typename Metavariables>
bool is_observe_time_step(const Event& event) {
  return EventsOnElements_detail::is_one_of<
      observe_time_step_events<Metavariables>>(event);
}

/// Whether the `event` is an interpolation event (see
/// `interpolation_events`)
template <typename Metavariables>
bool is_interpolation_event(const Event& event) {
  return EventsOnElements_detail::is_one_of<
      interpolation_events<Metavariables>>(event);
}

/// Whether the elements of a patch run the `event` (see `RunsOnElements`)
template <typename Metavariables>
bool runs_on_elements(const Event& event) {
  return EventsOnElements_detail::is_one_of<events_on_elements<Metavariables>>(
      event);
}

/// Whether a patch runs the `event` once (see `RunsOnPatch`)
template <typename Metavariables>
bool runs_on_patch(const Event& event) {
  return EventsOnElements_detail::is_one_of<events_on_patch<Metavariables>>(
      event);
}

/// Whether the `event` reduces over the elements (see `ReducesOverElements`)
template <typename Metavariables>
bool reduces_over_elements(const Event& event) {
  return EventsOnElements_detail::is_one_of<reduction_events<Metavariables>>(
      event);
}

/// Whether the elements of a patch run the `event` at the times of dense
/// triggers (see `RunsDenseOnElements`)
template <typename Metavariables>
bool runs_dense_on_elements(const Event& event) {
  return EventsOnElements_detail::is_one_of<tmpl::filter<
      events_on_elements<Metavariables>, RunsDenseOnElements<tmpl::_1>>>(event);
}

/// Whether the `event` integrates tensors over the volume of the elements,
/// e.g. a measurement of a control system (see `IntegratesOverVolume`)
template <typename Metavariables>
bool integrates_over_volume(const Event& event) {
  return EventsOnElements_detail::is_one_of<
      volume_integrals_events<Metavariables>>(event);
}

/// The names of the `EventTypes` in the input file, without template
/// arguments and each once
template <typename EventTypes>
std::string event_names() {
  std::vector<std::string> names{};
  tmpl::for_each<EventTypes>(
      [&names]<typename EventType>(tmpl::type_<EventType> /*meta*/) {
        std::string name = pretty_type::name<EventType>();
        name = name.substr(0, name.find('<'));
        if (not alg::found(names, name)) {
          names.push_back(std::move(name));
        }
      });
  std::string result{};
  for (const std::string& name : names) {
    result += (result.empty() ? "" : ", ") + name;
  }
  return result;
}

/// Errors because patches don't run the `event`
template <typename Metavariables>
[[noreturn]] void error_about_unsupported_event(const Event& event) {
  const std::string on_patch =
      event_names<tmpl::append<events_on_patch<Metavariables>,
                               reduction_events<Metavariables>>>();
  ERROR(
      "Patches only run the events Completion, ChangeSlabSize, "
      "ChangeFixedLtsRatio, "
      << event_names<events_on_elements<Metavariables>>()
      << (on_patch.empty() ? std::string{} : ", " + on_patch) << ", but got "
      << pretty_type::get_runtime_type_name(event));
}

/// Errors because patches don't run the `event` at the times of dense
/// triggers (see `error_about_unsupported_event`)
template <typename Metavariables>
[[noreturn]] void error_about_unsupported_dense_event(const Event& event) {
  const std::string dense_events =
      event_names<tmpl::filter<events_on_elements<Metavariables>,
                               RunsDenseOnElements<tmpl::_1>>>();
  const std::string measurements =
      event_names<volume_integrals_events<Metavariables>>();
  ERROR(
      "Patches only run the events Completion, "
      << dense_events
      << (measurements.empty()
              ? std::string{}
              : " and the volume integrals of the measurements " + measurements)
      << " in EventsAndDenseTriggers, but got "
      << pretty_type::get_runtime_type_name(event));
}

/// The events whose triggers fire, sorted by how patches run them (see
/// `triggered_events`)
struct TriggeredEvents {
  /// Whether an `Events::Completion` fired
  bool completed = false;
  /// The events that run on the elements (see `RunsOnElements`)
  std::vector<const Event*> on_elements{};
  /// The events that the patch runs once (see `RunsOnPatch`)
  std::vector<const Event*> on_patch{};
  /// The events that reduce over the elements (see `ReducesOverElements`)
  std::vector<const Event*> reductions_over_elements{};
  /// The `Events::ChangeSlabSize` events
  std::vector<const ::Events::ChangeSlabSize*> slab_size_changes{};
  /// The `dg::Events::ChangeFixedLtsRatio` events
  std::vector<const Event*> fixed_lts_ratio_changes{};
};

/*!
 * \brief The events of `events_and_triggers` whose triggers fire on the
 * `box`, sorted by how patches run them.
 *
 * \details All events and triggers are checked whether or not they fire, so
 * that a run fails early: patches only run `Events::Completion`,
 * `Events::ChangeSlabSize`, `dg::Events::ChangeFixedLtsRatio`, the events
 * that run on the elements (see `RunsOnElements`) or once on the patch (see
 * `RunsOnPatch`), and those that reduce over the elements (see
 * `ReducesOverElements`), and they run the events at the first substep of a
 * step, so `Triggers::OnSubsteps` is an error too.
 */
template <typename Metavariables, typename DbTagsList>
TriggeredEvents triggered_events(const EventsAndTriggers& events_and_triggers,
                                 const db::DataBox<DbTagsList>& box) {
  using ChangeFixedLtsRatio =
      ::dg::Events::ChangeFixedLtsRatio<Metavariables::volume_dim>;
  TriggeredEvents result{};
  events_and_triggers.for_each_trigger_and_events([&](const Trigger& trigger,
                                                      const auto& events) {
    if (dynamic_cast<const ::Triggers::OnSubsteps*>(&trigger) != nullptr) {
      ERROR("Patches don't support OnSubsteps triggers.");
    }
    for (const auto& event : events) {
      if (dynamic_cast<const ::Events::Completion*>(event.get()) == nullptr and
          dynamic_cast<const ::Events::ChangeSlabSize*>(event.get()) ==
              nullptr and
          dynamic_cast<const ChangeFixedLtsRatio*>(event.get()) == nullptr and
          not runs_on_elements<Metavariables>(*event) and
          not runs_on_patch<Metavariables>(*event) and
          not reduces_over_elements<Metavariables>(*event)) {
        error_about_unsupported_event<Metavariables>(*event);
      }
    }
    if (not trigger.is_triggered(box)) {
      return;
    }
    for (const auto& event : events) {
      if (dynamic_cast<const ::Events::Completion*>(event.get()) != nullptr) {
        result.completed = true;
      } else if (const auto* const change_slab_size =
                     dynamic_cast<const ::Events::ChangeSlabSize*>(event.get());
                 change_slab_size != nullptr) {
        result.slab_size_changes.push_back(change_slab_size);
      } else if (dynamic_cast<const ChangeFixedLtsRatio*>(event.get()) !=
                 nullptr) {
        result.fixed_lts_ratio_changes.push_back(event.get());
      } else if (runs_on_patch<Metavariables>(*event)) {
        result.on_patch.push_back(event.get());
      } else if (reduces_over_elements<Metavariables>(*event)) {
        result.reductions_over_elements.push_back(event.get());
      } else {
        result.on_elements.push_back(event.get());
      }
    }
  });
  return result;
}
}  // namespace evolution::patches
