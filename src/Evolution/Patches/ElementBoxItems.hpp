// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/EventsAndDenseTriggers.hpp"
#include "Time/StepChoosers/StepChooser.hpp"
#include "Time/Tags/FixedLtsRatio.hpp"
#include "Time/Tags/HistoryEvolvedVariables.hpp"
#include "Time/Tags/StepperErrors.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::patches {
/// Point the `DataVector`s of `result` into those of `source`, as the
/// observer compute tags do, e.g. for the observation geometry in the
/// DataBoxes of the elements of patches for events (see
/// `Patch::make_element_box`)
template <typename TensorType>
void refer_to(const gsl::not_null<TensorType*> result,
              const TensorType& source) {
  for (size_t i = 0; i < source.size(); ++i) {
    (*result)[i].set_data_ref(
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        make_not_null(&const_cast<DataVector&>(source[i])));
  }
}

/// The items of the DataBoxes of the elements of patches for events (see
/// `Patch::make_element_box`) that are default initialized, as by
/// `Initialization::TimeStepping`. The stepper errors, the history on the host
/// and the local time stepping tags are empty placeholders, since patches keep
/// their history on the device, don't estimate errors and use global time
/// stepping, so the step choosers that use them are an error for patches (see
/// `evolution::patches::Actions::RunEventsAndTriggers`). The time the trigger
/// of a dense event fired before is set while the event runs (see
/// `evolution::patches::Actions::RunEventsAndDenseTriggers`), as
/// `EventsAndDenseTriggers::run_events` does for an element.
template <typename Metavariables>
using element_box_default_initialized_tags = tmpl::push_back<
    ::StepChoosers::step_chooser_simple_tags<Metavariables>,
    ::Tags::StepperErrors<typename Metavariables::system::variables_tag>,
    ::Tags::HistoryEvolvedVariables<
        typename Metavariables::system::variables_tag>,
    ::Tags::FixedLtsRatio, ::Tags::PreviousTriggerTime>;
}  // namespace evolution::patches
