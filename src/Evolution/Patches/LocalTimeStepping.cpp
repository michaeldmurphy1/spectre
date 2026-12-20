// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/LocalTimeStepping.hpp"

#include <cstddef>
#include <cstdint>

#include "DataStructures/TaggedVariant.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Time/LtsMode.hpp"
#include "Time/Slab.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/PrettyType.hpp"

namespace evolution::patches {
template <size_t Dim>
void check_local_time_stepping(const LtsMode lts_mode,
                               const TimeStepper& time_stepper,
                               const PatchTable<Dim>& patch_table) {
  if (lts_mode == LtsMode::Off) {
    for (size_t patch = 0; patch < patch_table.number_of_patches(); ++patch) {
      if (patch_table.step_ratio(patch) != 1) {
        ERROR_NO_TRACE(
            "Step ratios other than 1 (Patches: StepRatios) need local time "
            "stepping (LocalTimeStepping: Conservative).");
      }
    }
    return;
  }
  if (not variants::holds_alternative<TimeSteppers::Tags::VariableOrder>(
          time_stepper.order())) {
    ERROR_NO_TRACE(
        "Patches support local time stepping only with a variable-order time "
        "stepper (e.g. Order: Auto), since the self start of a fixed-order "
        "one would step all elements alike, but got "
        << pretty_type::get_runtime_type_name(time_stepper));
  }
}

TimeDelta patch_time_step(const TimeStepId& time_step_id,
                          const size_t step_ratio) {
  const TimeDelta slab_size = time_step_id.step_time().slab().duration();
  return (time_step_id.time_runs_forward() ? slab_size : -slab_size) /
         TimeDelta::rational_t(static_cast<std::int32_t>(step_ratio), 1);
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)
#define INSTANTIATE(_, data)                             \
  template void check_local_time_stepping(               \
      LtsMode lts_mode, const TimeStepper& time_stepper, \
      const PatchTable<DIM(data)>& patch_table);
GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3))
#undef INSTANTIATE
#undef DIM
}  // namespace evolution::patches
