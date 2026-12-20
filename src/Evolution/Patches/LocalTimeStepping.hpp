// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "Evolution/Patches/PatchTable.hpp"
#include "Time/LtsMode.hpp"

/// \cond
class TimeDelta;
class TimeStepId;
class TimeStepper;
/// \endcond

namespace evolution::patches {
/*!
 * \brief ERRORs if patches don't support the time stepping of the options.
 *
 * \details With local time stepping, the elements of each patch step together
 * at the slab size over the `step_ratio` of the patch (see `PatchTable`), and
 * the faces between patches of different ratios get the boundary corrections
 * of local time stepping. This needs a variable-order time stepper, which
 * starts at its lowest order instead of with a self start: the self start
 * would step all elements alike. Without local time stepping, all ratios must
 * be 1.
 */
template <size_t Dim>
void check_local_time_stepping(LtsMode lts_mode,
                               const TimeStepper& time_stepper,
                               const PatchTable<Dim>& patch_table);

/// The time step of a patch whose elements step at the slab size over
/// `step_ratio`, in the slab of `time_step_id`, in the direction of time
TimeDelta patch_time_step(const TimeStepId& time_step_id, size_t step_ratio);
}  // namespace evolution::patches
