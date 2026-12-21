// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "Evolution/Patches/PatchTable.hpp"
#include "Time/LtsMode.hpp"

/// \cond
class TimeStepper;
/// \endcond

namespace evolution::patches {
/*!
 * \brief ERRORs if patches don't support the time stepping of the options.
 *
 * \details With local time stepping, every patch holds the elements of one
 * equal-rate region (see `PatchTable::region()` and
 * `evolution::dg::EqualRateRegions`), which step together at the slab size
 * over the `::Tags::FixedLtsRatio` of the patch, as the elements of the region
 * do on the host, and the faces between patches of different regions get the
 * boundary corrections of local time stepping. This needs a variable-order
 * time stepper, which starts at its lowest order instead of with a self
 * start: the self start would step all elements alike.
 */
template <size_t Dim>
void check_local_time_stepping(LtsMode lts_mode,
                               const TimeStepper& time_stepper,
                               const PatchTable<Dim>& patch_table);
}  // namespace evolution::patches
