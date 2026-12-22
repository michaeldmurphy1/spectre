// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/LocalTimeStepping.hpp"

#include <cstddef>

#include "Evolution/Patches/PatchTable.hpp"
#include "Time/LtsMode.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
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
    return;
  }
  if (dynamic_cast<const LtsTimeStepper*>(&time_stepper) == nullptr) {
    ERROR_NO_TRACE(
        "Local time stepping needs a time stepper that supports it (e.g. "
        "AdamsBashforth or AdamsMoultonPc), but got "
        << pretty_type::get_runtime_type_name(time_stepper));
  }
  for (size_t patch = 0; patch < patch_table.number_of_patches(); ++patch) {
    if (patch_table.region(patch) == 0) {
      ERROR_NO_TRACE(
          "With local time stepping, patches hold the elements of one "
          "equal-rate region each, which step together, but the patch "
          << patch
          << " holds elements in none. List all blocks in the regions of the "
             "option Evolution.EqualRateRegions.");
    }
  }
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
