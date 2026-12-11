// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <string>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "Evolution/DgSubcell/Tags/SubcellOptions.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "NumericalAlgorithms/FiniteDifference/DerivativeOrder.hpp"
#include "Parallel/GlobalCache.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/EventsAndTriggers.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/WhenToCheck.hpp"
#include "Time/LtsMode.hpp"
#include "Time/Tags/LtsMode.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/StdHelpers.hpp"

namespace evolution::dg::subcell::fd_patch {
/*!
 * \brief ERRORs if the options of the executable ask for something that FD
 * patches don't support, whatever the evolved system.
 *
 * \details FD patches need:
 * - `AlwaysUseSubcells`, since they assume that the elements that start on
 *   the subcell grid stay there and the others stay on the DG grid (see
 *   `patch_table()`);
 * - the default `NumberOfSubcellPoints` (\f$2N-1\f$ FD grid points per
 *   dimension for \f$N\f$ DG grid points), since the patches compute the
 *   subcell meshes with it (and so do the patch table and the element states
 *   moved between patches);
 * - FD derivative order 2, since the device time derivatives compute only
 *   second-order FD derivatives of the fluxes (no high-order flux
 *   corrections);
 * - global time stepping, since with local time stepping the DG neighbors
 *   would send data at times the patches never reach;
 * - no events in `EventsAndTriggersAtCheckpoints` and `EventsRunAtCleanup`,
 *   since the DG elements would wait forever for the patches in them. (The
 *   actions that run the other events check which ones the patches support,
 *   see `evolution::patches::Actions::RunEventsAndTriggers` and
 *   `evolution::patches::Actions::RunEventsAndDenseTriggers`.)
 *
 * The `box` is that of a patch, with the
 * `evolution::dg::subcell::Tags::SubcellOptions<3>` and the
 * `::Tags::LtsMode`. The `cache` holds the
 * `evolution::dg::Tags::NumberOfSubcellPointsCoefficients`.
 */
template <typename DbTagsList, typename Metavariables>
void check_options(const db::DataBox<DbTagsList>& box,
                   const Parallel::GlobalCache<Metavariables>& cache) {
  const auto& subcell_options =
      db::get<evolution::dg::subcell::Tags::SubcellOptions<3>>(box);
  if (not subcell_options.always_use_subcells()) {
    ERROR("FD patches need AlwaysUseSubcells.");
  }
  if (const auto& coefficients =
          Parallel::get<evolution::dg::Tags::NumberOfSubcellPointsCoefficients>(
              cache);
      coefficients !=
      evolution::dg::auto_number_of_subcell_points_coefficients) {
    ERROR(
        "Patches only support the default NumberOfSubcellPoints (2N-1 FD grid "
        "points per dimension for N DG grid points), but got the coefficients "
        << coefficients);
  }
  if (subcell_options.finite_difference_derivative_order() !=
      ::fd::DerivativeOrder::Two) {
    ERROR("FD patches only support FiniteDifferenceDerivativeOrder: 2, but got "
          << subcell_options.finite_difference_derivative_order());
  }
  if (db::get<::Tags::LtsMode>(box) != LtsMode::Off) {
    ERROR("FD patches don't support local time stepping, but LtsMode is "
          << db::get<::Tags::LtsMode>(box));
  }
  std::vector<std::string> unsupported_events{};
  const auto add_event = [&unsupported_events](const Event& event) {
    unsupported_events.push_back(pretty_type::get_runtime_type_name(event));
  };
  Parallel::get<
      ::Tags::EventsAndTriggers<Triggers::WhenToCheck::AtCheckpoints>>(cache)
      .for_each_event(add_event);
  for (const auto& event : Parallel::get<::Tags::EventsRunAtCleanup>(cache)) {
    add_event(*event);
  }
  if (not unsupported_events.empty()) {
    ERROR(
        "FD patches only run events in EventsAndTriggersAtSteps, "
        "EventsAndTriggersAtSlabs and EventsAndDenseTriggers, but there are "
        "events in EventsAndTriggersAtCheckpoints or EventsRunAtCleanup: "
        << unsupported_events);
  }
}
}  // namespace evolution::dg::subcell::fd_patch
