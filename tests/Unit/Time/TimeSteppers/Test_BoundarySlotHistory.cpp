// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "Framework/TestHelpers.hpp"
#include "Time/BoundaryHistory.hpp"
#include "Time/Slab.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/AdamsBashforth.hpp"
#include "Time/TimeSteppers/AdamsMoultonPc.hpp"
#include "Time/TimeSteppers/BoundarySlotHistory.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Rational.hpp"

namespace {
double local_value(const TimeStepId& id) {
  return std::sin(3.0 * id.substep_time()) + static_cast<double>(id.substep());
}

double remote_value(const TimeStepId& id) {
  return std::cos(2.0 * id.substep_time()) -
         0.5 * static_cast<double>(id.substep());
}

DataVector coupling(const double local, const double remote) {
  return DataVector{local * remote, local - 2.0 * square(remote)};
}

DataVector apply_terms(const std::vector<TimeSteppers::BoundarySlotTerm>& terms,
                       const std::vector<double>& local_slots,
                       const std::vector<double>& remote_slots) {
  DataVector result(2, 0.0);
  for (const auto& term : terms) {
    result += term.coefficient * coupling(local_slots.at(term.local_slot),
                                          remote_slots.at(term.remote_slot));
  }
  return result;
}

void store(const gsl::not_null<std::vector<double>*> slots, const size_t slot,
           const double value) {
  if (slots->size() <= slot) {
    slots->resize(slot + 1);
  }
  (*slots)[slot] = value;
}

struct Side {
  std::map<Rational, Rational> step_changes{};
  std::map<Rational, size_t> order_changes{};
};

// Evolves the boundary histories of a local and a remote element with
// the step sizes and orders of `local` and `remote` (keyed by the slab
// fraction at which they change) and checks that the terms of the slot
// history reproduce `add_boundary_delta` and `boundary_dense_output`
// of the history holding the data.  Dense output is checked at the
// substep `dense_substep` of each step.
void check_pattern(const LtsTimeStepper& stepper, const size_t minimum_order,
                   const size_t dense_substep, Side local, Side remote) {
  const Slab slab(0.0, 1.0);
  const auto make_id = [&](const Rational& fraction) {
    return TimeStepId(true, 0, slab.start() + fraction * slab.duration());
  };
  const auto fraction = [](const TimeStepId& id) {
    return id.step_time().fraction();
  };
  const Approx custom_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);

  TimeSteppers::BoundaryHistory<double, double, DataVector> history{};
  TimeSteppers::BoundarySlotHistory slots{};
  std::vector<double> local_slots{};
  std::vector<double> remote_slots{};

  TimeStepId local_id = make_id(0);
  TimeStepId remote_id = make_id(0);
  TimeDelta local_step{};
  TimeDelta remote_step{};
  size_t local_order = minimum_order;
  size_t remote_order = minimum_order;

  const auto receive = [&](const auto& required) {
    while (required(remote_id)) {
      history.remote().insert(remote_id, remote_order, remote_value(remote_id));
      store(&remote_slots, slots.insert_remote(remote_id, remote_order),
            remote_value(remote_id));
      if (remote_id.substep() == 0) {
        if (const auto change = remote.step_changes.find(fraction(remote_id));
            change != remote.step_changes.end()) {
          remote_step = change->second * slab.duration();
        }
      }
      remote_id = stepper.next_time_id(remote_id, remote_step);
      if (remote_id.substep() == 0) {
        if (const auto change = remote.order_changes.find(fraction(remote_id));
            change != remote.order_changes.end()) {
          remote_order = std::max(change->second, minimum_order);
        }
      }
    }
  };

  size_t steps = 0;
  while (local_id.slab_number() == 0) {
    history.local().insert(local_id, local_order, local_value(local_id));
    store(&local_slots, slots.insert_local(local_id, local_order),
          local_value(local_id));
    if (local_id.substep() == 0) {
      if (const auto change = local.step_changes.find(fraction(local_id));
          change != local.step_changes.end()) {
        local_step = change->second * slab.duration();
      }
    }

    // Dense output with the remote data the time stepper requires for it, as
    // an element receives it, and from the slots after they also received
    // the data of the whole step
    const double time =
        local_id.step_time().value() + 0.375 * local_step.value();
    std::optional<DataVector> expected_dense{};
    if (local_id.substep() == dense_substep) {
      receive([&](const TimeStepId& id) {
        return stepper.neighbor_data_required(time, id);
      });
      expected_dense.emplace(2, 0.0);
      stepper.boundary_dense_output(make_not_null(&*expected_dense), history,
                                    time, coupling);
    }
    const TimeStepId next_id = stepper.next_time_id(local_id, local_step);
    receive([&](const TimeStepId& id) {
      return stepper.neighbor_data_required(next_id, id);
    });
    if (expected_dense.has_value()) {
      CHECK_ITERABLE_CUSTOM_APPROX(
          apply_terms(slots.dense_output(stepper, time), local_slots,
                      remote_slots),
          *expected_dense, custom_approx);
    }
    DataVector expected(2, 0.0);
    stepper.add_boundary_delta(make_not_null(&expected), history, local_step,
                               coupling);
    CHECK_ITERABLE_CUSTOM_APPROX(
        apply_terms(slots.boundary_delta(stepper, local_step), local_slots,
                    remote_slots),
        expected, custom_approx);

    local_id = next_id;
    if (local_id.substep() == 0) {
      if (const auto change = local.order_changes.find(fraction(local_id));
          change != local.order_changes.end()) {
        local_order = std::max(change->second, minimum_order);
      }
    }
    stepper.clean_boundary_history(make_not_null(&history));
    slots.clean(stepper);
    CHECK(slots.history().local().size() == history.local().size());
    CHECK(slots.history().remote().size() == history.remote().size());
    if (++steps % 7 == 0) {
      slots = serialize_and_deserialize(slots);
    }
  }
  CHECK(local_id == remote_id);
  // Slots are reused once the stepper no longer needs their data.
  CHECK(slots.number_of_local_slots() <= 2 * 8 + 4);
  CHECK(slots.number_of_remote_slots() <= 2 * 8 * 4 + 4);
}

void check_stepper(const LtsTimeStepper& stepper, const size_t minimum_order,
                   const size_t dense_substep) {
  // Orders rise to 4, as with a VariableOrderAlgorithm.
  const std::map<Rational, size_t> ramp{
      {{1, 16}, 2}, {{2, 16}, 3}, {{3, 16}, 4}};
  const auto constant_step = [&ramp](const Rational& step) {
    return Side{.step_changes = {{0, step}}, .order_changes = ramp};
  };
  // Remote steps 4x smaller.
  check_pattern(stepper, minimum_order, dense_substep, constant_step({1, 16}),
                constant_step({1, 64}));
  // Local steps 2x smaller.
  check_pattern(stepper, minimum_order, dense_substep, constant_step({1, 32}),
                constant_step({1, 16}));
  // Equal steps.
  check_pattern(stepper, minimum_order, dense_substep, constant_step({1, 16}),
                constant_step({1, 16}));
  // Step and order changes on both sides (the order changes by at most
  // one per step, as with a VariableOrderAlgorithm)
  check_pattern(stepper, minimum_order, dense_substep,
                Side{.step_changes = {{0, {1, 16}}, {{2, 16}, {1, 32}}},
                     .order_changes = {{{1, 16}, 2},
                                       {{2, 16}, 3},
                                       {{5, 32}, 4},
                                       {{6, 32}, 5},
                                       {{8, 32}, 4},
                                       {{24, 32}, 5},
                                       {{25, 32}, 4},
                                       {{26, 32}, 3}}},
                Side{.step_changes = {{0, {1, 16}}, {{10, 16}, {1, 64}}},
                     .order_changes = {{{1, 16}, 2},
                                       {{2, 16}, 3},
                                       {{5, 16}, 4},
                                       {{6, 16}, 5},
                                       {{7, 16}, 6},
                                       {{8, 16}, 5},
                                       {{9, 16}, 4},
                                       {{41, 64}, 5},
                                       {{43, 64}, 4},
                                       {{44, 64}, 3}}});
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Time.TimeSteppers.BoundarySlotHistory",
                  "[Unit][Time]") {
  check_stepper(TimeSteppers::AdamsBashforth(std::nullopt), 1, 0);
  // The monotonic stepper's dense output comes before the predictor,
  // the other one's after it.
  check_stepper(TimeSteppers::AdamsMoultonPc<true>(std::nullopt), 2, 0);
  check_stepper(TimeSteppers::AdamsMoultonPc<false>(std::nullopt), 2, 1);
}
