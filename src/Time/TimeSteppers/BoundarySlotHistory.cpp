// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Time/TimeSteppers/BoundarySlotHistory.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <pup.h>
#include <pup_stl.h>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "Time/BoundaryHistory.tpp"
#include "Time/SelfStart.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Utilities/Gsl.hpp"

INSTANTIATE_BOUNDARY_HISTORY_SIDE(size_t)
INSTANTIATE_BOUNDARY_HISTORY(size_t, size_t, DataVector)

namespace TimeSteppers {
namespace {
size_t take_free_slot(const gsl::not_null<std::vector<bool>*> slot_used) {
  const auto free_slot = std::find(slot_used->begin(), slot_used->end(), false);
  const auto slot =
      static_cast<size_t>(std::distance(slot_used->begin(), free_slot));
  if (free_slot == slot_used->end()) {
    slot_used->push_back(true);
  } else {
    *free_slot = true;
  }
  return slot;
}
}  // namespace

size_t BoundarySlotHistory::insert_local(const TimeStepId& id,
                                         const size_t integration_order) {
  const size_t slot = take_free_slot(&local_slot_used_);
  history_.local().insert(id, integration_order, slot);
  return slot;
}

size_t BoundarySlotHistory::insert_remote(const TimeStepId& id,
                                          const size_t integration_order) {
  const size_t slot = take_free_slot(&remote_slot_used_);
  history_.remote().insert(id, integration_order, slot);
  return slot;
}

template <typename Apply>
std::vector<BoundarySlotTerm> BoundarySlotHistory::terms(const Apply& apply) {
  const size_t remote_slots = number_of_remote_slots();
  const size_t pairs = number_of_local_slots() * remote_slots;
  // The cached couplings of an earlier call can have another length.
  history_.clear_coupling_cache();
  const auto unit_vector = [&](const size_t local_slot,
                               const size_t remote_slot) {
    DataVector result(pairs, 0.0);
    result[local_slot * remote_slots + remote_slot] = 1.0;
    return result;
  };
  DataVector coefficients(pairs, 0.0);
  apply(make_not_null(&coefficients), unit_vector);
  std::vector<BoundarySlotTerm> result{};
  for (size_t pair = 0; pair < pairs; ++pair) {
    if (coefficients[pair] != 0.0) {
      result.push_back(
          {pair / remote_slots, pair % remote_slots, coefficients[pair]});
    }
  }
  return result;
}

std::vector<BoundarySlotTerm> BoundarySlotHistory::boundary_delta(
    const LtsTimeStepper& time_stepper, const TimeDelta& time_step) {
  return terms(
      [&](const gsl::not_null<DataVector*> coefficients, const auto& coupling) {
        time_stepper.add_boundary_delta(coefficients, history_, time_step,
                                        coupling);
      });
}

std::vector<BoundarySlotTerm> BoundarySlotHistory::dense_output(
    const LtsTimeStepper& time_stepper, const double time) const {
  // The entries in order, the remote ones only as long as they are required
  // (the entries of the self start, which goes back in time, may remain in
  // the history and are kept, as on the host)
  BoundarySlotHistory required{};
  required.local_slot_used_ = local_slot_used_;
  required.remote_slot_used_ = remote_slot_used_;
  const auto local = history_.local();
  for (size_t step = 0; step < local.size(); ++step) {
    for (size_t substep = 0; substep < local.number_of_substeps(step);
         ++substep) {
      const TimeStepId& id = local[{step, substep}];
      required.history_.local().insert(id, local.integration_order(step),
                                       local.data(id));
    }
  }
  const auto remote = history_.remote();
  for (size_t step = 0; step < remote.size(); ++step) {
    for (size_t substep = 0; substep < remote.number_of_substeps(step);
         ++substep) {
      const TimeStepId& id = remote[{step, substep}];
      if (not ::SelfStart::is_self_starting(id) and
          not time_stepper.neighbor_data_required(time, id)) {
        return required.terms([&](const gsl::not_null<DataVector*> coefficients,
                                  const auto& coupling) {
          time_stepper.boundary_dense_output(coefficients, required.history_,
                                             time, coupling);
        });
      }
      required.history_.remote().insert(id, remote.integration_order(step),
                                        remote.data(id));
    }
  }
  return required.terms(
      [&](const gsl::not_null<DataVector*> coefficients, const auto& coupling) {
        time_stepper.boundary_dense_output(coefficients, required.history_,
                                           time, coupling);
      });
}

void BoundarySlotHistory::clean(const LtsTimeStepper& time_stepper) {
  time_stepper.clean_boundary_history(make_not_null(&history_));
  local_slot_used_.assign(local_slot_used_.size(), false);
  remote_slot_used_.assign(remote_slot_used_.size(), false);
  history_.local().for_each([&](const TimeStepId& /*id*/, const size_t slot) {
    local_slot_used_[slot] = true;
  });
  history_.remote().for_each([&](const TimeStepId& /*id*/, const size_t slot) {
    remote_slot_used_[slot] = true;
  });
}

void BoundarySlotHistory::pup(PUP::er& p) {
  p | history_;
  p | local_slot_used_;
  p | remote_slot_used_;
}
}  // namespace TimeSteppers
