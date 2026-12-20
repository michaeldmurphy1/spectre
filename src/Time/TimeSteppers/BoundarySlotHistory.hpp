// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "Time/BoundaryHistory.hpp"

/// \cond
class LtsTimeStepper;
class TimeDelta;
class TimeStepId;
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace TimeSteppers {
/// \ingroup TimeSteppersGroup
/// One term \f$c\,C(l, r)\f$ of a local time-stepping boundary
/// correction, where \f$C\f$ is the coupling of the local data in slot
/// \f$l\f$ and the remote data in slot \f$r\f$.
struct BoundarySlotTerm {
  size_t local_slot{};
  size_t remote_slot{};
  double coefficient{};
};

/*!
 * \ingroup TimeSteppersGroup
 * \brief The bookkeeping of a `BoundaryHistory` whose data are stored
 * elsewhere, e.g., in device memory, in numbered slots.
 *
 * The coefficients an `LtsTimeStepper` applies to the couplings of the
 * local and remote boundary data depend only on the times of the
 * history entries.  This class stores the slot of each entry's data in
 * a `BoundaryHistory` and computes the coefficients by calling the
 * time stepper with a coupling that returns a unit vector for each pair
 * of slots, so that
 *
 * \f{equation}{
 *   \sum_{\text{terms}} c\, C(\text{data}_l, \text{data}_r)
 * \f}
 *
 * reproduces `LtsTimeStepper::add_boundary_delta` and
 * `LtsTimeStepper::boundary_dense_output` for any coupling \f$C\f$ (up
 * to roundoff, since the terms are summed in a different order).
 *
 * The slot of an entry is free again once `clean` removes the entry.
 */
class BoundarySlotHistory {
 public:
  /// Add a local or remote entry, returning the slot its data must be
  /// stored in.
  /// @{
  size_t insert_local(const TimeStepId& id, size_t integration_order);
  size_t insert_remote(const TimeStepId& id, size_t integration_order);
  /// @}

  /// The terms of `LtsTimeStepper::add_boundary_delta` for a step of
  /// size \p time_step.
  std::vector<BoundarySlotTerm> boundary_delta(
      const LtsTimeStepper& time_stepper, const TimeDelta& time_step);

  /// The terms of `LtsTimeStepper::boundary_dense_output` at \p time, with
  /// only the remote entries that the time stepper requires for it
  /// (`LtsTimeStepper::neighbor_data_required`), i.e. as an element that
  /// received only those, even if the history has more.
  std::vector<BoundarySlotTerm> dense_output(const LtsTimeStepper& time_stepper,
                                             double time) const;

  /// Remove the entries the time stepper no longer needs
  /// (`LtsTimeStepper::clean_boundary_history`) and free their slots.
  void clean(const LtsTimeStepper& time_stepper);

  /// One more than the largest slot used so far on each side, i.e., the
  /// number of slots the storage of the data needs.
  /// @{
  size_t number_of_local_slots() const { return local_slot_used_.size(); }
  size_t number_of_remote_slots() const { return remote_slot_used_.size(); }
  /// @}

  /// The history, with the slots as data.
  const BoundaryHistory<size_t, size_t, DataVector>& history() const {
    return history_;
  }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

 private:
  template <typename Apply>
  std::vector<BoundarySlotTerm> terms(const Apply& apply);

  BoundaryHistory<size_t, size_t, DataVector> history_{};
  std::vector<bool> local_slot_used_{};
  std::vector<bool> remote_slot_used_{};
};
}  // namespace TimeSteppers
