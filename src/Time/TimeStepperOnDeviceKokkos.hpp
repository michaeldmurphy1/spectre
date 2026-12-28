// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedVariant.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/SelfStart.hpp"
#include "Time/StepperErrorEstimate.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/HistoryCoefficientsKokkos.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace TimeSteppers {
namespace TimeStepperOnDevice_detail {
// All data of the batch as the history data of a single element. The history
// only combines the data of its records point by point, so it doesn't depend
// on the layout of the batch, and the padding of the layout holds zeros.
template <typename TagsList>
HistoryBatchView<> as_history_batch(const PatchVariables<TagsList>& batch) {
  return HistoryBatchView<>(
      batch.view().data(),
      Kokkos::LayoutStride(batch.span(), 1, 1, batch.span()));
}

template <typename TagsList>
void check_sizes(const DeviceHistory<>& history,
                 const PatchVariables<TagsList>& batch) {
  ASSERT(history.number_of_values() == batch.span() and
             history.number_of_elements() == 1,
         "The history holds " << history.number_of_values() << " values of "
                              << history.number_of_elements()
                              << " elements, but the batch spans "
                              << batch.span()
                              << " values (see `history_for_batches`).");
}
}  // namespace TimeStepperOnDevice_detail

/*!
 * \ingroup TimeSteppersGroup
 * \brief The number of values of a `DeviceHistory` of the batches of
 * `number_of_elements` elements with `number_of_grid_points` grid points each
 * and the components of `TagsList` (`PatchVariables`).
 *
 * \details The history holds all data of each batch (its `span()`, including
 * the padding between components) as the data of a single element (see
 * `DeviceHistory`). All batches whose data the history records or updates
 * must have the same shape. With a single element, the
 * error estimates of `update_u_on_device` are those of the whole batch.
 */
template <typename TagsList>
size_t history_values_of_batches(const size_t number_of_grid_points,
                                 const size_t number_of_elements) {
  return PatchVariables_detail::strides(
             PatchLayout::Flat, number_of_grid_points,
             PatchVariables<TagsList>::number_of_independent_components,
             number_of_elements)
      .span;
}

/*!
 * \ingroup TimeSteppersGroup
 * \brief Records the variables `vars` and their time derivatives `dt_vars` of
 * a batch of elements in the time stepper history, like
 * `RecordTimeStepperData` does for each element.
 *
 * The `history` must hold the data of the elements of the batch (see
 * `DeviceHistory`). The data is copied on the device, asynchronously in `exec`.
 */
template <typename VarsTags, typename DtVarsTags>
void record_on_device(const Kokkos::DefaultExecutionSpace& exec,
                      const gsl::not_null<DeviceHistory<>*> history,
                      const TimeStepId& time_step_id,
                      const PatchVariables<VarsTags>& vars,
                      const PatchVariables<DtVarsTags>& dt_vars) {
  TimeStepperOnDevice_detail::check_sizes(*history, vars);
  TimeStepperOnDevice_detail::check_sizes(*history, dt_vars);
  const auto record = history->insert(exec, time_step_id, true);
  Kokkos::deep_copy(exec, record.value,
                    TimeStepperOnDevice_detail::as_history_batch(vars));
  Kokkos::deep_copy(exec, record.derivative,
                    TimeStepperOnDevice_detail::as_history_batch(dt_vars));
}

/*!
 * \ingroup TimeSteppersGroup
 * \brief The derivative of a `record` of a `DeviceHistory` (see
 * `DeviceHistory::insert`) as a batch of the variables `DtVarsTags` with the
 * shape of the batch `vars`, so that the time derivative can be
 * computed in place.
 *
 * \details This avoids the copy of the derivative in `record_on_device`: insert
 * the record, compute the time derivative into the returned batch and copy the
 * value with `record_value_on_device`. The batch refers to the storage of the
 * history without owning it. It is valid until the history next grows, i.e.
 * at most until the next `DeviceHistory::insert`.
 */
template <typename DtVarsTags, typename VarsTags>
PatchVariables<DtVarsTags> derivative_batch(
    const DeviceHistory<>::RecordView& record,
    const PatchVariables<VarsTags>& vars) {
  static_assert(PatchVariables<DtVarsTags>::number_of_independent_components ==
                    PatchVariables<VarsTags>::number_of_independent_components,
                "The derivatives must have the components of the variables.");
  const auto& derivative = record.derivative;
  ASSERT(derivative.extent(0) == vars.span() and derivative.extent(1) == 1 and
             derivative.stride(0) == 1,
         "The record holds "
             << derivative.extent(0) << " values of " << derivative.extent(1)
             << " elements, but the variables span " << vars.span()
             << " values.");
  return PatchVariables<DtVarsTags>{derivative.data(),
                                    vars.number_of_grid_points(),
                                    vars.number_of_elements()};
}

/*!
 * \ingroup TimeSteppersGroup
 * \brief Copies the variables `vars` of a batch of elements into the value of
 * a `record` of a `DeviceHistory` (see `DeviceHistory::insert`),
 * asynchronously in `exec`.
 *
 * \details With `derivative_batch`, this records the data like
 * `record_on_device` with the time derivative computed in place.
 */
template <typename VarsTags>
void record_value_on_device(const Kokkos::DefaultExecutionSpace& exec,
                            const DeviceHistory<>::RecordView& record,
                            const PatchVariables<VarsTags>& vars) {
  const auto value = TimeStepperOnDevice_detail::as_history_batch(vars);
  ASSERT(record.value.extent(0) == value.extent(0) and
             record.value.extent(1) == value.extent(1),
         "The record holds "
             << record.value.extent(0) << " values of "
             << record.value.extent(1) << " elements, but the batch has "
             << value.extent(0) << " values of " << value.extent(1)
             << " elements.");
  Kokkos::deep_copy(exec, record.value, value);
}

namespace TimeStepperOnDevice_detail {
// Adds the `new_errors` of the elements to their `errors`, as `UpdateU`
inline void record_stepper_errors(
    const gsl::not_null<
        std::vector<std::array<std::optional<StepperErrorEstimate>, 2>>*>
        errors,
    const std::vector<std::optional<StepperErrorEstimate>>& new_errors) {
  // The history holds the batch as a single element (see
  // `history_values_of_batches`), so its estimate is that of all elements
  for (size_t e = 0; e < errors->size(); ++e) {
    const auto& new_error = new_errors[new_errors.size() == 1 ? 0 : e];
    auto& element_errors = (*errors)[e];
    if (new_error.has_value()) {
      // Save the previous error if there was one, but not if this is a retry
      // of the same step.
      if (element_errors[1].has_value() and
          element_errors[1]->step_time != new_error->step_time) {
        element_errors[0] = element_errors[1];
      }
      element_errors[1].emplace(*new_error);
    }
  }
}
}  // namespace TimeStepperOnDevice_detail

/*!
 * \ingroup TimeSteppersGroup
 * \brief Updates the variables `vars` of a batch of elements with the time
 * stepper history, like `UpdateU` does for each element.
 *
 * As in `UpdateU`, nothing is done on a step that is unused in the self-start
 * procedure, and the `errors` of each element hold the error estimates of the
 * current and the previous step (if `error_estimates_enabled`). The `history`
 * must hold the data of the batch (see `history_values_of_batches`), so the
 * estimate of each element is that of the whole batch, i.e. the largest of its
 * elements, which is what the step of the elements, shared with global time
 * stepping, depends on.
 *
 * The update is written to `vars` on the device in `exec`. With error
 * estimates, this waits for `exec` to complete, since the estimates are needed
 * on the host, unless `pending` is given: then the estimates are copied to it
 * without waiting, and `record_pending_stepper_errors` adds them to the
 * `errors` after the device was waited for (before the next update). The
 * coefficients are passed to the kernel through
 * `DeviceHistory::step_coefficients_parameters()`, so the device must have
 * been waited for since the last update of this `history` (see
 * `DeviceParameters`), e.g. once per substep.
 */
template <typename VarsTags>
void update_u_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<VarsTags>*> vars,
    const gsl::not_null<
        std::vector<std::array<std::optional<StepperErrorEstimate>, 2>>*>
        errors,
    const gsl::not_null<DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id, const TimeDelta& time_step,
    const bool error_estimates_enabled,
    const StepperErrorTolerances& stepper_tolerances,
    PendingStepperErrors<>* const pending = nullptr) {
  if (::SelfStart::step_unused(time_step_id, next_time_step_id)) {
    return;
  }
  TimeStepperOnDevice_detail::check_sizes(*history, *vars);
  const auto result = TimeStepperOnDevice_detail::as_history_batch(*vars);
  if (not error_estimates_enabled) {
    apply_step_coefficients_on_device(
        exec, result, history->device_view(),
        time_stepper.step_coefficients(history->times(), time_step),
        StepperErrorTolerances{}, history->step_coefficients_parameters());
    return;
  }
  // As in `UpdateU`, variable-order h-refinement needs low-order error
  // estimates.
  StepperErrorTolerances tolerances = stepper_tolerances;
  if (tolerances.estimates != StepperErrorTolerances::Estimates::None and
      variants::holds_alternative<TimeSteppers::Tags::VariableOrder>(
          time_stepper.order()) and
      (history->bookkeeping().back().time_step_id.step_time() + time_step)
          .is_at_slab_boundary()) {
    tolerances.estimates = StepperErrorTolerances::Estimates::AllOrders;
  }
  const auto new_errors = apply_step_coefficients_on_device(
      exec, result, history->device_view(),
      time_stepper.step_coefficients(history->times(), time_step, tolerances),
      tolerances, history->step_coefficients_parameters(), pending);
  errors->resize(vars->number_of_elements());
  TimeStepperOnDevice_detail::record_stepper_errors(errors, new_errors);
}

/*!
 * \ingroup TimeSteppersGroup
 * \brief Add the error estimates of an earlier `update_u_on_device` that
 * `pending` holds to the `errors` of the elements, as that call would have
 * without `pending`. The device must have been waited for since.
 */
inline void record_pending_stepper_errors(
    const gsl::not_null<
        std::vector<std::array<std::optional<StepperErrorEstimate>, 2>>*>
        errors,
    const gsl::not_null<PendingStepperErrors<>*> pending) {
  if (pending->pending) {
    TimeStepperOnDevice_detail::record_stepper_errors(
        errors, take_pending_stepper_errors(pending));
  }
}

/*!
 * \ingroup TimeSteppersGroup
 * \brief Dense output of the variables of a batch of elements at `time`, like
 * `TimeStepper::dense_update_u` for each element.
 *
 * Returns false if dense output is not possible yet, as `dense_update_u`
 * does. Unlike `dense_update_u`, this also sets `vars` to the value at the
 * start of the step. The result is written to `vars` on the device in `exec`.
 * The coefficients are passed to the kernel through
 * `DeviceHistory::dense_output_parameters()`, so the device must have been
 * waited for since the last dense output of this `history` (see
 * `DeviceParameters`), e.g. because its result was copied to the host.
 */
template <typename VarsTags>
bool dense_update_u_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<VarsTags>*> vars,
    const gsl::not_null<DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const double time) {
  TimeStepperOnDevice_detail::check_sizes(*history, *vars);
  const auto coefficients =
      time_stepper.dense_output_coefficients(history->times(), time);
  if (not coefficients.has_value()) {
    return false;
  }
  const auto result = TimeStepperOnDevice_detail::as_history_batch(*vars);
  Kokkos::deep_copy(exec, result, history->step_start_value(time));
  apply_history_linear_combination_on_device(
      exec, result, history->device_view(), *coefficients,
      history->dense_output_parameters());
  return true;
}
}  // namespace TimeSteppers
#endif  // SPECTRE_KOKKOS
