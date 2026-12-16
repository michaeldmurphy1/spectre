// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/PatchGroups.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Evolution/Patches/SavedBatchesKokkos.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/StepperErrorEstimate.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeStepperOnDeviceKokkos.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace PUP {
class er;
}  // namespace PUP
class TimeDelta;
class TimeStepper;
namespace Parallel {
template <typename Metavariables>
class GlobalCache;
}  // namespace Parallel
/// \endcond

namespace evolution::patches {
/*!
 * \brief A group of patches of one method and system (e.g. DG patches of
 * different meshes, see `PatchGroups`) that one member of the
 * `PatchElementArray` evolves, with the state of all its patches in one
 * allocation.
 *
 * \details The state (`state_tags`) of the group is one batch of all grid
 * points of all elements of its patches, as a single element: the patches'
 * elements one patch after the other, each patch a segment of the batch.
 * Each patch works on its segment (a `PatchVariables` that refers to the
 * group's data with the group's component stride), and the group
 * - records the time derivatives of all patches in the time stepper history
 *   and updates their evolved variables at once (one history over the group's
 *   batch, one update kernel),
 * - delivers the notices of the data that its patches exchange with each
 *   other (see `DeviceOutbox`) itself, without messages,
 * - and forwards everything else to its patches.
 *
 * The group has the interface of a patch (see `PatchVariant`), with the
 * elements of all its patches in slot order (those of its first patch, then
 * those of the second, ...). The patches must exchange data with patches of
 * their process only (no remote patches). Not supported yet: dense output and
 * observations on the device (`Patches.ObserveOnDevice`).
 *
 * Prototype switches (environment variables, read at construction):
 * - `SPECTRE_GROUP_POINTWISE` (default 1): fix the conserved variables and
 *   recover the primitive variables of all patches at once (through the
 *   first patch, see `Patch::group_fix_and_recover()`); 0: per patch;
 * - `SPECTRE_GROUP_STREAMS` (default 1): the number of execution space
 *   instances (streams) that the patches' work goes to (patch `s` on
 *   instance `s % N`); the group's own work (time stepper, fixing) is on the
 *   instance of the actions, with stream dependencies between them (see
 *   `make_wait()`).
 *
 * `Patch` must provide `enqueue_send()` and `finish_send()` (the parts of
 * `prepare_send()`), `compute_time_derivative_into()`, `finish_update()`,
 * `apply_filters()`, `group_fix_and_recover()`, `reset_group_statuses()` and
 * `check_group()` (the parts of a substep without the time stepper), and
 * `DtVariables`.
 */
template <typename Patch>
class PatchGroup {
 public:
  using state_tags = typename Patch::state_tags;
  using ElementVariables = typename Patch::ElementVariables;
  using device_observable_sources = typename Patch::device_observable_sources;
  using EvolvedVariables = typename Patch::EvolvedVariables;
  using PrimitiveVariables = typename Patch::PrimitiveVariables;
  using DtVariables = typename Patch::DtVariables;

  PatchGroup() = default;
  PatchGroup(const PatchGroup&) = delete;
  PatchGroup& operator=(const PatchGroup&) = delete;
  PatchGroup(PatchGroup&&) = default;
  PatchGroup& operator=(PatchGroup&&) = default;
  ~PatchGroup() = default;

  /// The group of the `patches`, whose indices in the patch table are
  /// `table_patches`
  PatchGroup(std::vector<Patch> patches, std::vector<size_t> table_patches)
      : patches_(std::move(patches)), table_patches_(std::move(table_patches)) {
    if (patches_.empty() or patches_.size() != table_patches_.size()) {
      ERROR("A group needs patches and their indices in the table, not "
            << patches_.size() << " patches and " << table_patches_.size()
            << " indices");
    }
    if (has_remote_patches()) {
      ERROR(
          "Groups of patches need all patches in one process and "
          "Patches.TreatAllPatchesAsRemote false (a limit of the prototype).");
    }
    for (size_t s = 0; s < patches_.size(); ++s) {
      segment_of_patch_.emplace(table_patches_[s], s);
      const auto& patch_elements = patches_[s].patch_elements();
      first_points_.push_back(total_points_);
      points_per_element_.push_back(
          patch_elements.dg_mesh().number_of_grid_points());
      elements_.push_back(patch_elements.number_of_elements());
      total_points_ += points_per_element_.back() * elements_.back();
      for (size_t slot = 0; slot < patch_elements.number_of_elements();
           ++slot) {
        element_ids_.push_back(patch_elements.element_ids()[slot]);
        slots_.emplace_back(s, slot);
      }
    }
    pointwise_ = group_option("SPECTRE_GROUP_POINTWISE", 1) != 0;
    number_of_streams_ = group_option("SPECTRE_GROUP_STREAMS", 1);
  }

  /// The number of grid points of all elements of the group, i.e. of its
  /// batches of the state
  size_t number_of_grid_points() const { return total_points_; }

  /// The patches of the group, and their indices in the patch table
  const std::vector<Patch>& patches() const { return patches_; }
  const std::vector<size_t>& table_patches() const { return table_patches_; }

  /// The segment of the group's `batch` (with all grid points of the group as
  /// a single element) that holds the elements of the patch `s`
  template <typename Batch>
  Batch segment(const Batch& batch, const size_t s) const {
    ASSERT(batch.number_of_grid_points() == total_points_ and
               batch.number_of_elements() == 1,
           "The batch has " << batch.number_of_grid_points() << " points of "
                            << batch.number_of_elements()
                            << " elements instead of the group's "
                            << total_points_ << " points as one element");
    if (elements_[s] == 0) {
      return Batch{};
    }
    // The address of the segment's first value, without reading the data,
    // which may be in device memory
    double* const first_value =
        Kokkos::subview(batch.view(),
                        Kokkos::make_pair(first_points_[s], total_points_),
                        Kokkos::ALL(), Kokkos::ALL())
            .data();
    return Batch{first_value, points_per_element_[s], elements_[s],
                 batch.strides().component};
  }

  /// The elements of all patches, in slot order
  const std::vector<ElementId<3>>& element_ids() const { return element_ids_; }

  /// The number of grid points of the variables of all elements for events
  size_t total_element_variables_points() const {
    size_t result = 0;
    for (const auto& patch : patches_) {
      result += patch.patch_elements().number_of_elements() *
                patch.element_variables_points();
    }
    return result;
  }

  /// The batches of the state of the group from the states of its patches, in
  /// the order of the patches
  tuples::tagged_tuple_from_typelist<state_tags> combine_states(
      const Kokkos::DefaultExecutionSpace& exec,
      std::vector<tuples::tagged_tuple_from_typelist<state_tags>> states)
      const {
    tuples::tagged_tuple_from_typelist<state_tags> result{};
    tmpl::for_each<state_tags>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
      auto& group_batch = get<Tag>(result);
      group_batch = typename Tag::type{exec, total_points_, 1};
      for (size_t s = 0; s < patches_.size(); ++s) {
        auto destination = segment(group_batch, s);
        deep_copy(exec, make_not_null(&destination), get<Tag>(states[s]));
      }
    });
    exec.fence("PatchGroup::combine_states");
    return result;
  }

  void prepare_send(const Kokkos::DefaultExecutionSpace& exec,
                    const EvolvedVariables& evolved_variables,
                    const PrimitiveVariables& primitives,
                    const TimeStepId& time_step_id,
                    const TimeStepId& next_time_step_id,
                    const ::domain::FunctionsOfTimeMap& functions_of_time) {
    if (number_of_streams_ > 1 and instances_.empty()) {
      instances_ = Kokkos::Experimental::partition_space(
          exec, std::vector<int>(number_of_streams_, 1));
    }
    // The state was last written on `exec`
    wait_for(exec, false);
    // The work of all patches, then one wait for the device
    for (size_t s = 0; s < patches_.size(); ++s) {
      patches_[s].enqueue_send(instance(exec, s), segment(evolved_variables, s),
                               segment(primitives, s), time_step_id,
                               next_time_step_id, functions_of_time);
    }
    for (size_t s = 0; s < patches_.size(); ++s) {
      patches_[s].finish_send(instance(exec, s));
    }
    if (pointwise_) {
      patches_.front().check_group(exec, total_points_);
    }
  }

  /// The notices of the data that the group's patches wrote in the last
  /// `prepare_send()` for the patches of other groups: (reading patch,
  /// writing patch, buffer)
  std::vector<std::tuple<size_t, size_t, size_t>> notices() const {
    std::vector<std::tuple<size_t, size_t, size_t>> result{};
    for (size_t s = 0; s < patches_.size(); ++s) {
      for (const size_t neighbor : patches_[s].device_neighbor_patches()) {
        if (not segment_of_patch_.contains(neighbor)) {
          result.emplace_back(neighbor, table_patches_[s],
                              patches_[s].device_data_buffer());
        }
      }
    }
    return result;
  }

  bool received_all(
      const Tags::DeviceDataInbox::messages_type& device_messages) const {
    for (size_t s = 0; s < patches_.size(); ++s) {
      if (not patches_[s].received_all(notices_for(s, device_messages))) {
        return false;
      }
    }
    return true;
  }
  void receive(const Kokkos::DefaultExecutionSpace& exec,
               const Tags::DeviceDataInbox::messages_type& device_messages) {
    for (size_t s = 0; s < patches_.size(); ++s) {
      patches_[s].receive(exec, notices_for(s, device_messages));
    }
  }
  std::vector<std::pair<size_t, RemoteData>> remote_data() { return {}; }

  void compute_time_derivative(
      const Kokkos::DefaultExecutionSpace& exec,
      const gsl::not_null<EvolvedVariables*> evolved_variables,
      const gsl::not_null<PrimitiveVariables*> /*primitives*/,
      const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeStepId& time_step_id,
      const ::domain::FunctionsOfTimeMap& /*functions_of_time*/) {
    if (pointwise_) {
      patches_.front().reset_group_statuses(exec);
    }
    const auto record = history->insert(exec, time_step_id, true);
    const auto dt_variables =
        TimeSteppers::derivative_batch<typename DtVariables::tags_list>(
            record, *evolved_variables);
    wait_for(exec, false);
    for (size_t s = 0; s < patches_.size(); ++s) {
      patches_[s].compute_time_derivative_into(instance(exec, s),
                                               segment(dt_variables, s));
    }
    TimeSteppers::record_value_on_device(exec, record, *evolved_variables);
  }

  void update_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const gsl::not_null<EvolvedVariables*> evolved_variables,
      const gsl::not_null<PrimitiveVariables*> primitives,
      const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeStepper& time_stepper, const TimeStepId& time_step_id,
      const TimeStepId& next_time_step_id, const TimeDelta& time_step) {
    // The time derivatives of all patches, then one update of all of them
    wait_for(exec, true);
    TimeSteppers::update_u_on_device(
        exec, evolved_variables, make_not_null(&stepper_errors_), history,
        time_stepper, time_step_id, next_time_step_id, time_step, false,
        StepperErrorTolerances{});
    history->clean(time_stepper);
    const bool step_complete = next_time_step_id.substep() == 0;
    wait_for(exec, false);
    for (size_t s = 0; s < patches_.size(); ++s) {
      auto evolved = segment(*evolved_variables, s);
      if (pointwise_) {
        patches_[s].apply_filters(instance(exec, s), make_not_null(&evolved),
                                  step_complete);
      } else {
        auto primitive = segment(*primitives, s);
        patches_[s].finish_update(instance(exec, s), make_not_null(&evolved),
                                  make_not_null(&primitive), step_complete);
      }
    }
    wait_for(exec, true);
    if (pointwise_) {
      // The fixing and recovery of all patches at once
      patches_.front().group_fix_and_recover(exec, evolved_variables,
                                             primitives, true);
    }
  }

  void fix_variables(const Kokkos::DefaultExecutionSpace& exec,
                     const gsl::not_null<EvolvedVariables*> evolved_variables,
                     const gsl::not_null<PrimitiveVariables*> primitives) {
    if (pointwise_) {
      patches_.front().group_fix_and_recover(exec, evolved_variables,
                                             primitives, false);
      return;
    }
    for (size_t s = 0; s < patches_.size(); ++s) {
      auto evolved = segment(*evolved_variables, s);
      auto primitive = segment(*primitives, s);
      patches_[s].fix_variables(exec, make_not_null(&evolved),
                                make_not_null(&primitive));
    }
  }

  void check_last_step(const Kokkos::DefaultExecutionSpace& exec) const {
    for (size_t s = 0; s < patches_.size(); ++s) {
      patches_[s].check_last_step(instance(exec, s));
    }
    if (pointwise_) {
      patches_.front().check_group(exec, total_points_);
    }
  }

  /// One history for the batch of the group
  TimeSteppers::DeviceHistory<> initial_history(
      const TimeStepper& time_stepper) const {
    return patches_.front().patch_elements().initial_history(
        time_stepper,
        TimeSteppers::history_values_of_batches<
            typename EvolvedVariables::tags_list>(total_points_, 1));
  }

  /// @{
  /// Save and restore the state of the group (see `Patch`)
  void save_initial_values(const Kokkos::DefaultExecutionSpace& exec,
                           const EvolvedVariables& evolved_variables,
                           const PrimitiveVariables& primitives) {
    initial_values_.save(exec, evolved_variables, primitives);
  }
  void restore_initial_values(
      const Kokkos::DefaultExecutionSpace& exec,
      const gsl::not_null<EvolvedVariables*> evolved_variables,
      const gsl::not_null<PrimitiveVariables*> primitives) const {
    initial_values_.restore(exec, evolved_variables, primitives);
  }
  void discard_initial_values() { initial_values_.discard(); }
  /// @}

  /// @{
  /// The variables of the elements of all patches for events, in slot order
  std::vector<ElementVariables> element_variables_without_values() const {
    std::vector<ElementVariables> result{};
    for (const auto& patch : patches_) {
      auto variables = patch.element_variables_without_values();
      std::move(variables.begin(), variables.end(), std::back_inserter(result));
    }
    return result;
  }
  std::vector<ElementVariables> element_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      const PrimitiveVariables& primitives) {
    // E.g. the time derivatives are written on the patches' instances
    for (const auto& patch_instance : instances_) {
      patch_instance.fence("PatchGroup::element_variables");
    }
    std::vector<ElementVariables> result{};
    for (size_t s = 0; s < patches_.size(); ++s) {
      auto variables = patches_[s].element_variables(
          exec, segment(evolved_variables, s), segment(primitives, s));
      std::move(variables.begin(), variables.end(), std::back_inserter(result));
    }
    return result;
  }
  /// @}

  template <typename... Args>
  [[noreturn]] bool dense_output(Args&&... /*args*/) {
    ERROR("Groups of patches don't support dense output yet.");
  }
  template <typename... Args>
  [[noreturn]] std::vector<ElementVariables> dense_element_variables(
      Args&&... /*args*/) {
    ERROR("Groups of patches don't support dense output yet.");
  }
  template <typename... Args>
  [[noreturn]] device_observable_sources observable_sources(
      Args&&... /*args*/) {
    ERROR(
        "Groups of patches don't support observations on the device yet; set "
        "Patches.ObserveOnDevice to false.");
  }

  template <typename... Args>
  void prepare_element_boxes(const Args&... args) const {
    for (const auto& patch : patches_) {
      patch.prepare_element_boxes(args...);
    }
  }

  /// Call `function` with the DataBox of the element in `slot` (of the
  /// group), see `Patch::with_element_box`
  template <typename Metavariables, typename Domain, typename Function>
  void with_element_box(Parallel::GlobalCache<Metavariables>& cache,
                        const Domain& domain, const size_t slot,
                        const double time, const TimeStepId& time_step_id,
                        const TimeDelta& time_step, ElementVariables variables,
                        const Function& function) const {
    const auto& [s, patch_slot] = slots_[slot];
    patches_[s].with_element_box(cache, domain, patch_slot, time, time_step_id,
                                 time_step, std::move(variables), function);
  }

  /// Serializes nothing, as patches: the group is rebuilt after a restart
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& /*p*/) {}

 private:
  // The instance of the patch `s`: `exec` with one stream, else its stream
  const Kokkos::DefaultExecutionSpace& instance(
      const Kokkos::DefaultExecutionSpace& exec, const size_t s) const {
    return instances_.empty() ? exec : instances_[s % instances_.size()];
  }
  // With several streams: `exec` waits for the patches' instances
  // (`exec_waits`), or they wait for `exec`
  void wait_for(const Kokkos::DefaultExecutionSpace& exec,
                const bool exec_waits) const {
    for (const auto& patch_instance : instances_) {
      if (exec_waits) {
        make_wait(exec, patch_instance);
      } else {
        make_wait(patch_instance, exec);
      }
    }
  }

  // The notices for the patch `s`: those of its neighbor patches among the
  // `device_messages` (of patches of other groups) and those of its neighbor
  // patches in the group
  Tags::DeviceDataInbox::messages_type notices_for(
      const size_t s,
      const Tags::DeviceDataInbox::messages_type& device_messages) const {
    Tags::DeviceDataInbox::messages_type result{};
    for (const size_t neighbor : patches_[s].device_neighbor_patches()) {
      if (const auto it = segment_of_patch_.find(neighbor);
          it != segment_of_patch_.end()) {
        result.emplace_back(neighbor,
                            patches_[it->second].device_data_buffer());
      } else {
        for (const auto& notice : device_messages) {
          if (notice.first == neighbor) {
            result.push_back(notice);
          }
        }
      }
    }
    return result;
  }

  std::vector<Patch> patches_{};
  std::vector<size_t> table_patches_{};
  std::unordered_map<size_t, size_t> segment_of_patch_{};
  std::vector<size_t> first_points_{};
  std::vector<size_t> points_per_element_{};
  std::vector<size_t> elements_{};
  size_t total_points_ = 0;
  std::vector<ElementId<3>> element_ids_{};
  std::vector<std::pair<size_t, size_t>> slots_{};
  SavedBatches<EvolvedVariables, PrimitiveVariables> initial_values_{};
  std::vector<std::array<std::optional<StepperErrorEstimate>, 2>>
      stepper_errors_{};
  bool pointwise_ = true;
  size_t number_of_streams_ = 1;
  std::vector<Kokkos::DefaultExecutionSpace> instances_{};
};

/// Whether `T` is a `PatchGroup`
template <typename T>
constexpr bool is_patch_group = false;
template <typename Patch>
constexpr bool is_patch_group<PatchGroup<Patch>> = true;

/// @{
/*!
 * \brief What the generic actions need from a patch, a `PatchGroup` or a
 * `PatchVariant` of them: the elements in slot order, the number of grid
 * points of the variables of all elements for events, and the notices of the
 * data that the last `prepare_send()` wrote for patches in device memory, as
 * (reading patch, writing patch, buffer), where a patch (not a group) is the
 * `writer`
 */
template <typename Patch>
const std::vector<ElementId<3>>& element_ids(const Patch& patch) {
  if constexpr (requires { patch.element_ids(); }) {
    return patch.element_ids();
  } else {
    return patch.patch_elements().element_ids();
  }
}
template <typename Patch>
size_t total_element_variables_points(const Patch& patch) {
  if constexpr (requires { patch.total_element_variables_points(); }) {
    return patch.total_element_variables_points();
  } else {
    return patch.patch_elements().number_of_elements() *
           patch.element_variables_points();
  }
}
template <typename Patch>
std::vector<std::tuple<size_t, size_t, size_t>> notices(const Patch& patch,
                                                        const size_t writer) {
  if constexpr (requires { patch.notices(writer); }) {
    return patch.notices(writer);
  } else if constexpr (requires { patch.notices(); }) {
    return patch.notices();
  } else {
    std::vector<std::tuple<size_t, size_t, size_t>> result{};
    for (const size_t neighbor : patch.device_neighbor_patches()) {
      result.emplace_back(neighbor, writer, patch.device_data_buffer());
    }
    return result;
  }
}
/// @}
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
