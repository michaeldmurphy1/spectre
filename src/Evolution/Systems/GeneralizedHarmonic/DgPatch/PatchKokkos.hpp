// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchCoreKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ElementBox.hpp"
#include "Evolution/Patches/HostCopyKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/SavedBatchesKokkos.hpp"
#include "Evolution/Patches/TagsKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/DampingFunctionsKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Patches/ObservablesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Patches/ObservationSourcesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/System.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/VolumeTermsKokkos.hpp"
#include "PointwiseFunctions/ConstraintDamping/DampingFunction.hpp"
#include "PointwiseFunctions/ConstraintDamping/GaussianSum.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/StepperErrorEstimate.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/DeviceParametersKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace PUP {
class er;
}  // namespace PUP
class LtsTimeStepper;
class TimeDelta;
class TimeStepId;
class TimeStepper;
template <size_t Dim>
class Domain;
namespace evolution {
class BoundaryCorrection;
}  // namespace evolution
namespace Filters {
template <size_t Dim, typename TagList>
class Filter;
}  // namespace Filters
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
namespace Spectral {
enum class Quadrature : uint8_t;
}  // namespace Spectral
/// \endcond

/// The GH system on DG patches (see `evolution::dg::dg_patch`)
namespace gh::dg_patch {
/// The evolved system of the patches
using System = gh::System<3>;

/// The variables of the DataBox of an element on the host that the DataBoxes
/// of the elements of patches for events hold: the evolved variables and
/// their time derivatives
using element_variables_tags =
    tmpl::list<System::variables_tag,
               db::add_tag_prefix<::Tags::dt, System::variables_tag>>;

/*!
 * \brief The GH evolution of the DG elements of one patch, with all their data
 * on the device.
 *
 * \details A patch steps all its elements together with batched kernels, as
 * the GH executables step their DG elements. Each substep is:
 * 1. `prepare_send()`: update the geometry to the time of the substep,
 *    compute the volume terms of the time derivative (`VolumeTermsOnDevice`)
 *    and the packaged data of the `BoundaryCorrections::UpwindPenalty` on all
 *    faces (`package_data_on_faces_on_device`), and write the data of the
 *    faces with neighbors in other patches into the patch's outboxes;
 * 2. `receive()`: store the notices of the neighbor patches;
 * 3. `compute_time_derivative()`: compute the boundary corrections on all
 *    faces from the neighbors' data, lift them into the volume terms, add the
 *    corrections of the boundary conditions on external boundaries and record
 *    the time derivative in the history;
 * 4. `update_variables()`: update the evolved variables and apply the
 *    spectral filters.
 *
 * The elements, the faces, their exchange with other patches, the boundary
 * conditions, local time stepping and the filters are those of
 * `evolution::dg::dg_patch::DgPatchCore`. Supported are the harmonic and
 * damped harmonic gauges (see `gh::gauges::gauge_on_device()`), damping
 * functions that are sums of Gaussians, the `UpwindPenalty` boundary
 * correction, grid to inertial maps with a device version, and the boundary
 * conditions of `BoundaryFaces::boundary_conditions` on external boundaries,
 * which the host applies (see `evolution::dg::dg_patch::BoundaryFaces`).
 * Anything else is an error.
 */
class Patch
    : public evolution::dg::dg_patch::DgPatchCore<
          packaged_data_tags, evolved_tags_on_device, BoundaryFacesPolicy> {
  using Core = evolution::dg::dg_patch::DgPatchCore<
      packaged_data_tags, evolved_tags_on_device, BoundaryFacesPolicy>;

 public:
  /// @{
  /// The state of the elements, in the DataBox of the patch: the evolved
  /// variables
  using evolved_variables_tag =
      evolution::patches::Tags::Batched<System::variables_tag>;
  using state_tags = tmpl::list<evolved_variables_tag>;
  using EvolvedVariables = typename evolved_variables_tag::type;
  /// @}
  /// Host copies of the variables of an element on the DG grid (see
  /// `element_variables_tags`)
  using ElementVariables =
      tuples::tagged_tuple_from_typelist<element_variables_tags>;
  /// What the patch provides to evaluate observables on the device (see
  /// `observable_sources()`)
  using device_observable_sources =
      patches::DeviceObservableSources<evolved_tags_on_device>;

  Patch() = default;
  Patch(const Patch&) = delete;
  Patch& operator=(const Patch&) = delete;
  Patch(Patch&&) = default;
  Patch& operator=(Patch&&) = default;
  ~Patch() = default;

  /*!
   * \brief Set up the operations of the patch `patch` of `patch_table`.
   *
   * This sets up the `patch_elements()` (with the geometry at the `time`), the
   * faces (with the initial meshes of the non-conforming neighbors, from the
   * `initial_extents` and the `quadrature`), and the time derivative. The
   * `damping_functions` are those of \f$\gamma_0\f$, \f$\gamma_1\f$ and
   * \f$\gamma_2\f$, and the `gauge` is the gauge condition (`std::nullopt`
   * for the harmonic gauge, see `gh::gauges::gauge_on_device()`). The
   * `filters` are the spectral filters of the elements, in slot order, as
   * `evolution::dg::Initialization::SpectralFilters` chooses them. The
   * `external_boundary_conditions` are those of the domain (by block and
   * direction).
   */
  Patch(const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
        const evolution::patches::PatchTable<3>& patch_table, size_t patch,
        const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
        const std::vector<std::array<size_t, 3>>& initial_extents,
        Spectral::Quadrature quadrature, double time,
        const domain::FunctionsOfTimeMap& functions_of_time,
        const evolution::BoundaryCorrection& boundary_correction,
        const std::array<
            const ConstraintDamping::DampingFunction<3, Frame::Grid>*, 3>&
            damping_functions,
        const std::optional<gauges::DampedHarmonicOnDevice>& gauge,
        const std::vector<std::unique_ptr<
            Filters::Filter<3, typename System::variables_tag::tags_list>>>&
            filters,
        const std::vector<DirectionMap<
            3, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>&
            external_boundary_conditions);

  /// The initial state of the elements from their `initial_data` on the
  /// host, on the DG grid, in slot order
  tuples::tagged_tuple_from_typelist<state_tags> initial_state(
      const Kokkos::DefaultExecutionSpace& exec,
      const std::vector<Variables<evolved_tags_on_device>>& initial_data);

  /*!
   * \brief Compute the volume terms of the substep `time_step_id` and the
   * packaged data on the faces, and write the data of the faces into the
   * patch's outboxes for the neighbor patches. (`next_time_step_id` gives
   * whether the substep completes a step.)
   *
   * \details The `functions_of_time` are those of the maps and the damping
   * functions. Waits for the device once.
   */
  void prepare_send(const Kokkos::DefaultExecutionSpace& exec,
                    const EvolvedVariables& evolved_variables,
                    const TimeStepId& time_step_id,
                    const TimeStepId& next_time_step_id,
                    const domain::FunctionsOfTimeMap& functions_of_time);

  /// @{
  /// Take the substep `time_step_id` in two parts (see the class
  /// documentation). Must be called after `prepare_send()` and `receive()` of
  /// the substep.
  void compute_time_derivative(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<EvolvedVariables*> evolved_variables,
      gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeStepId& time_step_id,
      const domain::FunctionsOfTimeMap& functions_of_time);
  void update_variables(const Kokkos::DefaultExecutionSpace& exec,
                        gsl::not_null<EvolvedVariables*> evolved_variables,
                        gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
                        const TimeStepper& time_stepper,
                        const TimeStepId& time_step_id,
                        const TimeStepId& next_time_step_id,
                        const TimeDelta& time_step);
  /// @}

  /// @{
  /// The variables of each element for events: without values (with the right
  /// sizes), or copied from the device on `exec`, which is fenced
  std::vector<ElementVariables> element_variables_without_values() const;
  std::vector<ElementVariables> element_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables);
  /// @}

  /// @{
  /// Dense output at `time` and its variables (see
  /// `fd_patch::Patch::dense_output`)
  bool dense_output(const Kokkos::DefaultExecutionSpace& exec,
                    const EvolvedVariables& evolved_variables,
                    gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
                    const TimeStepper& time_stepper, double time);
  std::vector<ElementVariables> dense_element_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables, double time);
  /// @}

  /// Call `function` with the DataBox of the element in `slot` for events
  /// (see `evolution::dg::dg_patch::make_element_box`), at the `time` of the
  /// substep `time_step_id` with the step `time_step`, holding the
  /// `variables` of the element
  template <typename Metavariables, typename Function>
  void with_element_box(Parallel::GlobalCache<Metavariables>& cache,
                        const Domain<3>& domain, const size_t slot,
                        const double time, const TimeStepId& time_step_id,
                        const TimeDelta& time_step, ElementVariables variables,
                        const Function& function) const {
    const Element<3>& element = patch_elements_.elements()[slot];
    auto element_box = evolution::dg::dg_patch::make_element_box<
        Metavariables, element_variables_tags,
        patches::element_box_compute_tags>(
        cache, element, patch_elements_.slot_meshes()[slot],
        ElementMap<3, Frame::Grid>{element.id(),
                                   domain.blocks()[element.id().block_id()]},
        patch_elements_.grid_to_inertial_map(slot).get_clone(), time,
        time_step_id, time_step, std::move(variables));
    function(element_box);
  }

  /// What the patch provides to evaluate observable tensors of all its
  /// elements on the device at `time` (see
  /// `gh::patches::ObservationSources`), from the state
  /// (`evolved_variables`) or, with `dense_output`, from the last
  /// `dense_output()`
  device_observable_sources observable_sources(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables, bool dense_output, double time,
      const domain::FunctionsOfTimeMap& functions_of_time);

  /// Waits for `exec`. (The GH evolution has no failures to report.)
  static void check_last_step(const Kokkos::DefaultExecutionSpace& exec);

  /// @{
  /// Save and restore the state, e.g. in the self start
  void save_initial_values(const Kokkos::DefaultExecutionSpace& exec,
                           const EvolvedVariables& evolved_variables);
  void restore_initial_values(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<EvolvedVariables*> evolved_variables) const;
  void discard_initial_values();
  /// @}

  /// Take over the state that the deserialized `checkpointed` patch (of the
  /// same elements) kept (see `pup()`), after a restart
  void restore(Patch checkpointed) { Core::restore(std::move(checkpointed)); }

 private:
  // The variables of the elements and the last time derivative, copied to
  // the host on `exec`, which is fenced
  std::vector<ElementVariables> copy_element_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables);

  // Configuration
  std::optional<gauges::DampedHarmonicOnDevice> gauge_{};
  DampingFunctions damping_functions_{};

  // Scratch data
  VolumeTermsOnDevice volume_terms_{};
  // The spatial metric of the observations
  PatchVariables<patches::spatial_metric_tags> spatial_metric_{};
  // The observations on the device
  patches::ObservationSources<evolved_tags_on_device> observations_{};
  evolution::patches::SavedBatches<EvolvedVariables> initial_values_{};
};
}  // namespace gh::dg_patch
#endif  // SPECTRE_KOKKOS
