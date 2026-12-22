// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ElementBox.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceExchangeKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceProjectionsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingAndFdFaces.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "Evolution/Patches/HostCopyKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Evolution/Patches/SavedBatchesKokkos.hpp"
#include "Evolution/Patches/TagsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/FdNeighborFacesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/LtsFacesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Reconstructor.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Patches/ElementVariablesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Patches/ObservablesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/CouplingKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Patches/FixingAndRecoveryKokkos.hpp"
#include "Evolution/VariableFixing/LimitLorentzFactor.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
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

/// The GhValenciaDivClean system on DG patches (see
/// `evolution::dg::dg_patch`)
namespace grmhd::GhValenciaDivClean::dg_patch {
using System = patches::System;

/*!
 * \brief The GhValenciaDivClean evolution of the DG elements of one patch, with
 * all their data on the device.
 *
 * \details A patch steps all its elements together with batched kernels, as
 * `EvolveGhValenciaDivClean` steps its DG elements that can't use FD (those
 * in DG-only blocks). Each substep is:
 * 1. `prepare_send()`: update the geometry to the time of the substep,
 *    compute the volume terms of the time derivative
 *    (`VolumeTermsOnDevice`) and the packaged data on all faces
 *    (`package_data_on_faces_on_device`), and write the data of the faces
 *    with neighbors in other patches into the patch's outboxes (see below);
 * 2. `receive()`: store the notices of the neighbor patches;
 * 3. `compute_time_derivative()`: compute the boundary corrections on all
 *    faces from the neighbors' data, lift them into the volume terms and
 *    record the time derivative in the history;
 * 4. `update_variables()`: update the evolved variables, then fix the
 *    conserved variables and recover the primitive variables, fix them to the
 *    atmosphere, limit the Lorentz factor and recompute the conserved
 *    variables, as the host does for DG elements (`TciAndRollback` with its
 *    DG-only mutators, then `FixToAtmosphere`, `LimitLorentzFactor` and
 *    `UpdateConservatives`).
 *
 * Unlike FD patches, which compute their whole time derivative after
 * receiving the neighbors' data, the volume terms are computed before
 * sending, since the packaged data needs them (as an element computes them in
 * `ComputeTimeDerivative`).
 *
 * Elements next to FD elements (of FD patches) exchange their data with them
 * as DG elements do: they send their ghost variables, and the neighbors'
 * packaged data on the faces is reconstructed from the neighbors' ghost cells
 * with the FD `reconstructor` (see `FdNeighborFaces`).
 *
 * All faces with neighbors in other patches (or with neighbors in the patch
 * that need projections) exchange their data with them in device memory
 * (copied between processes, see `evolution::patches::RemoteOutboxes`):
 * conforming faces between DG patches, including h-refined ones
 * (`evolution::dg::dg_patch::DeviceFaceExchange`), faces with FD neighbors
 * (`FdNeighborFaces`), and the faces of non-conforming interfaces
 * (`evolution::dg::dg_patch::DeviceNonconformingFaces`).
 *
 * The state and the operations are split as for FD patches (see
 * `fd_patch::Patch`). Supported are the harmonic and damped harmonic gauges
 * (see `gh::gauges::gauge_on_device()`), damping functions
 * that are sums of Gaussians, the product of the GH `UpwindPenalty` and the
 * GRMHD `Hll` boundary corrections (`BoundaryCorrectionOnDevice`), global
 * time stepping, no spectral filter, and grid to inertial maps with a device
 * version. Anything else is an error.
 */
template <typename OrderedListOfPrimitiveRecoverySchemes>
class Patch {
 public:
  /// @{
  /// The state of the elements, in the DataBox of the patch, as for FD patches
  using evolved_variables_tag =
      evolution::patches::Tags::Batched<System::variables_tag>;
  using primitive_variables_tag =
      evolution::patches::Tags::Batched<System::primitive_variables_tag>;
  using state_tags = tmpl::list<evolved_variables_tag, primitive_variables_tag>;
  using EvolvedVariables = typename evolved_variables_tag::type;
  using PrimitiveVariables = typename primitive_variables_tag::type;
  /// @}
  /// Host copies of the variables of an element on the DG grid, as for FD
  /// patches (see `patches::element_variables_tags`)
  using ElementVariables =
      tuples::tagged_tuple_from_typelist<patches::element_variables_tags>;
  /// What the patch provides to evaluate observables on the device (see
  /// `observable_sources()`)
  using device_observable_sources =
      patches::DeviceObservableSources<typename PrimitiveVariables::tags_list>;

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
   * faces with FD and non-conforming neighbors (with the initial meshes of the
   * neighbors, from the `initial_extents` and the `quadrature`), and the time
   * derivative. The `damping_functions` are those of \f$\gamma_0\f$,
   * \f$\gamma_1\f$ and \f$\gamma_2\f$, and the `gauge` is the gauge
   * condition (`std::nullopt` for the harmonic gauge, see
   * `gh::gauges::gauge_on_device()`). The `filters` are the spectral
   * filters of the elements, in slot order, as
   * `evolution::dg::Initialization::SpectralFilters` chooses them; elements
   * with the same filter are filtered together on the device (see
   * `evolution::dg::dg_patch::DeviceFilter`). The patch exchanges the data of
   * conforming faces with other DG patches in device memory (see
   * `evolution::dg::dg_patch::DeviceFaceExchange`). The
   * `external_boundary_conditions` (by block and direction) are those of the
   * domain; the patch's elements on external boundaries have the conditions
   * of `BoundaryFaces::boundary_conditions` there.
   */
  Patch(const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
        const evolution::patches::PatchTable<3>& patch_table, size_t patch,
        const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
        const std::vector<std::array<size_t, 3>>& initial_extents,
        Spectral::Quadrature quadrature, double time,
        const domain::FunctionsOfTimeMap& functions_of_time,
        const fd::Reconstructor<System>& reconstructor,
        evolution::dg::subcell::fd::ReconstructionMethod reconstruction_method,
        const evolution::BoundaryCorrection& boundary_correction,
        const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
        const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
        const VariableFixing::LimitLorentzFactor& limit_lorentz_factor,
        const ValenciaDivClean::FixConservatives& fix_conservatives,
        const ValenciaDivClean::PrimitiveFromConservativeOptions&
            primitive_from_conservative_options,
        double constraint_damping_parameter,
        const std::array<
            const ConstraintDamping::DampingFunction<3, Frame::Grid>*, 3>&
            damping_functions,
        const std::optional<gh::gauges::DampedHarmonicOnDevice>& gauge,
        const std::vector<std::unique_ptr<
            Filters::Filter<3, typename System::variables_tag::tags_list>>>&
            filters,
        const std::vector<DirectionMap<
            3, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>&
            external_boundary_conditions);

  /// The elements of the patch
  const evolution::dg::dg_patch::DgPatchElements& patch_elements() const {
    return patch_elements_;
  }

  /*!
   * \brief The initial state of the elements from the `initial_data` of each
   * element on the host, on the DG grid, in slot order.
   *
   * \details As for FD patches (see `fd_patch::Patch::initial_state`), the
   * primitive variables are fixed to the atmosphere, their Lorentz factor is
   * limited and the conserved variables are computed, twice. Unlike for FD
   * patches, the primitive variables are recovered from the conserved
   * variables in between, as `subcell::ResizeAndComputePrims` does after the
   * initial TCI for an element on the DG grid. ERRORs if that fails.
   */
  tuples::tagged_tuple_from_typelist<state_tags> initial_state(
      const Kokkos::DefaultExecutionSpace& exec,
      const std::vector<Variables<patches::initial_data_tags>>& initial_data);

  /*!
   * \brief Compute the volume terms of the substep `time_step_id` and the
   * packaged data on the faces, and write the data of the faces into the
   * patch's outboxes for the neighbor patches. (`next_time_step_id` gives
   * whether the substep completes a step.)
   *
   * \details The `functions_of_time` are those of the maps and the damping
   * functions. Waits for the device once, after which it reports failures of
   * the last substep (see `check_last_step()`).
   */
  void prepare_send(const Kokkos::DefaultExecutionSpace& exec,
                    const EvolvedVariables& evolved_variables,
                    const PrimitiveVariables& primitives,
                    const TimeStepId& time_step_id,
                    const TimeStepId& next_time_step_id,
                    const domain::FunctionsOfTimeMap& functions_of_time);

  /// @{
  /// Whether the `device_messages` hold the notices of all patches that
  /// exchange data with the patch in device memory, and store them (see
  /// `evolution::dg::dg_patch::DeviceFaceExchange`)
  bool received_all(
      const evolution::patches::Tags::DeviceDataInbox::messages_type&
          device_messages) const;
  void receive(
      const Kokkos::DefaultExecutionSpace& exec,
      evolution::patches::Tags::DeviceDataInbox::messages_type device_messages);
  /// @}

  /// @{
  /// The patches that read the data of faces with this patch's elements from
  /// device memory (DG patches, see
  /// `evolution::dg::dg_patch::DeviceFaceExchange`, and FD patches, see
  /// `FdNeighborFaces`), in increasing order, and the buffer that the last
  /// `prepare_send()` wrote
  const std::vector<size_t>& device_neighbor_patches() const {
    return device_neighbor_patches_;
  }
  size_t device_data_buffer() const { return device_data_buffer_; }
  /// @}

  /// @{
  /// With local time stepping, the neighbor patches with other equal-rate
  /// regions in the process (see `LtsFaces`), in increasing order, the substep
  /// of the outboxes for them that the last `prepare_send()` wrote, and the
  /// data of that substep for the remote ones
  std::vector<size_t> lts_neighbor_patches() const {
    return lts_faces_.device_neighbor_patches();
  }
  size_t lts_buffer() const { return lts_faces_.buffer(); }
  std::vector<std::pair<size_t, evolution::patches::RemoteData>>
  lts_remote_data() {
    return lts_faces_.remote_data();
  }
  /// @}

  /// Read the data of the neighbor patches with other equal-rate regions that
  /// the substep to `next_time_step_id` needs from the notices in the `inbox`
  /// and the messages of remote patches in the `remote_inbox` (see
  /// `LtsFaces::receive()`). Returns whether all of it was there. Call after
  /// `prepare_send()` and before `update_variables()`.
  bool receive_lts(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
      gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
          remote_inbox,
      const TimeStepper& time_stepper, const TimeStepId& time_step_id,
      const TimeStepId& next_time_step_id);

  /// The data of the outboxes of the last `prepare_send()` for the remote
  /// patches that read them (see `evolution::patches::RemoteOutboxes`)
  std::vector<std::pair<size_t, evolution::patches::RemoteData>> remote_data() {
    return remote_outboxes_.data();
  }

  /// @{
  /// Take the substep `time_step_id` in two parts (see the class
  /// documentation), as FD patches do (see `fd_patch::Patch`). Must be
  /// called after `prepare_send()` and `receive()` of the substep.
  void compute_time_derivative(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<EvolvedVariables*> evolved_variables,
      gsl::not_null<PrimitiveVariables*> primitives,
      gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeStepId& time_step_id,
      const domain::FunctionsOfTimeMap& functions_of_time);
  void update_variables(const Kokkos::DefaultExecutionSpace& exec,
                        gsl::not_null<EvolvedVariables*> evolved_variables,
                        gsl::not_null<PrimitiveVariables*> primitives,
                        gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
                        const TimeStepper& time_stepper,
                        const TimeStepId& time_step_id,
                        const TimeStepId& next_time_step_id,
                        const TimeDelta& time_step);
  /// @}

  /// The number of grid points of the variables of all elements for events
  /// (those of `element_variables_without_values()`): the DG grid points
  size_t element_variables_points() const {
    return patch_elements_.meshes().number_of_points();
  }

  /// @{
  /// The variables of each element for events: without values (with the right
  /// sizes), or copied from the device on `exec`, which is fenced (see
  /// `fd_patch::Patch::element_variables`)
  std::vector<ElementVariables> element_variables_without_values() const;
  std::vector<ElementVariables> element_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      const PrimitiveVariables& primitives);
  /// @}

  /// @{
  /// Dense output at `time` and its variables, as for FD patches (see
  /// `fd_patch::Patch::dense_output`)
  bool dense_output(const Kokkos::DefaultExecutionSpace& exec,
                    const EvolvedVariables& evolved_variables,
                    const PrimitiveVariables& primitives,
                    gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
                    const TimeStepper& time_stepper, double time);
  std::vector<ElementVariables> dense_element_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      const PrimitiveVariables& primitives, double time);
  /// @}

  /// Nothing to prepare: the DataBoxes of the elements compute their geometry
  /// with the compute tags of an element
  void prepare_element_boxes(
      const Kokkos::DefaultExecutionSpace& /*exec*/, double /*time*/,
      const domain::FunctionsOfTimeMap& /*functions_of_time*/) const {}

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
        Metavariables, patches::element_variables_tags,
        patches::element_box_compute_tags>(
        cache, element, patch_elements_.slot_meshes()[slot],
        ElementMap<3, Frame::Grid>{element.id(),
                                   domain.blocks()[element.id().block_id()]},
        patch_elements_.grid_to_inertial_map(slot).get_clone(), time,
        time_step_id, time_step, std::move(variables));
    function(element_box);
  }

  /*!
   * \brief What the patch provides to evaluate observable tensors of all its
   * elements on the device at `time` (see
   * `evolution::patches::device_compute`), at the DG grid points
   *
   * \details From the state (`evolved_variables` and `primitives`) or, with
   * `dense_output`, from the last `dense_output()`, whose failures are reported
   * as `dense_element_variables()` does. The quadrature weights of the points
   * are those of `definite_integral` on the DG mesh, so the volumes are those
   * that the elements observe. Derivatives can't be evaluated on meshes whose
   * derivatives don't act in each dimension separately (an error). The sources
   * refer to memory of the patch, and the next call overwrites the geometry of
   * a moving mesh. With several meshes, the sources of the elements of each
   * mesh are the `segments` of the sources, views of the batches of all grid
   * points.
   */
  device_observable_sources observable_sources(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      const PrimitiveVariables& primitives, bool dense_output, double time,
      const domain::FunctionsOfTimeMap& functions_of_time);

  /// Fix the primitive variables to the atmosphere, limit their Lorentz
  /// factor and recompute the conserved variables, as the host does at the
  /// start of each step of the evolution
  void fix_variables(const Kokkos::DefaultExecutionSpace& exec,
                     gsl::not_null<EvolvedVariables*> evolved_variables,
                     gsl::not_null<PrimitiveVariables*> primitives);

  /// ERRORs if the last `update_variables()` or `fix_variables()` failed.
  /// Waits for `exec`.
  void check_last_step(const Kokkos::DefaultExecutionSpace& exec) const;

  /// The time stepper history of the elements, empty and at the starting
  /// order of the `time_stepper`
  TimeSteppers::DeviceHistory<> initial_history(
      const TimeStepper& time_stepper) const;

  /// @{
  /// Save and restore the state, e.g. in the self start (see
  /// `fd_patch::Patch`)
  void save_initial_values(const Kokkos::DefaultExecutionSpace& exec,
                           const EvolvedVariables& evolved_variables,
                           const PrimitiveVariables& primitives);
  void restore_initial_values(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<EvolvedVariables*> evolved_variables,
      gsl::not_null<PrimitiveVariables*> primitives) const;
  void discard_initial_values();
  /// @}

  /// The tolerances of the error estimates of the time stepper that the step
  /// choosers need (see `::Tags::StepperErrorTolerances`): with estimates,
  /// `update_variables()` estimates the error of each step, as `UpdateU` does
  /// for an element, and `stepper_errors()` are the estimates
  void set_stepper_error_tolerances(const StepperErrorTolerances& tolerances) {
    stepper_tolerances_ = tolerances;
  }
  /// The error estimates of the time stepper of the last two steps with
  /// estimates (see `::Tags::StepperErrors`), the largest of the elements of
  /// the patch, which step together
  const std::array<std::optional<StepperErrorEstimate>, 2>& stepper_errors()
      const {
    static const std::array<std::optional<StepperErrorEstimate>, 2> none{};
    return stepper_errors_.empty() ? none : stepper_errors_.front();
  }

  /// Serializes only the histories of the faces with neighbors of other
  /// equal-rate regions (see `LtsFaces::pup()`) and the `stepper_errors()`:
  /// the patch otherwise holds operations and scratch data, which are rebuilt
  /// after a restart, as for FD patches. The patch rebuilt after a restart
  /// takes them over with `restore()`.
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  /// Take over the state that the deserialized `checkpointed` patch (of the
  /// same elements) kept (see `pup()`), after a restart
  void restore(Patch checkpointed) {
    lts_faces_.restore(std::move(checkpointed.lts_faces_));
    stepper_errors_ = std::move(checkpointed.stepper_errors_);
  }

 private:
  void fix_primitives_and_update_conservatives(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<EvolvedVariables*> evolved_variables,
      gsl::not_null<PrimitiveVariables*> primitives);
  void update_fixing_metric(const Kokkos::DefaultExecutionSpace& exec,
                            const EvolvedVariables& evolved_variables);
  // The variables of the elements and the last time derivative, copied to
  // the host on `exec`, which is fenced
  std::vector<ElementVariables> copy_element_variables(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      const PrimitiveVariables& primitives);
  // The shape of the patch's batches of volume data (see
  // `evolution::dg::dg_patch::PatchMeshes`)
  size_t number_of_grid_points() const {
    return patch_elements_.meshes().buffer_points();
  }
  size_t number_of_batch_elements() const {
    return patch_elements_.meshes().buffer_elements();
  }
  // The Jacobians for the TensorYlm filters of a moving mesh (else none), of
  // the elements of the mesh `mesh_index`
  std::optional<evolution::dg::dg_patch::DeviceShellFilter::Geometry>
  shell_filter_geometry(size_t mesh_index) const;
  // Filter the boundary corrections of the faces in the direction `face`, as
  // `ApplyBoundaryCorrections` does before lifting them (in substeps where
  // the filters act on the faces). With an `lts_group` (see
  // `LtsFaces::groups()`), only those faces are needed, so the TensorYlm
  // filters act only on them.
  void filter_corrections(
      const Kokkos::DefaultExecutionSpace& exec, size_t face,
      const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
      std::optional<size_t> lts_group = std::nullopt);
  // Lift the boundary corrections of the faces in the direction `face`, with
  // the magnitude of the normal, into the `variables` (time derivatives or,
  // with local time stepping, variables)
  void lift_corrections(
      const Kokkos::DefaultExecutionSpace& exec, size_t face,
      const Kokkos::View<double***, Kokkos::LayoutStride>& variables,
      const Kokkos::View<const double***, Kokkos::LayoutStride>& corrections,
      const Kokkos::View<const double**, Kokkos::LayoutStride>&
          magnitude_of_normal) const;
  // The time stepper as an `LtsTimeStepper` (an ERROR if it isn't one)
  static const LtsTimeStepper& lts_time_stepper(
      const TimeStepper& time_stepper);

  evolution::dg::dg_patch::DgPatchElements patch_elements_{};
  // The faces with FD and non-conforming neighbors
  evolution::dg::dg_patch::NonconformingAndFdFaces
      nonconforming_and_fd_faces_{};
  // Those whose neighbor's data they interpolate to their points, and that
  // interpolation
  std::vector<size_t> interpolating_faces_{};
  evolution::dg::dg_patch::DeviceInterpolatedFaces interpolated_faces_{};
  // The faces of non-conforming interfaces whose data is exchanged with
  // other patches in device memory
  evolution::dg::dg_patch::DeviceNonconformingFaces nonconforming_faces_{};
  // The faces on external boundaries, whose boundary conditions the host
  // applies
  BoundaryFaces boundary_faces_{};
  // The faces with FD neighbors of the elements of each mesh (see
  // `evolution::dg::dg_patch::PatchMeshes`) that has them, and those meshes
  std::vector<FdNeighborFaces> fd_neighbor_faces_{};
  std::vector<size_t> fd_neighbor_face_meshes_{};
  // The exchange of faces with other patches in device memory, the buffer of
  // the last `prepare_send()` and the notices of the last `receive()`
  evolution::dg::dg_patch::DeviceFaceExchange face_exchange_{};
  size_t device_data_buffer_ = 0;
  evolution::patches::Tags::DeviceDataInbox::messages_type device_notices_{};
  std::vector<size_t> device_neighbor_patches_{};
  // With local time stepping, the faces with neighbors of other equal-rate
  // regions, and for each face direction the slots of their elements, whose
  // corrections aren't part of the time derivative
  LtsFaces lts_faces_{};
  std::vector<Kokkos::View<size_t*>> lts_slots_{};
  // For each group of `lts_faces_` (see `LtsFaces::groups()`), the slots of
  // its elements among those of each of the `shell_filters_` (in their mesh's
  // segment)
  std::vector<std::vector<Kokkos::View<size_t*>>> lts_shell_filter_slots_{};
  // The data of the outboxes for remote patches
  evolution::patches::RemoteOutboxes remote_outboxes_{};
  ValenciaDivClean::patches::FixingAndRecovery<
      OrderedListOfPrimitiveRecoverySchemes>
      fixing_{};

  // Configuration
  std::unique_ptr<BoundaryCorrectionOnDevice> boundary_correction_{};
  VariableFixing::LimitLorentzFactor limit_lorentz_factor_{};
  double constraint_damping_parameter_ = 0.0;
  double atmosphere_density_ = 0.0;
  std::optional<gh::gauges::DampedHarmonicOnDevice> gauge_{};
  // The spectral filters of groups of elements: TensorYlm filters
  // (SphericalShell) and the others
  std::vector<evolution::dg::dg_patch::DeviceFilter> filters_{};
  // The mesh (see `evolution::dg::dg_patch::PatchMeshes`) of the elements of
  // each of the `filters_`, which act on that mesh's segment of the data
  std::vector<size_t> filter_meshes_{};
  // With several meshes, each filter on all its meshes at once
  std::vector<evolution::dg::dg_patch::DeviceFiltersOfSeveralMeshes>
      several_meshes_filters_{};
  // The TensorYlm filters, each of the elements of one mesh (whose segment of
  // the data it acts on, as the `filters_`)
  std::vector<evolution::dg::dg_patch::DeviceShellFilter> shell_filters_{};
  std::vector<size_t> shell_filter_meshes_{};
  std::array<
      std::unique_ptr<ConstraintDamping::DampingFunction<3, Frame::Grid>>, 3>
      damping_functions_{};
  DeviceParameters<std::array<ConstraintDamping::GaussianSum<3>, 3>>
      gaussian_sums_{"GhValenciaDivClean DG patch damping functions"};

  // Scratch data
  VolumeTermsOnDevice volume_terms_{};
  // Whether the current substep completes a step, from `prepare_send()`
  bool step_complete_ = false;
  // The volume terms of the substep, computed before sending
  PatchVariables<subcell::dt_tags_on_device> volume_dt_{};
  // For each face direction: the packaged data, the normals, the exterior
  // packaged data, the boundary corrections and the `Hll` decisions
  std::vector<PatchVariables<packaged_data_tags>> packaged_data_{};
  std::vector<PatchVariables<face_normal_tags>> normals_{};
  std::vector<PatchVariables<packaged_data_tags>> exterior_data_{};
  std::vector<PatchVariables<subcell::evolved_tags_on_device>> corrections_{};
  std::vector<Kokkos::View<bool*>> use_hydro_speeds_{};
  // With several meshes, for each face direction the lifting factor of each
  // element's mesh (see `dg::lift_flux_factor`)
  std::vector<Kokkos::View<double*>> lift_factors_{};
  // For each face direction, the faces whose boundary terms are computed at
  // the points of the faces: those with neighbors at the same points, with
  // FD or non-conforming neighbors, and the exchanged faces whose data isn't
  // projected
  std::vector<Kokkos::View<bool*>> boundary_terms_at_face_points_{};
  // Exchanged faces in one direction with the same mortar onto which their
  // data is projected (see `DgPatchElements::exchanged_faces()`), whose
  // boundary corrections are computed on the mortar: their indices there and
  // slots, the meshes, the projections, the neighbors' data on the mortars,
  // and the data and corrections on the faces and mortars. The packaged data
  // on the mortars is that of the last `prepare_send()`. The corrections of a
  // mortar that covers part of its face (h refinement) add up with those of
  // the other mortars of the face (`adds_corrections`).
  using MortarSize = std::array<Spectral::SegmentSize, 2>;
  struct MortarFaces {
    size_t face = 0;
    Mesh<2> face_mesh{};
    Mesh<2> mortar_mesh{};
    MortarSize mortar_size{};
    bool adds_corrections = false;
    std::vector<size_t> faces{};
    std::vector<size_t> host_slots{};
    Kokkos::View<size_t*> slots{};
    DeviceMatrixStages to_mortar{};
    DeviceMatrixStages from_mortar{};
    PatchVariables<packaged_data_tags> exterior{};
    PatchVariables<packaged_data_tags> packaged_on_face{};
    PatchVariables<packaged_data_tags> packaged_on_mortar{};
    PatchVariables<subcell::evolved_tags_on_device> corrections{};
    PatchVariables<subcell::evolved_tags_on_device> corrections_on_face{};
  };
  std::vector<MortarFaces> mortar_faces_{};
  // With several meshes, instead of the `mortar_faces_`: the exchanged faces
  // of a direction whose data is projected onto their mortars, in one batch
  // padded to the most points of a mortar (see
  // `evolution::dg::dg_patch::PatchMeshes`): their indices among the
  // exchanged faces and slots, the projections onto the mortars and back in
  // each dimension (`projections`), or where they aren't tensor products the
  // points of each face and of its mortar and the dense projections
  // (column-major, each face's at its offsets), and the data and corrections
  // on the mortars
  struct MortarBatch {
    size_t face = 0;
    std::vector<size_t> faces{};
    Kokkos::View<size_t*> slots{};
    std::optional<evolution::dg::dg_patch::DeviceFaceProjections> projections{};
    Kokkos::View<size_t*> face_points{};
    Kokkos::View<size_t*> mortar_points{};
    Kokkos::View<size_t*> to_mortar_offsets{};
    Kokkos::View<size_t*> from_mortar_offsets{};
    Kokkos::View<double*> to_mortar{};
    Kokkos::View<double*> from_mortar{};
    size_t max_face_points = 0;
    size_t max_mortar_points = 0;
    PatchVariables<packaged_data_tags> packaged_on_mortar{};
    PatchVariables<packaged_data_tags> exterior{};
    PatchVariables<subcell::evolved_tags_on_device> corrections{};
  };
  std::vector<MortarBatch> mortar_batches_{};
  // The slots of the faces with several mortars in each direction
  std::vector<Kokkos::View<size_t*>> multi_mortar_slots_{};
  // The batches of the data of the exchanged faces on their mortars: the
  // packaged data of the faces in each direction, followed by that on the
  // mortars of the `mortar_faces_` (see `DeviceFaceExchange`)
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>>
  exchange_batches() const;
  PatchVariables<subcell::fixing_metric_tags> fixing_metric_{};
  // The time derivative in the latest record of the history, for the element
  // boxes
  PatchVariables<subcell::dt_tags_on_device> dt_variables_{};
  // The dense output, its fixing metric and the failures of its fixing,
  // allocated at the first dense output
  EvolvedVariables dense_evolved_variables_{};
  PrimitiveVariables dense_primitives_{};
  PatchVariables<subcell::fixing_metric_tags> dense_fixing_metric_{};
  typename ValenciaDivClean::patches::FixingAndRecovery<
      OrderedListOfPrimitiveRecoverySchemes>::Statuses dense_statuses_{};
  // The observations on the device: the quadrature weight of each grid
  // point, the geometry at the time of an observation of a moving mesh, the
  // damping functions at that time, and the buffers of the observables
  Kokkos::View<double*> observation_weights_{};
  PatchVariables<::domain::inertial_geometry_tags<3, false>>
      observation_geometry_{};
  DeviceParameters<std::array<ConstraintDamping::GaussianSum<3>, 3>>
      observation_gaussian_sums_{
          "GhValenciaDivClean DG patch damping functions of observations"};
  evolution::patches::device_compute::Scratch device_observables_scratch_{};
  // With several meshes, `observable_sources()` of the elements of each mesh
  template <typename WeightsOfMesh>
  device_observable_sources several_meshes_observable_sources(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      const PrimitiveVariables& primitives, bool dense_output, double time,
      const domain::FunctionsOfTimeMap& functions_of_time,
      const WeightsOfMesh& weights_of_mesh);
  // With several meshes, the observations of the elements of each mesh (see
  // `device_observable_sources::segments`): the weights, the buffers, and the
  // segments of the batches of all grid points of the last observation
  std::vector<Kokkos::View<double*>> observation_weights_of_meshes_{};
  std::vector<evolution::patches::device_compute::Scratch>
      observation_scratches_{};
  std::vector<EvolvedVariables> observed_evolved_variables_{};
  std::vector<PrimitiveVariables> observed_primitives_{};
  std::vector<PatchVariables<subcell::fixing_metric_tags>>
      observed_fixing_metrics_{};
  std::vector<PatchVariables<::domain::inertial_geometry_tags<3, true>>>
      observed_geometries_{};
  std::vector<PatchVariables<::domain::inertial_geometry_tags<3, false>>>
      observed_moving_geometries_{};
  // The variables of the elements copied to the host for the element boxes
  evolution::patches::HostCopy<typename System::variables_tag::tags_list>
      host_evolved_variables_{};
  evolution::patches::HostCopy<
      typename System::primitive_variables_tag::tags_list>
      host_primitives_{};
  evolution::patches::HostCopy<subcell::dt_tags_on_device> host_dt_variables_{};
  evolution::patches::SavedBatches<EvolvedVariables, PrimitiveVariables>
      initial_values_{};
  StepperErrorTolerances stepper_tolerances_{};
  std::vector<std::array<std::optional<StepperErrorEstimate>, 2>>
      stepper_errors_{};
};
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
