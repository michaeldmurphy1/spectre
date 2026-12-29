// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchFacesKokkos.hpp"
#include "Evolution/Patches/HostCopyKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/StepperErrorEstimate.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/TimeSteppers/HistoryCoefficientsKokkos.hpp"
#include "Utilities/Gsl.hpp"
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

namespace evolution::dg::dg_patch {
/*!
 * \brief What the DG patches of all evolution systems share: the elements, the
 * faces and their exchange, the boundary conditions on external boundaries,
 * the time stepping (with local time stepping and dense output), the
 * spectral filters, and the host copies of the variables.
 *
 * \details A system's DG patch derives from this and adds its volume terms,
 * packaged data and variable fixing. Each substep:
 * 1. `prepare_send()` of the patch: `update_geometry()`, the volume terms
 *    into `volume_dt_`, the packaged data on all faces
 *    (`faces_.packaged_data()`), gathering the data of the faces on external
 *    boundaries (`boundary_faces_`), writing the faces (`faces_.write()` and
 *    `faces_.enqueue_remote()`), waiting for the device and then
 *    `finish_sending()`;
 * 2. `receive()`: store the notices of the neighbor patches;
 * 3. `compute_time_derivative()` of the patch: `begin_time_derivative()`,
 *    then `finish_time_derivative()` computes the boundary corrections, applies
 *    the boundary conditions on the host and lifts all corrections;
 * 4. `update_variables()` of the patch: `update_u_and_filter()`.
 *
 * Profiling regions are named after the `label` (e.g. the system's
 * namespace).
 */
template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
class DgPatchCore {
 public:
  using Faces = DgPatchFaces<PackagedTags, EvolvedTags>;
  using BoundaryFaces = dg_patch::BoundaryFaces<BoundaryPolicy>;
  using EvolvedVariables = PatchVariables<EvolvedTags>;
  using dt_tags = db::wrap_tags_in<::Tags::dt, EvolvedTags>;
  using DtVariables = PatchVariables<dt_tags>;
  using ExternalBoundaryConditions = std::vector<DirectionMap<
      3, std::unique_ptr<::domain::BoundaryConditions::BoundaryCondition>>>;

  /// The geometry of the volume terms of a substep (see `update_geometry()`)
  struct VolumeGeometry {
    using geometry_tags = ::domain::inertial_geometry_tags<3, true>;
    /// The inertial geometry of the grid points (of all grid points with
    /// several meshes, see `evolution::dg::dg_patch::PatchMeshes`)
    const PatchVariables<geometry_tags>* inertial = nullptr;
    /// The inverse Jacobian from the element logical to the inertial frame,
    /// a view of the `inertial` geometry
    Kokkos::View<const double***, Kokkos::LayoutStride> inverse_jacobian{};
    /// @{
    /// The grid and inertial coordinates and the mesh velocity (if the mesh
    /// is moving), as the steps at each grid point read them (with several
    /// meshes as one grid point per element)
    typename ::Tags::PatchView<
        ::domain::Tags::Coordinates<3, Frame::Grid>>::type grid_coordinates{};
    typename ::Tags::PatchView<
        ::domain::Tags::Coordinates<3, Frame::Inertial>>::type
        inertial_coordinates{};
    std::optional<
        typename ::Tags::PatchView<::domain::Tags::MeshVelocityTensor<3>>::type>
        mesh_velocity{};
    /// @}
  };

  DgPatchCore() = default;
  DgPatchCore(const DgPatchCore&) = delete;
  DgPatchCore& operator=(const DgPatchCore&) = delete;
  DgPatchCore(DgPatchCore&&) = default;
  DgPatchCore& operator=(DgPatchCore&&) = default;
  ~DgPatchCore() = default;

  /// Set up the `patch_elements()` of the patch `patch` of `patch_table`,
  /// with the geometry at the `time`. The patch sets up its faces with
  /// `set_up_faces()`.
  DgPatchCore(
      const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
      const evolution::patches::PatchTable<3>& patch_table, size_t patch,
      const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
      double time, const ::domain::FunctionsOfTimeMap& functions_of_time,
      std::string label);

  /// The elements of the patch
  const DgPatchElements& patch_elements() const { return patch_elements_; }

  /// @{
  /// Whether the `device_messages` hold the notices of all patches that
  /// exchange data with the patch in device memory, and store them (see
  /// `evolution::dg::dg_patch::DeviceFaceExchange`)
  bool received_all(
      const evolution::patches::Tags::DeviceDataInbox::messages_type&
          device_messages) const {
    return faces_.received_all(device_messages);
  }
  void receive(const Kokkos::DefaultExecutionSpace& /*exec*/,
               evolution::patches::Tags::DeviceDataInbox::messages_type
                   device_messages) {
    faces_.receive(std::move(device_messages));
  }
  /// @}

  /// @{
  /// The patches that read the data of faces with this patch's elements from
  /// device memory, in increasing order, and the buffer that the last
  /// `prepare_send()` wrote
  const std::vector<size_t>& device_neighbor_patches() const {
    return faces_.device_neighbor_patches();
  }
  size_t device_data_buffer() const { return faces_.device_data_buffer(); }
  /// @}

  /// @{
  /// With local time stepping, the neighbor patches with other equal-rate
  /// regions in the process, the substep of the outboxes that the last
  /// `prepare_send()` wrote, and the data of that substep for the remote ones
  /// (see `evolution::dg::dg_patch::LtsFaces`)
  std::vector<size_t> lts_neighbor_patches() const {
    return faces_.lts_neighbor_patches();
  }
  size_t lts_buffer() const { return faces_.lts_buffer(); }
  std::vector<std::pair<size_t, evolution::patches::RemoteData>>
  lts_remote_data() {
    return faces_.lts_remote_data();
  }
  /// @}

  /// Read the data of the neighbor patches with other equal-rate regions that
  /// the substep to `next_time_step_id` needs from the notices in the `inbox`
  /// and the messages of remote patches in the `remote_inbox` (see
  /// `evolution::dg::dg_patch::LtsFaces::receive()`). Returns whether all of
  /// it was there. Call after `prepare_send()` and before
  /// `update_variables()`.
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
    return faces_.remote_data();
  }

  /// The number of grid points of the variables of all elements for events:
  /// the DG grid points
  size_t element_variables_points() const {
    return patch_elements_.meshes().number_of_points();
  }

  /// Nothing to prepare: the DataBoxes of the elements compute their geometry
  /// with the compute tags of an element
  void prepare_element_boxes(
      const Kokkos::DefaultExecutionSpace& /*exec*/, double /*time*/,
      const ::domain::FunctionsOfTimeMap& /*functions_of_time*/) const {}

  /// The time stepper history of the elements, empty and at the starting
  /// order of the `time_stepper`
  TimeSteppers::DeviceHistory<> initial_history(
      const TimeStepper& time_stepper) const;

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
  /// equal-rate regions (see `evolution::dg::dg_patch::LtsFaces::pup()`) and
  /// the `stepper_errors()`: the patch otherwise holds operations and scratch
  /// data, which are rebuilt after a restart. The patch rebuilt after a restart
  /// takes them over with `restore()`.
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

 protected:
  /// Set up the faces of the elements and their boundary corrections (see
  /// `DgPatchFaces`), and the faces on external boundaries with their
  /// `external_boundary_conditions` (by block and direction, see
  /// `BoundaryFaces`)
  void set_up_faces(
      const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
      const evolution::patches::PatchTable<3>& patch_table, size_t patch,
      const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
      const std::vector<std::array<size_t, 3>>& initial_extents,
      Spectral::Quadrature quadrature,
      const std::vector<std::unique_ptr<Filters::Filter<3, EvolvedTags>>>&
          filters,
      const typename Faces::MakeShellFilter& make_shell_filter,
      typename Faces::BoundaryTerms boundary_terms,
      const ExternalBoundaryConditions& external_boundary_conditions,
      const typename Faces::SetUpFdFaces& set_up_fd_faces = {});

  /// Update the geometry to the `time` of a substep, and return the geometry
  /// of the volume terms
  VolumeGeometry update_geometry(
      const Kokkos::DefaultExecutionSpace& exec, double time,
      const ::domain::FunctionsOfTimeMap& functions_of_time);

  /// After the wait for the device at the end of `prepare_send()`: the faces
  /// that the neighbors read and the data of the faces on external boundaries
  /// are complete
  void finish_sending(const Kokkos::DefaultExecutionSpace& exec);

  /// Insert the record of the substep `time_step_id` into the `history`, with
  /// the volume terms `volume_dt_` as its time derivative (`dt_variables_`)
  TimeSteppers::DeviceHistory<>::RecordView begin_time_derivative(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeStepId& time_step_id);

  /*!
   * \brief Add the boundary corrections to the time derivative of the
   * `record`, and record the `evolved_variables` and the data of the faces
   * with neighbors of other equal-rate regions.
   *
   * \details The boundary corrections of the faces with neighbors (with the
   * `hooks`, e.g. for FD neighbors), filtered, then those of the faces on
   * external boundaries, whose boundary conditions the host applies with the
   * `boundary_correction` and the `boundary_arguments` (see
   * `BoundaryFaces::apply()`) while the device computes the former, and the
   * lifting of all corrections.
   */
  void finish_time_derivative(
      const Kokkos::DefaultExecutionSpace& exec,
      const EvolvedVariables& evolved_variables,
      gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeSteppers::DeviceHistory<>::RecordView& record,
      const TimeStepId& time_step_id, typename Faces::Hooks hooks,
      const typename BoundaryFaces::BoundaryCorrection& boundary_correction,
      const typename BoundaryFaces::Arguments& boundary_arguments);

  /// Update the evolved variables with the `history` (estimating the errors of
  /// the time stepper if the tolerances ask for it), add the boundary
  /// corrections of local time stepping, and apply the spectral filters
  void update_u_and_filter(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<EvolvedVariables*> evolved_variables,
      gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeStepper& time_stepper, const TimeStepId& time_step_id,
      const TimeStepId& next_time_step_id, const TimeDelta& time_step);

  /// The dense output at `time` into `dense_evolved_variables_` (allocated at
  /// the first call), with the boundary corrections of local time stepping.
  /// Returns false if the `history` can't give it.
  bool dense_update(const Kokkos::DefaultExecutionSpace& exec,
                    gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
                    const TimeStepper& time_stepper, double time);

  /// Enqueue copying the `evolved_variables` and the time derivative in the
  /// latest record of the history to the host on `exec` (see
  /// `evolution::patches::HostCopy`)
  std::pair<typename evolution::patches::HostCopy<EvolvedTags>::HostBatch&,
            typename evolution::patches::HostCopy<dt_tags>::HostBatch&>
  enqueue_host_copies(const Kokkos::DefaultExecutionSpace& exec,
                      const EvolvedVariables& evolved_variables);

  /// Take over the state that the deserialized `checkpointed` patch kept (see
  /// `pup()`)
  void restore(DgPatchCore&& checkpointed) {
    faces_.restore(std::move(checkpointed.faces_));
    stepper_errors_ = std::move(checkpointed.stepper_errors_);
    step_number_within_slab_ = checkpointed.step_number_within_slab_;
  }

  /// The time stepper as an `LtsTimeStepper` (an ERROR if it isn't one)
  static const LtsTimeStepper& lts_time_stepper(
      const TimeStepper& time_stepper);

  /// @{
  /// The shape of the patch's batches of volume data (see
  /// `evolution::dg::dg_patch::PatchMeshes`)
  size_t number_of_grid_points() const {
    return patch_elements_.meshes().buffer_points();
  }
  size_t number_of_batch_elements() const {
    return patch_elements_.meshes().buffer_elements();
  }
  /// @}

  std::string label_{};
  DgPatchElements patch_elements_{};
  /// The faces of the elements and their boundary corrections
  Faces faces_{};
  /// The faces on external boundaries, whose boundary conditions the host
  /// applies
  BoundaryFaces boundary_faces_{};
  /// The volume terms of the substep, computed before sending
  DtVariables volume_dt_{};
  /// The time derivative in the latest record of the history, for the element
  /// boxes
  DtVariables dt_variables_{};
  /// The dense output, allocated at the first dense output
  EvolvedVariables dense_evolved_variables_{};

 private:
  evolution::patches::HostCopy<EvolvedTags> host_evolved_variables_{};
  evolution::patches::HostCopy<dt_tags> host_dt_variables_{};
  StepperErrorTolerances stepper_tolerances_{};
  std::vector<std::array<std::optional<StepperErrorEstimate>, 2>>
      stepper_errors_{};
  // The error estimates of the last update, if it didn't wait for them (see
  // `update_u_and_filter()`)
  TimeSteppers::PendingStepperErrors<> pending_stepper_errors_{};

 protected:
  // The number of the current step within its slab, as
  // `::Tags::StepNumberWithinSlab` of an element (advanced as `AdvanceTime`
  // does after each update), for the schedules of the filters
  size_t step_number_within_slab_ = 0;
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
