// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchCoreKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "Domain/Domain.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchFacesKokkos.tpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeStepperOnDeviceKokkos.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace evolution::dg::dg_patch {
template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::DgPatchCore(
    const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const double time, const ::domain::FunctionsOfTimeMap& functions_of_time,
    std::string label)
    : label_(std::move(label)),
      patch_elements_(exec, domain, patch_table, patch,
                      initial_refinement_levels, time, functions_of_time) {
  volume_dt_ =
      DtVariables{exec, number_of_grid_points(), number_of_batch_elements()};
  stepper_errors_.resize(number_of_batch_elements());
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
void DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::set_up_faces(
    const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const std::vector<std::array<size_t, 3>>& initial_extents,
    const Spectral::Quadrature quadrature,
    const std::vector<std::unique_ptr<Filters::Filter<3, EvolvedTags>>>&
        filters,
    const typename Faces::MakeShellFilter& make_shell_filter,
    typename Faces::BoundaryTerms boundary_terms,
    const ExternalBoundaryConditions& external_boundary_conditions,
    const typename Faces::SetUpFdFaces& set_up_fd_faces) {
  faces_ = Faces{exec,
                 domain,
                 patch_table,
                 patch,
                 patch_elements_,
                 initial_refinement_levels,
                 initial_extents,
                 quadrature,
                 filters,
                 make_shell_filter,
                 std::move(boundary_terms),
                 set_up_fd_faces};
  boundary_faces_ =
      BoundaryFaces{exec, patch_elements_, external_boundary_conditions};
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
auto DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::update_geometry(
    const Kokkos::DefaultExecutionSpace& exec, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time) -> VolumeGeometry {
  patch_elements_.update_geometry(exec, time, functions_of_time);
  using geometry_tags = typename VolumeGeometry::geometry_tags;
  using inverse_jacobian_tag =
      ::domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                      Frame::Inertial>;
  constexpr size_t first_inverse_jacobian_component =
      tmpl::front<geometry_tags>::type::size();
  static_assert(
      std::is_same_v<tmpl::at_c<geometry_tags, 1>, inverse_jacobian_tag>);
  const auto& meshes = patch_elements_.meshes();
  // With several meshes, the geometry of all grid points (see
  // `evolution::dg::dg_patch::PatchMeshes`)
  const bool several_meshes = meshes.has_several_meshes();
  const auto& inertial = several_meshes ? patch_elements_.inertial_of_all()
                                        : patch_elements_.geometry().inertial();
  const auto& logical_to_grid =
      several_meshes ? patch_elements_.logical_to_grid_of_all()
                     : patch_elements_.geometry().logical_to_grid();
  VolumeGeometry result{
      .inertial = &inertial,
      .inverse_jacobian = Kokkos::subview(
          inertial.view(), Kokkos::ALL(),
          Kokkos::make_pair(first_inverse_jacobian_component,
                            first_inverse_jacobian_component + 9),
          Kokkos::ALL()),
      .grid_coordinates =
          get<::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Grid>>>(
              meshes.points_as_elements(logical_to_grid)),
      .inertial_coordinates = get<
          ::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Inertial>>>(
          meshes.points_as_elements(inertial)),
      .mesh_velocity = std::nullopt};
  if (patch_elements_.mesh_is_moving()) {
    // With several meshes as one grid point per element, as the steps at each
    // grid point and the packaging read them
    result.mesh_velocity =
        get<::Tags::PatchView<::domain::Tags::MeshVelocityTensor<3>>>(
            meshes.points_as_elements(inertial));
  }
  return result;
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
void DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::finish_sending(
    const Kokkos::DefaultExecutionSpace& exec) {
  faces_.device_waited();
  if (not boundary_faces_.empty()) {
    // The host reads the data of the faces on external boundaries
    exec.fence(label_ + "::host_read_faces");
  }
  if (not faces_.device_neighbor_patches().empty()) {
    // The neighbors read the outbox once notified, and they notify this patch
    // of the next substep only after their reads of the last outbox completed
    // (`DeviceFaceExchange`). The patch already waited, so this costs nothing,
    // but the exchange doesn't depend on how it waits.
    exec.fence(label_ + "::face_exchange");
  }
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
TimeSteppers::DeviceHistory<>::RecordView
DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::begin_time_derivative(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepId& time_step_id) {
  auto record = history->insert(exec, time_step_id, true);
  dt_variables_ =
      TimeSteppers::derivative_batch<dt_tags>(record, evolved_variables);
  deep_copy(exec, make_not_null(&dt_variables_), volume_dt_);
  return record;
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
void DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::
    finish_time_derivative(
        const Kokkos::DefaultExecutionSpace& exec,
        const EvolvedVariables& evolved_variables,
        const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
        const TimeSteppers::DeviceHistory<>::RecordView& record,
        const TimeStepId& time_step_id, typename Faces::Hooks hooks,
        const typename BoundaryFaces::BoundaryCorrection& boundary_correction,
        const typename BoundaryFaces::Arguments& boundary_arguments) {
  // The boundary corrections of the faces with neighbors, filtered, and then
  // (below) those of the faces on external boundaries and the lifting of all
  // corrections. The host applies the boundary conditions while the device
  // computes the former.
  {
    const Kokkos::Profiling::ScopedRegion stage{label_ + "::boundary_terms"};
    if (not boundary_faces_.empty()) {
      hooks.zero_external_corrections =
          [this, &exec](const size_t face,
                        const typename Faces::View& corrections) {
            boundary_faces_.zero_corrections(exec, corrections, face);
          };
    }
    faces_.compute_corrections(exec, patch_elements_, hooks);
  }
  // The boundary conditions on external boundaries, from the data of the last
  // `prepare_send()`, into pinned memory that the device reads below. The
  // device's reads of the last substep are done, since `prepare_send()`
  // waited for the device, and the work enqueued above doesn't touch that
  // memory.
  if (not boundary_faces_.empty()) {
    const Kokkos::Profiling::ScopedRegion stage{label_ +
                                                "::boundary_conditions"};
    boundary_faces_.apply(boundary_correction, boundary_arguments,
                          time_step_id.substep_time(),
                          patch_elements_.mesh_is_moving());
  }
  const Kokkos::Profiling::ScopedRegion stage{label_ +
                                              "::boundary_terms_and_lift"};
  const auto& meshes = patch_elements_.meshes();
  const auto& face_directions = patch_elements_.face_directions();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    // The faces on external boundaries with ghost conditions, whose
    // corrections aren't filtered, as on the host
    if (boundary_faces_.has_ghost_faces(face)) {
      const auto& boundary_in_direction =
          patch_elements_.boundary_faces_in_direction(face);
      scatter_elements(exec, faces_.exterior_data()[face].view(),
                       boundary_faces_.exterior(face).view(),
                       boundary_in_direction.slots);
      faces_.boundary_terms()(
          exec, make_not_null(&faces_.corrections()[face]),
          faces_.packaged_data()[face], faces_.exterior_data()[face],
          boundary_faces_.mask(face),
          meshes.has_several_meshes()
              ? Kokkos::View<
                    const size_t*>{meshes.device_tables().face_points
                                       [face_directions[face].dimension()]}
              : Kokkos::View<const size_t*>{});
    }
    faces_.lift(exec, patch_elements_, face, dt_variables_.view());
  }
  // The corrections of the boundary conditions at the points of the faces on
  // external boundaries
  if (not boundary_faces_.empty()) {
    boundary_faces_.add_dt_corrections(exec, dt_variables_.view());
  }
  TimeSteppers::record_value_on_device(exec, record, evolved_variables);
  // The data of the faces with neighbors of other equal-rate regions, as an
  // element records its mortar data with `LtsMode::Conservative`
  faces_.record_lts(exec, time_step_id, history->integration_order());
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
const LtsTimeStepper&
DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::lts_time_stepper(
    const TimeStepper& time_stepper) {
  const auto* const lts_time_stepper =
      dynamic_cast<const LtsTimeStepper*>(&time_stepper);
  if (lts_time_stepper == nullptr) {
    ERROR("Local time stepping needs an LtsTimeStepper.");
  }
  return *lts_time_stepper;
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
bool DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::receive_lts(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
    const gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
        remote_inbox,
    const TimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id) {
  if (not faces_.has_lts_faces()) {
    return true;
  }
  const Kokkos::Profiling::ScopedRegion region{label_ + "::Patch::receive_lts"};
  return faces_.receive_lts(exec, inbox, remote_inbox,
                            lts_time_stepper(time_stepper), time_step_id,
                            next_time_step_id);
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
void DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::
    update_u_and_filter(
        const Kokkos::DefaultExecutionSpace& exec,
        const gsl::not_null<EvolvedVariables*> evolved_variables,
        const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
        const TimeStepper& time_stepper, const TimeStepId& time_step_id,
        const TimeStepId& next_time_step_id, const TimeDelta& time_step) {
  {
    const Kokkos::Profiling::ScopedRegion region{label_ + "::Patch::update_u"};
    // The estimates of the last update, which the patch waited for since
    TimeSteppers::record_pending_stepper_errors(
        make_not_null(&stepper_errors_),
        make_not_null(&pending_stepper_errors_));
    // Only the step choosers of the events at slabs use the estimates (see
    // `evolution::patches::stepper_error_tolerances()`), so only the steps
    // that end at a slab wait for them; the others record them at the next
    // update. All steps estimate the errors, as on the host.
    TimeSteppers::update_u_on_device(
        exec, evolved_variables, make_not_null(&stepper_errors_), history,
        time_stepper, time_step_id, next_time_step_id, time_step,
        stepper_tolerances_.estimates !=
            StepperErrorTolerances::Estimates::None,
        stepper_tolerances_,
        (time_step_id.step_time() + time_step).is_at_slab_boundary()
            ? nullptr
            : &pending_stepper_errors_);
  }
  if (faces_.has_lts_faces()) {
    // As `evolution::dg::Actions::ApplyLtsBoundaryCorrections` after the
    // update (not on steps that the self start discards), and
    // `CleanMortarHistory`
    const Kokkos::Profiling::ScopedRegion region{label_ +
                                                 "::Patch::lts_corrections"};
    faces_.add_lts_corrections(exec, patch_elements_, evolved_variables->view(),
                               lts_time_stepper(time_stepper), time_step_id,
                               next_time_step_id, time_step);
  }
  // As `dg::Actions::SpectralFilter` after the update
  const Kokkos::Profiling::ScopedRegion region{label_ + "::filter"};
  faces_.filter_volume(exec, patch_elements_, evolved_variables->view(),
                       next_time_step_id.substep() == 0,
                       step_number_within_slab_);
  // As `AdvanceTime`
  if (time_step_id.slab_number() != next_time_step_id.slab_number()) {
    step_number_within_slab_ = 0;
  } else if (next_time_step_id.substep() == 0) {
    ++step_number_within_slab_;
  }
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
bool DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::dense_update(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const double time) {
  if (dense_evolved_variables_.number_of_elements() == 0) {
    dense_evolved_variables_ = EvolvedVariables{exec, number_of_grid_points(),
                                                number_of_batch_elements()};
  }
  if (not TimeSteppers::dense_update_u_on_device(
          exec, make_not_null(&dense_evolved_variables_), history, time_stepper,
          time)) {
    return false;
  }
  if (faces_.has_lts_faces()) {
    // As `evolution::dg::ApplyLtsDenseBoundaryCorrections`
    faces_.add_lts_dense_output(exec, patch_elements_,
                                dense_evolved_variables_.view(),
                                lts_time_stepper(time_stepper), time);
  }
  return true;
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
auto DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::
    enqueue_host_copies(const Kokkos::DefaultExecutionSpace& exec,
                        const EvolvedVariables& evolved_variables)
        -> std::pair<
            typename evolution::patches::HostCopy<EvolvedTags>::HostBatch&,
            typename evolution::patches::HostCopy<dt_tags>::HostBatch&> {
  if (dt_variables_.number_of_elements() == 0) {
    // Before the first time derivative, uninitialized as on the host
    dt_variables_ =
        DtVariables{exec, number_of_grid_points(), number_of_batch_elements()};
  }
  auto& host_evolved =
      host_evolved_variables_.enqueue_copy(exec, evolved_variables);
  auto& host_dt = host_dt_variables_.enqueue_copy(exec, dt_variables_);
  return {host_evolved, host_dt};
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
TimeSteppers::DeviceHistory<>
DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::initial_history(
    const TimeStepper& time_stepper) const {
  return patch_elements_.initial_history(
      time_stepper, TimeSteppers::history_values_of_batches<EvolvedTags>(
                        number_of_grid_points(), number_of_batch_elements()));
}

template <typename PackagedTags, typename EvolvedTags, typename BoundaryPolicy>
void DgPatchCore<PackagedTags, EvolvedTags, BoundaryPolicy>::pup(PUP::er& p) {
  // The steps that end at a slab (where checkpoints are) record their
  // estimates themselves
  ASSERT(not pending_stepper_errors_.pending,
         "Error estimates of the time stepper are pending.");
  p | faces_;
  p | stepper_errors_;
  p | step_number_within_slab_;
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
