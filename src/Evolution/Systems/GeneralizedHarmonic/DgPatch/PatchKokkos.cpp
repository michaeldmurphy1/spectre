// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/PatchKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Domain.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchFacesKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ElementDataKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.tpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Patches/ObservablesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeStepperOnDeviceKokkos.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"
#include "Utilities/TMPL.hpp"

namespace gh::dg_patch {
namespace {
using FilterTags = typename System::variables_tag::tags_list;
static_assert(std::is_same_v<FilterTags, evolved_tags_on_device>,
              "The evolved variables on the device must be the variables of "
              "the system.");

// The pieces of the GH variables that the TensorYlm filter filters
evolution::dg::dg_patch::ShellFilterPieces shell_filter_pieces() {
  evolution::dg::dg_patch::ShellFilterPieces result{
      Variables<FilterTags>::number_of_independent_components};
  add_shell_filter_pieces(
      make_not_null(&result),
      evolution::dg::dg_patch::first_component<
          gr::Tags::SpacetimeMetric<DataVector, 3>, FilterTags>(),
      evolution::dg::dg_patch::first_component<Tags::Pi<DataVector, 3>,
                                               FilterTags>(),
      evolution::dg::dg_patch::first_component<Tags::Phi<DataVector, 3>,
                                               FilterTags>());
  return result;
}
}  // namespace

Patch::Patch(
    const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const std::vector<std::array<size_t, 3>>& initial_extents,
    const Spectral::Quadrature quadrature, const double time,
    const domain::FunctionsOfTimeMap& functions_of_time,
    const evolution::BoundaryCorrection& boundary_correction,
    const std::array<const ConstraintDamping::DampingFunction<3, Frame::Grid>*,
                     3>& damping_functions,
    const std::optional<gauges::DampedHarmonicOnDevice>& gauge,
    const std::vector<std::unique_ptr<Filters::Filter<3, FilterTags>>>& filters,
    const std::vector<DirectionMap<
        3, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>&
        external_boundary_conditions)
    : patch_elements_(exec, domain, patch_table, patch,
                      initial_refinement_levels, time, functions_of_time),
      gauge_(gauge) {
  if (dynamic_cast<const BoundaryCorrections::UpwindPenalty<3>*>(
          &boundary_correction) == nullptr) {
    ERROR(
        "GH DG patches only support the UpwindPenalty boundary correction, "
        "but got "
        << pretty_type::get_runtime_type_name(boundary_correction));
  }
  // Errors if a damping function isn't a sum of Gaussians
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(damping_functions_, i) = gsl::at(damping_functions, i)->get_clone();
    (void)gsl::at(damping_functions_, i)
        ->as_gaussian_sum(time, functions_of_time);
  }

  const auto& meshes = patch_elements_.meshes();
  volume_terms_ = VolumeTermsOnDevice{exec, meshes, gauge_};
  volume_dt_ = PatchVariables<dt_tags_on_device>{exec, number_of_grid_points(),
                                                 number_of_batch_elements()};
  stepper_errors_.resize(number_of_batch_elements());

  // The faces of the elements and their boundary corrections
  faces_ = Faces{
      exec,
      domain,
      patch_table,
      patch,
      patch_elements_,
      initial_refinement_levels,
      initial_extents,
      quadrature,
      filters,
      [](const Kokkos::DefaultExecutionSpace& local_exec,
         const Filters::SphericalShell<FilterTags>& filter, const Mesh<3>& mesh,
         const std::vector<Direction<3>>& face_directions,
         std::vector<size_t> slots, const size_t number_of_slots) {
        return evolution::dg::dg_patch::make_device_shell_filter(
            local_exec, filter, mesh, face_directions, std::move(slots),
            number_of_slots, shell_filter_pieces());
      },
      [](const Kokkos::DefaultExecutionSpace& local_exec,
         const gsl::not_null<PatchVariables<evolved_tags_on_device>*>
             corrections,
         const PatchVariables<packaged_data_tags>& interior,
         const PatchVariables<packaged_data_tags>& exterior,
         const Kokkos::View<const bool*>& elements,
         const Kokkos::View<const size_t*>& points) {
        boundary_terms_on_device(local_exec, corrections, interior, exterior,
                                 elements, points);
      }};
  // The faces on external boundaries and their boundary conditions
  boundary_faces_ =
      BoundaryFaces{exec, patch_elements_, external_boundary_conditions};
}

auto Patch::initial_state(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Variables<evolved_tags_on_device>>& initial_data)
    -> tuples::tagged_tuple_from_typelist<state_tags> {
  return tuples::tagged_tuple_from_typelist<state_tags>{
      evolution::dg::dg_patch::batch_from_elements(exec, patch_elements_,
                                                   initial_data)};
}

auto Patch::element_variables_without_values() const
    -> std::vector<ElementVariables> {
  return evolution::dg::dg_patch::element_variables_without_values<
      ElementVariables>(patch_elements_);
}

auto Patch::copy_element_variables(const Kokkos::DefaultExecutionSpace& exec,
                                   const EvolvedVariables& evolved_variables)
    -> std::vector<ElementVariables> {
  if (dt_variables_.number_of_elements() == 0) {
    // Before the first time derivative, uninitialized as on the host
    dt_variables_ = PatchVariables<dt_tags_on_device>{
        exec, number_of_grid_points(), number_of_batch_elements()};
  }
  auto& host_evolved =
      host_evolved_variables_.enqueue_copy(exec, evolved_variables);
  auto& host_dt = host_dt_variables_.enqueue_copy(exec, dt_variables_);
  exec.fence("gh::dg_patch::Patch::element_variables");
  return evolution::dg::dg_patch::element_variables_from_batches<
      ElementVariables>(patch_elements_, host_evolved, host_dt);
}

auto Patch::element_variables(const Kokkos::DefaultExecutionSpace& exec,
                              const EvolvedVariables& evolved_variables)
    -> std::vector<ElementVariables> {
  return copy_element_variables(exec, evolved_variables);
}

bool Patch::dense_output(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& /*evolved_variables*/,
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

auto Patch::dense_element_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& /*evolved_variables*/, const double /*time*/)
    -> std::vector<ElementVariables> {
  return copy_element_variables(exec, dense_evolved_variables_);
}

auto Patch::observable_sources(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables, const bool dense_output,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time)
    -> device_observable_sources {
  const EvolvedVariables& observed =
      dense_output ? dense_evolved_variables_ : evolved_variables;
  // The spatial metric, its inverse and the square root of its determinant,
  // as the compute tags of an element give them
  if (spatial_metric_.number_of_elements() != number_of_batch_elements()) {
    spatial_metric_ = PatchVariables<patches::spatial_metric_tags>{
        exec, number_of_grid_points(), number_of_batch_elements()};
  }
  patches::spatial_metric_on_device(
      exec, make_not_null(&spatial_metric_),
      get<::Tags::PatchView<gr::Tags::SpacetimeMetric<DataVector, 3>>>(
          observed));
  static const patches::NoVariables no_variables{};
  return observations_.sources(exec, patch_elements_, observed, no_variables,
                               spatial_metric_, damping_functions_, gauge_,
                               time, functions_of_time);
}

void Patch::prepare_send(const Kokkos::DefaultExecutionSpace& exec,
                         const EvolvedVariables& evolved_variables,
                         const TimeStepId& time_step_id,
                         const TimeStepId& next_time_step_id,
                         const domain::FunctionsOfTimeMap& functions_of_time) {
  const Kokkos::Profiling::ScopedRegion region{
      "gh::dg_patch::Patch::prepare_send"};
  // The stages of the substep, for profiling (host time: the kernels are only
  // enqueued, except where the host waits)
  std::optional<Kokkos::Profiling::ScopedRegion> stage{};
  stage.emplace("gh::dg_patch::geometry");
  const double time = time_step_id.substep_time();
  patch_elements_.update_geometry(exec, time, functions_of_time);
  std::array<ConstraintDamping::GaussianSum<3>, 3> gaussian_sums{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(gaussian_sums, i) = gsl::at(damping_functions_, i)
                                    ->as_gaussian_sum(time, functions_of_time);
  }
  gaussian_sums_.set(exec, gaussian_sums);

  // The volume terms
  stage.emplace("gh::dg_patch::volume_terms");
  const auto& meshes = patch_elements_.meshes();
  const auto& face_directions = patch_elements_.face_directions();
  using inverse_jacobian_tag =
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>;
  using geometry_tags = ::domain::inertial_geometry_tags<3, true>;
  constexpr size_t first_inverse_jacobian_component =
      tmpl::front<geometry_tags>::type::size();
  static_assert(
      std::is_same_v<tmpl::at_c<geometry_tags, 1>, inverse_jacobian_tag>);
  // With several meshes, the geometry of all grid points (see
  // `evolution::dg::dg_patch::PatchMeshes`)
  const bool several_meshes = meshes.has_several_meshes();
  const auto& inertial = several_meshes ? patch_elements_.inertial_of_all()
                                        : patch_elements_.geometry().inertial();
  const auto& logical_to_grid =
      several_meshes ? patch_elements_.logical_to_grid_of_all()
                     : patch_elements_.geometry().logical_to_grid();
  const VolumeTermsOnDevice::InverseJacobianView inverse_jacobian =
      Kokkos::subview(inertial.view(), Kokkos::ALL(),
                      Kokkos::make_pair(first_inverse_jacobian_component,
                                        first_inverse_jacobian_component + 9),
                      Kokkos::ALL());
  std::optional<VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>>
      mesh_velocity{};
  if (patch_elements_.mesh_is_moving()) {
    // With several meshes as one grid point per element, as the steps at each
    // grid point and the packaging read them
    mesh_velocity =
        get<::Tags::PatchView<::domain::Tags::MeshVelocityTensor<3>>>(
            meshes.points_as_elements(inertial));
  }
  // The coordinates as the steps at each grid point read them (with several
  // meshes as one grid point per element)
  volume_terms_.apply(
      exec, make_not_null(&volume_dt_), evolved_variables, inverse_jacobian,
      get<::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Grid>>>(
          meshes.points_as_elements(logical_to_grid)),
      get<::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Inertial>>>(
          meshes.points_as_elements(inertial)),
      mesh_velocity, gaussian_sums_.device_array());

  // The packaged data on the faces
  stage.emplace("gh::dg_patch::package_faces");
  auto& packaged_data = faces_.packaged_data();
  auto& normals = faces_.normals();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    package_data_on_faces_on_device(
        exec, make_not_null(&packaged_data[face]),
        make_not_null(&normals[face]), meshes, face_directions[face],
        evolved_variables, volume_terms_, inverse_jacobian, mesh_velocity);
  }
  // The data of the faces on external boundaries for their boundary
  // conditions, which the host applies after the wait below
  if (not boundary_faces_.empty()) {
    gather_boundary_inputs(
        exec, boundary_faces_, evolved_variables, volume_terms_, volume_dt_,
        several_meshes ? patch_elements_.inertial_of_all()
                       : patch_elements_.geometry().inertial());
  }
  // The faces that other patches read in device memory (complete after the
  // wait below, before the notices are sent), and the data of the outboxes
  // for remote patches, sent after the wait
  faces_.write(exec, patch_elements_, next_time_step_id.substep() == 0);
  faces_.enqueue_remote(exec);
  // The only wait for the device in a substep
  stage.emplace("gh::dg_patch::wait_for_device");
  check_last_step(exec);
  faces_.device_waited();
}

void Patch::compute_time_derivative(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepId& time_step_id,
    const domain::FunctionsOfTimeMap& /*functions_of_time*/) {
  const Kokkos::Profiling::ScopedRegion region{
      "gh::dg_patch::Patch::compute_time_derivative"};
  const auto record = history->insert(exec, time_step_id, true);
  dt_variables_ = TimeSteppers::derivative_batch<dt_tags_on_device>(
      record, *evolved_variables);
  deep_copy(exec, make_not_null(&dt_variables_), volume_dt_);
  // The boundary corrections of the faces with neighbors, filtered, and their
  // lifting. The boundary conditions on external boundaries only correct the
  // time derivatives (there are no boundary terms on their faces).
  static_assert(not BoundaryFaces::has_ghost_conditions,
                "Lift the boundary terms of the ghost conditions");
  typename Faces::Hooks hooks{};
  if (not boundary_faces_.empty()) {
    hooks.zero_external_corrections =
        [this, &exec](const size_t face,
                      const typename Faces::View& corrections) {
          boundary_faces_.zero_corrections(exec, corrections, face);
        };
  }
  faces_.compute_corrections(exec, patch_elements_, hooks);
  // The boundary conditions on external boundaries, from the data of the last
  // `prepare_send()` (which waited for the device), into pinned memory that
  // the device reads below
  if (not boundary_faces_.empty()) {
    boundary_faces_.apply(BoundaryCorrections::UpwindPenalty<3>{},
                          {.gauge_gathered = gauge_.has_value()},
                          time_step_id.substep_time(),
                          patch_elements_.mesh_is_moving());
  }
  for (size_t face = 0; face < patch_elements_.face_directions().size();
       ++face) {
    faces_.lift(exec, patch_elements_, face, dt_variables_.view());
  }
  // The corrections of the boundary conditions at the points of the faces on
  // external boundaries
  if (not boundary_faces_.empty()) {
    boundary_faces_.add_dt_corrections(exec, dt_variables_.view());
  }
  TimeSteppers::record_value_on_device(exec, record, *evolved_variables);
  // The data of the faces with neighbors of other equal-rate regions, as an
  // element records its mortar data with `LtsMode::Conservative`
  faces_.record_lts(exec, time_step_id, history->integration_order());
}

const LtsTimeStepper& Patch::lts_time_stepper(const TimeStepper& time_stepper) {
  const auto* const lts_time_stepper =
      dynamic_cast<const LtsTimeStepper*>(&time_stepper);
  if (lts_time_stepper == nullptr) {
    ERROR("Local time stepping needs an LtsTimeStepper.");
  }
  return *lts_time_stepper;
}

bool Patch::receive_lts(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
    const gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
        remote_inbox,
    const TimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id) {
  if (not faces_.has_lts_faces()) {
    return true;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "gh::dg_patch::Patch::receive_lts"};
  return faces_.receive_lts(exec, inbox, remote_inbox,
                            lts_time_stepper(time_stepper), time_step_id,
                            next_time_step_id);
}

void Patch::update_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id, const TimeDelta& time_step) {
  std::optional<Kokkos::Profiling::ScopedRegion> region{};
  region.emplace("gh::dg_patch::Patch::update_u");
  TimeSteppers::update_u_on_device(
      exec, evolved_variables, make_not_null(&stepper_errors_), history,
      time_stepper, time_step_id, next_time_step_id, time_step,
      stepper_tolerances_.estimates != StepperErrorTolerances::Estimates::None,
      stepper_tolerances_);
  if (faces_.has_lts_faces()) {
    // As `evolution::dg::Actions::ApplyLtsBoundaryCorrections` after the
    // update (not on steps that the self start discards), and
    // `CleanMortarHistory`
    region.emplace("gh::dg_patch::Patch::lts_corrections");
    faces_.add_lts_corrections(exec, patch_elements_, evolved_variables->view(),
                               lts_time_stepper(time_stepper), time_step_id,
                               next_time_step_id, time_step);
  }
  // As `dg::Actions::SpectralFilter` after the update
  region.emplace("gh::dg_patch::filter");
  faces_.filter_volume(exec, patch_elements_, evolved_variables->view(),
                       next_time_step_id.substep() == 0);
}

void Patch::check_last_step(const Kokkos::DefaultExecutionSpace& exec) {
  exec.fence("gh::dg_patch::Patch::check_last_step");
}

TimeSteppers::DeviceHistory<> Patch::initial_history(
    const TimeStepper& time_stepper) const {
  return patch_elements_.initial_history(
      time_stepper, TimeSteppers::history_values_of_batches<
                        typename EvolvedVariables::tags_list>(
                        number_of_grid_points(), number_of_batch_elements()));
}

void Patch::save_initial_values(const Kokkos::DefaultExecutionSpace& exec,
                                const EvolvedVariables& evolved_variables) {
  initial_values_.save(exec, evolved_variables);
}

void Patch::restore_initial_values(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables) const {
  initial_values_.restore(exec, evolved_variables);
}

void Patch::discard_initial_values() { initial_values_.discard(); }

void Patch::pup(PUP::er& p) {
  p | faces_;
  p | stepper_errors_;
}
}  // namespace gh::dg_patch

template class evolution::dg::dg_patch::DgPatchFaces<
    gh::packaged_data_tags, gh::evolved_tags_on_device>;
#endif  // SPECTRE_KOKKOS
