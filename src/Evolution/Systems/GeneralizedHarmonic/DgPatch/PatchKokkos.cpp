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
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchCoreKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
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
    : Core(exec, domain, patch_table, patch, initial_refinement_levels, time,
           functions_of_time, "gh::dg_patch"),
      gauge_(gauge),
      damping_functions_(damping_functions, time, functions_of_time,
                         "GH DG patch damping functions") {
  if (dynamic_cast<const BoundaryCorrections::UpwindPenalty<3>*>(
          &boundary_correction) == nullptr) {
    ERROR(
        "GH DG patches only support the UpwindPenalty boundary correction, "
        "but got "
        << pretty_type::get_runtime_type_name(boundary_correction));
  }
  volume_terms_ = VolumeTermsOnDevice{exec, patch_elements_.meshes(), gauge_};
  // The faces of the elements and their boundary corrections, and the faces on
  // external boundaries
  set_up_faces(
      exec, domain, patch_table, patch, initial_refinement_levels,
      initial_extents, quadrature, filters,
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
      },
      external_boundary_conditions);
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
  auto [host_evolved, host_dt] = enqueue_host_copies(exec, evolved_variables);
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
  return dense_update(exec, history, time_stepper, time);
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
                               spatial_metric_, damping_functions_.functions(),
                               gauge_, time, functions_of_time);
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
  const VolumeGeometry geometry =
      update_geometry(exec, time, functions_of_time);
  damping_functions_.update(exec, time, functions_of_time);

  // The volume terms
  stage.emplace("gh::dg_patch::volume_terms");
  volume_terms_.apply(exec, make_not_null(&volume_dt_), evolved_variables,
                      geometry.inverse_jacobian, geometry.grid_coordinates,
                      geometry.inertial_coordinates, geometry.mesh_velocity,
                      damping_functions_.device_array());

  // The packaged data on the faces
  stage.emplace("gh::dg_patch::package_faces");
  const auto& meshes = patch_elements_.meshes();
  const auto& face_directions = patch_elements_.face_directions();
  auto& packaged_data = faces_.packaged_data();
  auto& normals = faces_.normals();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    package_data_on_faces_on_device(exec, make_not_null(&packaged_data[face]),
                                    make_not_null(&normals[face]), meshes,
                                    face_directions[face], evolved_variables,
                                    volume_terms_, geometry.inverse_jacobian,
                                    geometry.mesh_velocity);
  }
  // The data of the faces on external boundaries for their boundary
  // conditions, which the host applies after the wait below
  if (not boundary_faces_.empty()) {
    gather_boundary_inputs(exec, boundary_faces_, evolved_variables,
                           volume_terms_, volume_dt_, *geometry.inertial);
  }
  // The faces that other patches read in device memory (complete after the
  // wait below, before the notices are sent), and the data of the outboxes
  // for remote patches, sent after the wait
  faces_.write(exec, patch_elements_, next_time_step_id.substep() == 0,
               step_number_within_slab_);
  faces_.enqueue_remote(exec);
  // The only wait for the device in a substep
  stage.emplace("gh::dg_patch::wait_for_device");
  check_last_step(exec);
  finish_sending(exec);
}

void Patch::compute_time_derivative(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepId& time_step_id,
    const domain::FunctionsOfTimeMap& /*functions_of_time*/) {
  const Kokkos::Profiling::ScopedRegion region{
      "gh::dg_patch::Patch::compute_time_derivative"};
  const auto record =
      begin_time_derivative(exec, *evolved_variables, history, time_step_id);
  // The boundary conditions on external boundaries only correct the time
  // derivatives (there are no boundary terms on their faces)
  finish_time_derivative(exec, *evolved_variables, history, record,
                         time_step_id, {},
                         BoundaryCorrections::UpwindPenalty<3>{},
                         {.gauge_gathered = gauge_.has_value()});
}

void Patch::update_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id, const TimeDelta& time_step) {
  update_u_and_filter(exec, evolved_variables, history, time_stepper,
                      time_step_id, next_time_step_id, time_step);
}

void Patch::check_last_step(const Kokkos::DefaultExecutionSpace& exec) {
  exec.fence("gh::dg_patch::Patch::check_last_step");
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
}  // namespace gh::dg_patch

// Explicitly, since the inline members of `DgPatchFaces` that use it don't
// instantiate it with nvcc
template class evolution::dg::dg_patch::LtsFaces<gh::packaged_data_tags,
                                                 gh::evolved_tags_on_device>;
template class evolution::dg::dg_patch::DgPatchFaces<
    gh::packaged_data_tags, gh::evolved_tags_on_device>;
template class evolution::dg::dg_patch::DgPatchCore<
    gh::packaged_data_tags, gh::evolved_tags_on_device,
    gh::dg_patch::BoundaryFacesPolicy>;
#endif  // SPECTRE_KOKKOS
