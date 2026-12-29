// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/PatchKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Domain.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchCoreKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ElementDataKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/MatrixProductsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryCorrections/Factory.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/CouplingKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/KastaunEtAl.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/NewmanHamlin.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PalenzuelaEtAl.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Patches/FixingAndRecoveryKokkos.tpp"
#include "Evolution/VariableFixing/LimitLorentzFactorOnDeviceKokkos.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/DefiniteIntegral.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/None.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/SelfStart.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeStepperOnDeviceKokkos.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeString.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
template <typename OrderedListOfPrimitiveRecoverySchemes>
Patch<OrderedListOfPrimitiveRecoverySchemes>::Patch(
    const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const std::vector<std::array<size_t, 3>>& initial_extents,
    const Spectral::Quadrature quadrature, const double time,
    const domain::FunctionsOfTimeMap& functions_of_time,
    const fd::Reconstructor<System>& reconstructor,
    const evolution::dg::subcell::fd::ReconstructionMethod
        reconstruction_method,
    const evolution::BoundaryCorrection& boundary_correction,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
    const VariableFixing::LimitLorentzFactor& limit_lorentz_factor,
    const ValenciaDivClean::FixConservatives& fix_conservatives,
    const ValenciaDivClean::PrimitiveFromConservativeOptions&
        primitive_from_conservative_options,
    const double constraint_damping_parameter,
    const std::array<const ConstraintDamping::DampingFunction<3, Frame::Grid>*,
                     3>& damping_functions,
    const std::optional<gh::gauges::DampedHarmonicOnDevice>& gauge,
    const std::vector<std::unique_ptr<
        Filters::Filter<3, typename System::variables_tag::tags_list>>>&
        filters,
    const std::vector<DirectionMap<
        3, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>&
        external_boundary_conditions)
    : Core(exec, domain, patch_table, patch, initial_refinement_levels, time,
           functions_of_time, "GhValenciaDivClean::dg_patch"),
      fixing_(exec, equation_of_state, fix_to_atmosphere, fix_conservatives,
              primitive_from_conservative_options),
      limit_lorentz_factor_(limit_lorentz_factor),
      constraint_damping_parameter_(constraint_damping_parameter),
      atmosphere_density_(
          atmosphere_density_of_time_derivative(fix_to_atmosphere)),
      gauge_(gauge),
      damping_functions_(damping_functions, time, functions_of_time,
                         "GhValenciaDivClean DG patch damping functions") {
  const auto* const correction =
      dynamic_cast<const BoundaryCorrectionOnDevice*>(&boundary_correction);
  if (correction == nullptr) {
    ERROR(
        "DG patches only support the product of the GH UpwindPenalty and "
        "the GRMHD Hll boundary corrections, but got "
        << pretty_type::get_runtime_type_name(boundary_correction));
  }
  boundary_correction_ =
      std::make_unique<BoundaryCorrectionOnDevice>(*correction);
  const auto& meshes = patch_elements_.meshes();
  const size_t number_of_elements = patch_elements_.number_of_elements();
  volume_terms_ = VolumeTermsOnDevice{exec, meshes, gauge_};
  // The fixing and the recovery decide some things per element (e.g. whether
  // the whole grid is below a density cutoff)
  if (meshes.has_several_meshes()) {
    std::vector<size_t> offsets(meshes.number_of_elements() + 1);
    for (size_t slot = 0; slot < offsets.size(); ++slot) {
      offsets[slot] = meshes.offset(slot);
    }
    fixing_.set_element_offsets(std::move(offsets),
                                meshes.device_tables().offsets);
  }
  fixing_metric_ = PatchVariables<subcell::fixing_metric_tags>{
      exec, number_of_grid_points(), number_of_batch_elements()};

  // The faces of the elements and their boundary corrections, with the faces
  // with FD neighbors of this system, and the faces on external boundaries
  set_up_faces(
      exec, domain, patch_table, patch, initial_refinement_levels,
      initial_extents, quadrature, filters,
      [](const Kokkos::DefaultExecutionSpace& local_exec,
         const Filters::SphericalShell<subcell::evolved_tags_on_device>& filter,
         const Mesh<3>& mesh, const std::vector<Direction<3>>& face_directions,
         std::vector<size_t> slots, const size_t number_of_slots) {
        return make_device_shell_filter(local_exec, filter, mesh,
                                        face_directions, std::move(slots),
                                        number_of_slots);
      },
      [](const Kokkos::DefaultExecutionSpace& local_exec,
         const gsl::not_null<PatchVariables<subcell::evolved_tags_on_device>*>
             corrections,
         const PatchVariables<packaged_data_tags>& interior,
         const PatchVariables<packaged_data_tags>& exterior,
         const Kokkos::View<const bool*>& elements,
         const Kokkos::View<const size_t*>& points) {
        boundary_terms_on_device(local_exec, corrections, interior, exterior,
                                 elements, points);
      },
      external_boundary_conditions,
      [&](const evolution::dg::dg_patch::NonconformingAndFdFaces&
              nonconforming_and_fd_faces) {
        // The faces with FD neighbors, of the elements of each mesh
        std::vector<std::vector<FdNeighborFaces::Face>> fd_neighbor_faces(
            meshes.number_of_meshes());
        for (size_t f = 0; f < nonconforming_and_fd_faces.size(); ++f) {
          if (nonconforming_and_fd_faces.neighbor_is_fd(f)) {
            const auto [slot, face] =
                patch_elements_.nonconforming_and_fd_faces()[f];
            const Element<3>& element = patch_elements_.elements()[slot];
            const Direction<3>& direction =
                patch_elements_.face_directions()[face];
            const auto& neighbors = element.neighbors().at(direction);
            const ElementId<3>& neighbor = *neighbors.begin();
            const size_t mesh_index = meshes.mesh_of_slot(slot);
            fd_neighbor_faces[mesh_index].push_back(
                {.slot = slot - meshes.first_slot(mesh_index),
                 .face = face,
                 .neighbor_patch = patch_table.location(neighbor).patch,
                 .neighbor_face = DirectionalId<3>{
                     neighbors.orientation(neighbor)(direction.opposite()),
                     neighbor}});
          }
        }
        FdNeighborFaces::FaceBatches face_batches{
            .face_points = {}, .number_of_slots = number_of_elements};
        for (const auto& direction : patch_elements_.face_directions()) {
          face_batches.face_points.push_back(
              meshes.face_points(direction.dimension()));
        }
        for (size_t mesh_index = 0; mesh_index < fd_neighbor_faces.size();
             ++mesh_index) {
          if (fd_neighbor_faces[mesh_index].empty()) {
            continue;
          }
          const size_t first_slot = meshes.first_slot(mesh_index);
          face_batches.first_slot = first_slot;
          fd_neighbor_faces_.emplace_back(
              exec, patch, meshes.mesh(mesh_index),
              std::vector<Element<3>>{
                  std::next(patch_elements_.elements().begin(),
                            static_cast<std::ptrdiff_t>(first_slot)),
                  std::next(
                      patch_elements_.elements().begin(),
                      static_cast<std::ptrdiff_t>(
                          first_slot + meshes.number_of_slots(mesh_index)))},
              patch_elements_.face_directions(), fd_neighbor_faces[mesh_index],
              reconstructor, reconstruction_method, fix_to_atmosphere,
              face_batches);
          fd_neighbor_face_meshes_.push_back(mesh_index);
        }
        std::vector<FdNeighborFaces*> parts{};
        parts.reserve(fd_neighbor_faces_.size());
        for (auto& part : fd_neighbor_faces_) {
          parts.push_back(&part);
        }
        FdNeighborFaces::publish_outboxes(exec, patch, parts);

        // The FD patches that read their data in device memory
        std::vector<size_t> fd_neighbor_patches{};
        for (const auto& part : fd_neighbor_faces_) {
          std::vector<size_t> union_of_patches{};
          std::ranges::set_union(fd_neighbor_patches,
                                 part.device_neighbor_patches(),
                                 std::back_inserter(union_of_patches));
          fd_neighbor_patches = std::move(union_of_patches);
        }
        return fd_neighbor_patches;
      });
  use_hydro_speeds_.resize(patch_elements_.face_directions().size());
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::initial_state(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Variables<patches::initial_data_tags>>& initial_data)
    -> tuples::tagged_tuple_from_typelist<state_tags> {
  const size_t number_of_points = number_of_grid_points();
  const size_t number_of_batch_elements = this->number_of_batch_elements();
  const auto device_batch = evolution::dg::dg_patch::batch_from_elements(
      exec, patch_elements_, initial_data);

  tuples::tagged_tuple_from_typelist<state_tags> result{
      EvolvedVariables{exec, number_of_points, number_of_batch_elements},
      PrimitiveVariables{exec, number_of_points, number_of_batch_elements}};
  auto& evolved_variables = get<evolved_variables_tag>(result);
  auto& primitives = get<primitive_variables_tag>(result);
  copy_tensors<subcell::gh_tags_on_device>(
      exec, make_not_null(&evolved_variables), device_batch);
  copy_tensors<hydro::grmhd_tags<DataVector>>(exec, make_not_null(&primitives),
                                              device_batch);
  update_fixing_metric(exec, evolved_variables);
  // As `initialize_initial_data_dependent_quantities_actions` of the
  // executable: before and after the initial TCI, after which
  // `ResizeAndComputePrims` recovers the primitive variables on the DG grid
  // (with the fixed primitive variables as the initial guess)
  for (size_t i = 0; i < 2; ++i) {
    if (i == 1) {
      fixing_.reset_statuses(exec);
      fixing_.recover_primitives(exec, evolved_variables,
                                 make_not_null(&primitives), fixing_metric_);
      fixing_.copy_statuses_to_host(exec);
      fixing_.check(exec, patch_elements_, number_of_points, 0);
    }
    fixing_.fix_to_atmosphere_now(exec, make_not_null(&primitives),
                                  fixing_metric_, patch_elements_);
    VariableFixing::limit_lorentz_factor_on_device(
        exec, make_not_null(&primitives), limit_lorentz_factor_);
    fixing_.compute_conservatives(exec, make_not_null(&evolved_variables),
                                  primitives, fixing_metric_);
  }
  return result;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::
    element_variables_without_values() const -> std::vector<ElementVariables> {
  return evolution::dg::dg_patch::element_variables_without_values<
      ElementVariables>(patch_elements_);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::copy_element_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& primitives) -> std::vector<ElementVariables> {
  auto [host_evolved, host_dt] = enqueue_host_copies(exec, evolved_variables);
  auto& host_primitives = host_primitives_.enqueue_copy(exec, primitives);
  exec.fence("grmhd::GhValenciaDivClean::dg_patch::Patch::element_variables");
  return evolution::dg::dg_patch::element_variables_from_batches<
      ElementVariables>(patch_elements_, host_evolved, host_primitives,
                        host_dt);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::element_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& primitives) -> std::vector<ElementVariables> {
  return copy_element_variables(exec, evolved_variables, primitives);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
bool Patch<OrderedListOfPrimitiveRecoverySchemes>::dense_output(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& /*evolved_variables*/,
    const PrimitiveVariables& primitives,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const double time) {
  // As `fd_patch::Patch::dense_output`
  if (dense_primitives_.number_of_elements() == 0) {
    const size_t number_of_elements = number_of_batch_elements();
    dense_primitives_ =
        PrimitiveVariables{exec, number_of_grid_points(), number_of_elements};
    dense_fixing_metric_ = PatchVariables<subcell::fixing_metric_tags>{
        exec, number_of_grid_points(), number_of_elements};
    dense_statuses_ = typename ValenciaDivClean::patches::FixingAndRecovery<
        OrderedListOfPrimitiveRecoverySchemes>::Statuses{exec};
  }
  if (not dense_update(exec, history, time_stepper, time)) {
    return false;
  }
  deep_copy(exec, make_not_null(&dense_primitives_), primitives);
  dense_statuses_.reset(exec);
  subcell::fixing_metric_on_device(
      exec, make_not_null(&dense_fixing_metric_),
      get<::Tags::PatchView<gr::Tags::SpacetimeMetric<DataVector, 3>>>(
          dense_evolved_variables_));
  fixing_.fix_conservatives_and_recover_primitives(
      exec, make_not_null(&dense_evolved_variables_),
      make_not_null(&dense_primitives_), dense_fixing_metric_,
      make_not_null(&dense_statuses_));
  dense_statuses_.copy_to_host(exec);
  return true;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::dense_element_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& /*evolved_variables*/,
    const PrimitiveVariables& /*primitives*/, const double time)
    -> std::vector<ElementVariables> {
  auto result =
      copy_element_variables(exec, dense_evolved_variables_, dense_primitives_);
  dense_statuses_.check(
      exec, patch_elements_, number_of_grid_points(), 0,
      MakeString{} << "the dense output at time " << time << " of ");
  return result;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::observable_sources(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& primitives, const bool dense_output,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time)
    -> device_observable_sources {
  if (dense_output) {
    dense_statuses_.check(
        exec, patch_elements_, number_of_grid_points(), 0,
        MakeString{} << "the dense output at time " << time << " of ");
  }
  return observations_.sources(
      exec, patch_elements_,
      dense_output ? dense_evolved_variables_ : evolved_variables,
      dense_output ? dense_primitives_ : primitives,
      dense_output ? dense_fixing_metric_ : fixing_metric_,
      damping_functions_.functions(), gauge_, time, functions_of_time);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::prepare_send(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& primitives, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::Patch::prepare_send"};
  // The stages of the substep, for profiling (host time: the kernels are only
  // enqueued, except where the host waits)
  std::optional<Kokkos::Profiling::ScopedRegion> stage{};
  stage.emplace("GhValenciaDivClean::dg_patch::geometry");
  const double time = time_step_id.substep_time();
  const VolumeGeometry geometry =
      update_geometry(exec, time, functions_of_time);
  damping_functions_.update(exec, time, functions_of_time);

  // The volume terms
  stage.emplace("GhValenciaDivClean::dg_patch::volume_terms");
  const auto& meshes = patch_elements_.meshes();
  const auto& face_directions = patch_elements_.face_directions();
  std::optional<
      VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::DivMeshVelocity>>
      div_mesh_velocity{};
  if (patch_elements_.mesh_is_moving()) {
    // With several meshes as one grid point per element, as the steps at each
    // grid point read them
    div_mesh_velocity =
        get<::Tags::PatchView<evolution::dg::dg_patch::Tags::DivMeshVelocity>>(
            meshes.points_as_elements(
                meshes.has_several_meshes()
                    ? patch_elements_.div_mesh_velocity_of_all()
                    : patch_elements_.geometry().div_mesh_velocity()));
  }
  volume_terms_.apply(exec, make_not_null(&volume_dt_), evolved_variables,
                      primitives, geometry.inverse_jacobian,
                      geometry.grid_coordinates, geometry.inertial_coordinates,
                      geometry.mesh_velocity, div_mesh_velocity,
                      damping_functions_.device_array(),
                      constraint_damping_parameter_, atmosphere_density_);

  // The packaged data on the faces
  stage.emplace("GhValenciaDivClean::dg_patch::package_faces");
  auto& packaged_data = faces_.packaged_data();
  auto& normals = faces_.normals();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    package_data_on_faces_on_device(
        exec, make_not_null(&packaged_data[face]),
        make_not_null(&normals[face]), make_not_null(&use_hydro_speeds_[face]),
        meshes, face_directions[face], evolved_variables, primitives,
        volume_terms_, geometry.inverse_jacobian, geometry.mesh_velocity,
        boundary_correction_->valencia_correction(),
        fixing_.equation_of_state());
  }
  // The data of the faces on external boundaries for their boundary
  // conditions, which the host applies after the wait below
  if (not boundary_faces_.empty()) {
    gather_boundary_inputs(exec, boundary_faces_, evolved_variables, primitives,
                           volume_terms_, volume_dt_, *geometry.inertial);
  }
  // The faces that other patches read in device memory (complete after the
  // wait below, before the notices are sent)
  const size_t device_data_buffer =
      faces_.write(exec, patch_elements_, next_time_step_id.substep() == 0,
                   step_number_within_slab_);
  // The data of the elements with FD neighbors: the outboxes for the FD
  // patches (in the same buffer as the faces exchanged with DG patches), and
  // the first steps of the reconstruction of the neighbors' data
  // (those of the elements of each mesh from that mesh's segment of the
  // volume data)
  for (size_t k = 0; k < fd_neighbor_faces_.size(); ++k) {
    const size_t mesh_index = fd_neighbor_face_meshes_[k];
    fd_neighbor_faces_[k].gather(
        exec, meshes.segment(evolved_variables, mesh_index),
        meshes.segment(primitives, mesh_index),
        meshes.segment(volume_terms_.gammas(), mesh_index),
        meshes.has_several_meshes()
            ? meshes.segment(patch_elements_.inertial_of_all(), mesh_index)
            : patch_elements_.geometry().inertial(),
        patch_elements_.mesh_is_moving(), normals, packaged_data,
        device_data_buffer);
  }
  // The data of the outboxes for remote patches, sent after the wait below
  faces_.enqueue_remote(exec);
  // The only wait for the device in a substep: the failures of the last
  // substep are reported before its state is sent
  stage.emplace("GhValenciaDivClean::dg_patch::wait_for_device");
  check_last_step(exec);
  finish_sending(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::compute_time_derivative(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<PrimitiveVariables*> /*primitives*/,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepId& time_step_id,
    const domain::FunctionsOfTimeMap& /*functions_of_time*/) {
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::Patch::compute_time_derivative"};
  // The failures of this substep are recorded on the device and reported by
  // `check_last_step()`
  fixing_.reset_statuses(exec);
  const auto record =
      begin_time_derivative(exec, *evolved_variables, history, time_step_id);

  std::optional<Kokkos::Profiling::ScopedRegion> stage{};
  if (not fd_neighbor_faces_.empty()) {
    stage.emplace("GhValenciaDivClean::dg_patch::fd_neighbor_faces");
    // The neighbors' data of faces with FD neighbors, reconstructed from their
    // ghost cells
    for (auto& part : fd_neighbor_faces_) {
      part.reconstruct(exec, faces_.device_notices(),
                       boundary_correction_->valencia_correction(),
                       fixing_.equation_of_state());
    }
  }
  stage.reset();

  // The boundary corrections, with those of the faces with FD neighbors from
  // the reconstructed data
  typename Faces::Hooks hooks{};
  if (not fd_neighbor_faces_.empty()) {
    hooks.fd_exterior = [this, &exec](const size_t face,
                                      const typename Faces::View& exterior) {
      for (const auto& part : fd_neighbor_faces_) {
        part.scatter_exterior(exec, face, exterior);
      }
    };
  }
  finish_time_derivative(exec, *evolved_variables, history, record,
                         time_step_id, std::move(hooks), *boundary_correction_,
                         {.equation_of_state = &fixing_.equation_of_state(),
                          .gauge_gathered = volume_terms_.gauge().has_value()});
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::update_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<PrimitiveVariables*> primitives,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id, const TimeDelta& time_step) {
  update_u_and_filter(exec, evolved_variables, history, time_stepper,
                      time_step_id, next_time_step_id, time_step);
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::fix_and_recover"};

  // As `TciAndRollback` for elements that can't use FD (its DG-only
  // mutators), with the metric of the updated spacetime
  update_fixing_metric(exec, *evolved_variables);
  fixing_.fix_conservatives_and_recover_primitives(exec, evolved_variables,
                                                   primitives, fixing_metric_);
  fix_primitives_and_update_conservatives(exec, evolved_variables, primitives);
  fixing_.copy_statuses_to_host(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::fix_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<PrimitiveVariables*> primitives) {
  update_fixing_metric(exec, *evolved_variables);
  fix_primitives_and_update_conservatives(exec, evolved_variables, primitives);
  fixing_.copy_statuses_to_host(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::
    fix_primitives_and_update_conservatives(
        const Kokkos::DefaultExecutionSpace& exec,
        const gsl::not_null<EvolvedVariables*> evolved_variables,
        const gsl::not_null<PrimitiveVariables*> primitives) {
  fixing_.fix_to_atmosphere(exec, primitives, fixing_metric_);
  VariableFixing::limit_lorentz_factor_on_device(exec, primitives,
                                                 limit_lorentz_factor_);
  fixing_.compute_conservatives(exec, evolved_variables, *primitives,
                                fixing_metric_);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::update_fixing_metric(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables) {
  subcell::fixing_metric_on_device(
      exec, make_not_null(&fixing_metric_),
      get<::Tags::PatchView<gr::Tags::SpacetimeMetric<DataVector, 3>>>(
          evolved_variables));
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::check_last_step(
    const Kokkos::DefaultExecutionSpace& exec) const {
  fixing_.check(exec, patch_elements_, number_of_grid_points(), 0);
  // After the wait in `fixing_.check`
  for (const auto& part : fd_neighbor_faces_) {
    part.check_last_step();
  }
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::save_initial_values(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& primitives) {
  initial_values_.save(exec, evolved_variables, primitives);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::restore_initial_values(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<PrimitiveVariables*> primitives) const {
  initial_values_.restore(exec, evolved_variables, primitives);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::discard_initial_values() {
  initial_values_.discard();
}

template class Patch<
    tmpl::list<ValenciaDivClean::PrimitiveRecoverySchemes::KastaunEtAl,
               ValenciaDivClean::PrimitiveRecoverySchemes::NewmanHamlin,
               ValenciaDivClean::PrimitiveRecoverySchemes::PalenzuelaEtAl>>;
}  // namespace grmhd::GhValenciaDivClean::dg_patch

template class evolution::dg::dg_patch::DgPatchFaces<
    grmhd::GhValenciaDivClean::packaged_data_tags,
    grmhd::GhValenciaDivClean::subcell::evolved_tags_on_device>;
template class evolution::dg::dg_patch::DgPatchCore<
    grmhd::GhValenciaDivClean::packaged_data_tags,
    grmhd::GhValenciaDivClean::subcell::evolved_tags_on_device,
    grmhd::GhValenciaDivClean::dg_patch::BoundaryFacesPolicy>;
#endif  // SPECTRE_KOKKOS
