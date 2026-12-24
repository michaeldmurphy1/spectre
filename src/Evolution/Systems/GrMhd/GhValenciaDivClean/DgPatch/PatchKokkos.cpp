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
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchFacesKokkos.tpp"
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
    : patch_elements_(exec, domain, patch_table, patch,
                      initial_refinement_levels, time, functions_of_time),
      fixing_(exec, equation_of_state, fix_to_atmosphere, fix_conservatives,
              primitive_from_conservative_options),
      limit_lorentz_factor_(limit_lorentz_factor),
      constraint_damping_parameter_(constraint_damping_parameter),
      atmosphere_density_(
          atmosphere_density_of_time_derivative(fix_to_atmosphere)),
      gauge_(gauge) {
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
  // Errors if a damping function isn't a sum of Gaussians
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(damping_functions_, i) = gsl::at(damping_functions, i)->get_clone();
    (void)gsl::at(damping_functions_, i)
        ->as_gaussian_sum(time, functions_of_time);
  }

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
  volume_dt_ = PatchVariables<subcell::dt_tags_on_device>{
      exec, number_of_grid_points(), number_of_batch_elements()};
  fixing_metric_ = PatchVariables<subcell::fixing_metric_tags>{
      exec, number_of_grid_points(), number_of_batch_elements()};
  stepper_errors_.resize(number_of_batch_elements());

  // The faces of the elements and their boundary corrections, with the faces
  // with FD neighbors of this system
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
      }};
  // The faces on external boundaries and their boundary conditions
  {
    std::vector<std::unique_ptr<BoundaryFaces::BoundaryCondition>>
        boundary_conditions{};
    for (const auto& [slot, face] : patch_elements_.boundary_faces()) {
      const ElementId<3>& id = patch_elements_.elements()[slot].id();
      const Direction<3>& direction = patch_elements_.face_directions()[face];
      const auto& condition =
          external_boundary_conditions.at(id.block_id()).at(direction);
      if (dynamic_cast<const BoundaryFaces::BoundaryCondition*>(
              condition.get()) == nullptr) {
        ERROR("DG patches don't support the boundary condition "
              << pretty_type::get_runtime_type_name(*condition)
              << " of the element " << id << " in the direction " << direction);
      }
      boundary_conditions.emplace_back(
          dynamic_cast<BoundaryFaces::BoundaryCondition*>(
              condition->get_clone().release()));
    }
    boundary_faces_ =
        BoundaryFaces{exec, patch_elements_, std::move(boundary_conditions)};
  }
  use_hydro_speeds_.resize(patch_elements_.face_directions().size());
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::initial_state(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Variables<patches::initial_data_tags>>& initial_data)
    -> tuples::tagged_tuple_from_typelist<state_tags> {
  const size_t number_of_elements = patch_elements_.number_of_elements();
  const size_t number_of_points = number_of_grid_points();
  const size_t number_of_batch_elements = this->number_of_batch_elements();
  if (initial_data.size() != number_of_elements) {
    ERROR("Got the initial data of " << initial_data.size()
                                     << " elements, but the patch has "
                                     << number_of_elements);
  }
  const ElementMajorPatchVariables<patches::initial_data_tags,
                                   Kokkos::HostSpace>
      host_batch{Kokkos::DefaultHostExecutionSpace{}, number_of_points,
                 number_of_batch_elements};
  if (patch_elements_.has_several_meshes()) {
    // Each element's points at its offset among all points
    const auto& meshes = patch_elements_.meshes();
    const auto& host_view = host_batch.view();
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      const size_t offset = meshes.offset(slot);
      size_t component = 0;
      tmpl::for_each<patches::initial_data_tags>(
          [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
            for (const auto& tensor_component : get<Tag>(initial_data[slot])) {
              for (size_t i = 0; i < tensor_component.size(); ++i) {
                host_view(offset + i, component, 0) = tensor_component[i];
              }
              ++component;
            }
          });
    }
  } else {
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      Variables<patches::initial_data_tags> element{};
      set_data_ref_to_element(make_not_null(&element), host_batch, slot);
      element.assign_subset(initial_data[slot]);
    }
  }
  PatchVariables<patches::initial_data_tags> device_batch{
      exec, number_of_points, number_of_batch_elements};
  deep_copy(exec, make_not_null(&device_batch), host_batch);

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
  // The host batch must stay valid until the copy is done
  exec.fence("grmhd::GhValenciaDivClean::dg_patch::Patch::initial_state");
  return result;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::
    element_variables_without_values() const -> std::vector<ElementVariables> {
  std::vector<ElementVariables> result(patch_elements_.number_of_elements());
  for (size_t slot = 0; slot < result.size(); ++slot) {
    tmpl::for_each<patches::element_variables_tags>(
        [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          get<Tag>(result[slot])
              .initialize(
                  patch_elements_.slot_meshes()[slot].number_of_grid_points());
        });
  }
  return result;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::copy_element_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& primitives) -> std::vector<ElementVariables> {
  if (dt_variables_.number_of_elements() == 0) {
    // Before the first time derivative, uninitialized as on the host
    dt_variables_ = PatchVariables<subcell::dt_tags_on_device>{
        exec, number_of_grid_points(), number_of_batch_elements()};
  }
  auto& host_evolved =
      host_evolved_variables_.enqueue_copy(exec, evolved_variables);
  auto& host_primitives = host_primitives_.enqueue_copy(exec, primitives);
  auto& host_dt = host_dt_variables_.enqueue_copy(exec, dt_variables_);
  exec.fence("grmhd::GhValenciaDivClean::dg_patch::Patch::element_variables");
  using tags = patches::element_variables_tags;
  std::vector<ElementVariables> result(patch_elements_.number_of_elements());
  if (patch_elements_.has_several_meshes()) {
    // Copies of each element's points at its offset among all points
    const auto& meshes = patch_elements_.meshes();
    const auto copy_to = [&meshes]<typename Vars, typename Host>(
                             const gsl::not_null<Vars*> vars, const Host& host,
                             const size_t slot) {
      const size_t points = meshes.slot_mesh(slot).number_of_grid_points();
      const size_t offset = meshes.offset(slot);
      vars->initialize(points);
      const auto& view = host.view();
      double* const data = vars->data();
      for (size_t c = 0; c < view.extent(1); ++c) {
        for (size_t i = 0; i < points; ++i) {
          gsl::at(gsl::span<double>{data, vars->size()}, c * points + i) =
              view(offset + i, c, 0);
        }
      }
    };
    for (size_t slot = 0; slot < result.size(); ++slot) {
      copy_to(make_not_null(&get<tmpl::at_c<tags, 0>>(result[slot])),
              host_evolved, slot);
      copy_to(make_not_null(&get<tmpl::at_c<tags, 1>>(result[slot])),
              host_primitives, slot);
      copy_to(make_not_null(&get<tmpl::at_c<tags, 2>>(result[slot])), host_dt,
              slot);
    }
    return result;
  }
  for (size_t slot = 0; slot < result.size(); ++slot) {
    set_data_ref_to_element(
        make_not_null(&get<tmpl::at_c<tags, 0>>(result[slot])), host_evolved,
        slot);
    set_data_ref_to_element(
        make_not_null(&get<tmpl::at_c<tags, 1>>(result[slot])), host_primitives,
        slot);
    set_data_ref_to_element(
        make_not_null(&get<tmpl::at_c<tags, 2>>(result[slot])), host_dt, slot);
  }
  return result;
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
  if (dense_evolved_variables_.number_of_elements() == 0) {
    const size_t number_of_elements = number_of_batch_elements();
    dense_evolved_variables_ =
        EvolvedVariables{exec, number_of_grid_points(), number_of_elements};
    dense_primitives_ =
        PrimitiveVariables{exec, number_of_grid_points(), number_of_elements};
    dense_fixing_metric_ = PatchVariables<subcell::fixing_metric_tags>{
        exec, number_of_grid_points(), number_of_elements};
    dense_statuses_ = typename ValenciaDivClean::patches::FixingAndRecovery<
        OrderedListOfPrimitiveRecoverySchemes>::Statuses{exec};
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
  // The quadrature weights of `definite_integral` on a mesh, with which the
  // elements compute their volume
  const auto weights_of_mesh = [&exec](const Mesh<3>& mesh) {
    const size_t number_of_points = mesh.number_of_grid_points();
    const Kokkos::View<double*, Kokkos::HostSpace> host_weights{
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
                           "GhValenciaDivClean DG patch observation weights"),
        number_of_points};
    DataVector unit(number_of_points, 0.0);
    for (size_t i = 0; i < number_of_points; ++i) {
      unit[i] = 1.0;
      host_weights(i) = definite_integral(unit, mesh);
      unit[i] = 0.0;
    }
    Kokkos::View<double*> weights{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "GhValenciaDivClean DG patch observation weights"),
        number_of_points};
    Kokkos::deep_copy(exec, weights, host_weights);
    // The host weights are freed when this returns
    exec.fence("GhValenciaDivClean DG patch observation weights");
    return weights;
  };
  if (patch_elements_.has_several_meshes()) {
    return several_meshes_observable_sources(
        exec, evolved_variables, primitives, dense_output, time,
        functions_of_time, weights_of_mesh);
  }
  const Mesh<3>& mesh = patch_elements_.dg_mesh();
  const size_t number_of_points = mesh.number_of_grid_points();
  if (observation_weights_.extent(0) != number_of_points) {
    observation_weights_ = weights_of_mesh(mesh);
  }
  // The geometry at the time of the observation: that of the last substep
  // unless the mesh moves
  const auto& geometry = patch_elements_.geometry();
  typename device_observable_sources::Geometry observation_geometry{
      &geometry.inertial()};
  if (patch_elements_.mesh_is_moving()) {
    if (observation_geometry_.number_of_elements() !=
        patch_elements_.number_of_elements()) {
      observation_geometry_ =
          PatchVariables<::domain::inertial_geometry_tags<3, false>>{
              exec, number_of_points, patch_elements_.number_of_elements()};
    }
    ::domain::inertial_geometry_on_device<false>(
        exec, make_not_null(&observation_geometry_), geometry.logical_to_grid(),
        patch_elements_.device_maps_at(exec, time, functions_of_time));
    observation_geometry = &observation_geometry_;
  }
  // The damping functions at the time of the observation
  std::array<ConstraintDamping::GaussianSum<3>, 3> gaussian_sums{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(gaussian_sums, i) = gsl::at(damping_functions_, i)
                                    ->as_gaussian_sum(time, functions_of_time);
  }
  observation_gaussian_sums_.set(exec, gaussian_sums);
  const auto& logical_to_grid = geometry.logical_to_grid();
  return device_observable_sources{
      .evolved_variables =
          dense_output ? &dense_evolved_variables_ : &evolved_variables,
      .primitives = dense_output ? &dense_primitives_ : &primitives,
      .fixing_metric = dense_output ? &dense_fixing_metric_ : &fixing_metric_,
      .geometry = observation_geometry,
      .grid_coordinates = patches::ObservablesKokkos_detail::components<
          ::domain::Tags::Coordinates<3, Frame::Grid>>(
          logical_to_grid, {0, logical_to_grid.number_of_elements()}),
      .damping_functions = observation_gaussian_sums_.device_array(),
      .gauge = gauge_,
      .mesh = mesh,
      .weights = observation_weights_,
      .buffers = &device_observables_scratch_};
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename WeightsOfMesh>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::
    several_meshes_observable_sources(
        const Kokkos::DefaultExecutionSpace& exec,
        const EvolvedVariables& evolved_variables,
        const PrimitiveVariables& primitives, const bool dense_output,
        const double time, const domain::FunctionsOfTimeMap& functions_of_time,
        const WeightsOfMesh& weights_of_mesh) -> device_observable_sources {
  const auto& meshes = patch_elements_.meshes();
  const size_t number_of_meshes = meshes.number_of_meshes();
  if (observation_weights_of_meshes_.size() != number_of_meshes) {
    observation_weights_of_meshes_.clear();
    for (size_t m = 0; m < number_of_meshes; ++m) {
      observation_weights_of_meshes_.push_back(weights_of_mesh(meshes.mesh(m)));
    }
    observation_scratches_ =
        std::vector<evolution::patches::device_compute::Scratch>(
            number_of_meshes);
  }
  // The geometry of all grid points at the time of the observation: that of
  // the last substep unless the mesh moves
  const bool moving = patch_elements_.mesh_is_moving();
  if (moving) {
    if (observation_geometry_.number_of_grid_points() !=
        meshes.number_of_points()) {
      observation_geometry_ =
          PatchVariables<::domain::inertial_geometry_tags<3, false>>{
              exec, meshes.number_of_points(), 1};
    }
    ::domain::inertial_geometry_on_device<false>(
        exec, make_not_null(&observation_geometry_),
        patch_elements_.logical_to_grid_of_all(),
        patch_elements_.device_maps_at(exec, time, functions_of_time),
        meshes.device_tables().offsets);
  }
  // The damping functions at the time of the observation
  std::array<ConstraintDamping::GaussianSum<3>, 3> gaussian_sums{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(gaussian_sums, i) = gsl::at(damping_functions_, i)
                                    ->as_gaussian_sum(time, functions_of_time);
  }
  observation_gaussian_sums_.set(exec, gaussian_sums);

  // The batches of all grid points and their segments for each mesh, which
  // are kept until the next observation since the sources refer to them
  const EvolvedVariables& evolved =
      dense_output ? dense_evolved_variables_ : evolved_variables;
  const PrimitiveVariables& prims =
      dense_output ? dense_primitives_ : primitives;
  const PatchVariables<subcell::fixing_metric_tags>& fixing_metric =
      dense_output ? dense_fixing_metric_ : fixing_metric_;
  const auto& logical_to_grid = patch_elements_.logical_to_grid_of_all();
  observed_evolved_variables_.clear();
  observed_primitives_.clear();
  observed_fixing_metrics_.clear();
  observed_geometries_.clear();
  observed_moving_geometries_.clear();
  for (size_t m = 0; m < number_of_meshes; ++m) {
    observed_evolved_variables_.push_back(meshes.segment(evolved, m));
    observed_primitives_.push_back(meshes.segment(prims, m));
    observed_fixing_metrics_.push_back(meshes.segment(fixing_metric, m));
    if (moving) {
      observed_moving_geometries_.push_back(
          meshes.segment(observation_geometry_, m));
    } else {
      observed_geometries_.push_back(
          meshes.segment(patch_elements_.inertial_of_all(), m));
    }
  }
  const auto grid_coordinates_of = [](const auto& batch) {
    return patches::ObservablesKokkos_detail::components<
        ::domain::Tags::Coordinates<3, Frame::Grid>>(
        batch, {0, batch.number_of_elements()});
  };
  std::vector<device_observable_sources> segments{};
  std::vector<size_t> first_slots{};
  segments.reserve(number_of_meshes);
  for (size_t m = 0; m < number_of_meshes; ++m) {
    typename device_observable_sources::Geometry geometry{};
    if (moving) {
      geometry = &observed_moving_geometries_[m];
    } else {
      geometry = &observed_geometries_[m];
    }
    segments.push_back(device_observable_sources{
        .evolved_variables = &observed_evolved_variables_[m],
        .primitives = &observed_primitives_[m],
        .fixing_metric = &observed_fixing_metrics_[m],
        .geometry = geometry,
        .grid_coordinates =
            grid_coordinates_of(meshes.segment(logical_to_grid, m)),
        .damping_functions = observation_gaussian_sums_.device_array(),
        .gauge = gauge_,
        .mesh = meshes.mesh(m),
        .weights = observation_weights_of_meshes_[m],
        .buffers = &observation_scratches_[m]});
    first_slots.push_back(meshes.first_slot(m));
  }
  std::vector<size_t> points_of_slots(meshes.number_of_elements());
  for (size_t slot = 0; slot < points_of_slots.size(); ++slot) {
    points_of_slots[slot] = meshes.slot_mesh(slot).number_of_grid_points();
  }
  typename device_observable_sources::Geometry geometry{
      &patch_elements_.inertial_of_all()};
  if (moving) {
    geometry = &observation_geometry_;
  }
  return device_observable_sources{
      .evolved_variables = &evolved,
      .primitives = &prims,
      .fixing_metric = &fixing_metric,
      .geometry = geometry,
      .grid_coordinates = grid_coordinates_of(logical_to_grid),
      .damping_functions = observation_gaussian_sums_.device_array(),
      .gauge = gauge_,
      .mesh = meshes.mesh(0),
      .weights = observation_weights_of_meshes_.front(),
      .buffers = &device_observables_scratch_,
      .segments = std::move(segments),
      .segment_first_slots = std::move(first_slots),
      .points_of_slots = std::move(points_of_slots)};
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
  patch_elements_.update_geometry(exec, time, functions_of_time);
  std::array<ConstraintDamping::GaussianSum<3>, 3> gaussian_sums{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(gaussian_sums, i) = gsl::at(damping_functions_, i)
                                    ->as_gaussian_sum(time, functions_of_time);
  }
  gaussian_sums_.set(exec, gaussian_sums);

  // The volume terms
  stage.emplace("GhValenciaDivClean::dg_patch::volume_terms");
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
  std::optional<
      VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::DivMeshVelocity>>
      div_mesh_velocity{};
  if (patch_elements_.mesh_is_moving()) {
    // With several meshes as one grid point per element, as the steps at each
    // grid point and the packaging read them
    mesh_velocity =
        get<::Tags::PatchView<::domain::Tags::MeshVelocityTensor<3>>>(
            meshes.points_as_elements(inertial));
    div_mesh_velocity =
        get<::Tags::PatchView<evolution::dg::dg_patch::Tags::DivMeshVelocity>>(
            meshes.points_as_elements(
                several_meshes
                    ? patch_elements_.div_mesh_velocity_of_all()
                    : patch_elements_.geometry().div_mesh_velocity()));
  }
  // The coordinates as the steps at each grid point read them (with several
  // meshes as one grid point per element)
  volume_terms_.apply(
      exec, make_not_null(&volume_dt_), evolved_variables, primitives,
      inverse_jacobian,
      get<::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Grid>>>(
          meshes.points_as_elements(logical_to_grid)),
      get<::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Inertial>>>(
          meshes.points_as_elements(inertial)),
      mesh_velocity, div_mesh_velocity, gaussian_sums_.device_array(),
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
        volume_terms_, inverse_jacobian, mesh_velocity,
        boundary_correction_->valencia_correction(),
        fixing_.equation_of_state());
  }
  // The data of the faces on external boundaries for their boundary
  // conditions, which the host applies after the wait below
  if (not boundary_faces_.empty()) {
    boundary_faces_.gather(exec, evolved_variables, primitives, volume_terms_,
                           volume_dt_,
                           patch_elements_.has_several_meshes()
                               ? patch_elements_.inertial_of_all()
                               : patch_elements_.geometry().inertial());
  }
  // The faces that other patches read in device memory (complete after the
  // wait below, before the notices are sent)
  const size_t device_data_buffer =
      faces_.write(exec, patch_elements_, next_time_step_id.substep() == 0);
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
  faces_.device_waited();
  if (not boundary_faces_.empty()) {
    // The host reads the data of the faces on external boundaries
    exec.fence("GhValenciaDivClean::dg_patch::host_read_faces");
  }
  if (not faces_.device_neighbor_patches().empty()) {
    // The neighbors read the outbox once notified, and they notify this patch
    // of the next substep only after their reads of the last outbox completed
    // (`DeviceFaceExchange`). `check_last_step()` already waited, so this
    // costs nothing, but the exchange doesn't depend on how it waits.
    exec.fence("GhValenciaDivClean::dg_patch::face_exchange");
  }
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
bool Patch<OrderedListOfPrimitiveRecoverySchemes>::received_all(
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages) const {
  return faces_.received_all(device_messages);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::receive(
    const Kokkos::DefaultExecutionSpace& /*exec*/,
    evolution::patches::Tags::DeviceDataInbox::messages_type device_messages) {
  faces_.receive(std::move(device_messages));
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
  const auto record = history->insert(exec, time_step_id, true);
  dt_variables_ = TimeSteppers::derivative_batch<subcell::dt_tags_on_device>(
      record, *evolved_variables);
  auto& dt_variables = dt_variables_;
  deep_copy(exec, make_not_null(&dt_variables), volume_dt_);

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

  // The boundary corrections of the faces with neighbors, filtered, and then
  // (below) those of the faces on external boundaries and the lifting of all
  // corrections. The host applies the boundary conditions while the device
  // computes the former.
  stage.emplace("GhValenciaDivClean::dg_patch::boundary_terms");
  typename Faces::Hooks hooks{};
  if (not fd_neighbor_faces_.empty()) {
    hooks.fd_exterior = [this, &exec](const size_t face,
                                      const typename Faces::View& exterior) {
      for (const auto& part : fd_neighbor_faces_) {
        part.scatter_exterior(exec, face, exterior);
      }
    };
  }
  if (not boundary_faces_.empty()) {
    hooks.zero_external_corrections =
        [this, &exec](const size_t face,
                      const typename Faces::View& corrections) {
          boundary_faces_.zero_corrections(exec, corrections, face);
        };
  }
  faces_.compute_corrections(exec, patch_elements_, hooks);
  // The boundary conditions on external boundaries, from the data of the last
  // `prepare_send()`, into pinned memory that the device reads below. The
  // device's reads of the last substep are done, since `prepare_send()`
  // waited for the device, and the work enqueued above doesn't touch that
  // memory.
  if (not boundary_faces_.empty()) {
    stage.emplace("GhValenciaDivClean::dg_patch::boundary_conditions");
    boundary_faces_.apply(*boundary_correction_, fixing_.equation_of_state(),
                          patch_elements_.mesh_is_moving());
  }
  stage.emplace("GhValenciaDivClean::dg_patch::boundary_terms_and_lift");
  const auto& meshes = patch_elements_.meshes();
  const auto& face_directions = patch_elements_.face_directions();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    // The faces on external boundaries, whose corrections aren't filtered, as
    // on the host
    if (const auto& boundary_in_direction =
            patch_elements_.boundary_faces_in_direction(face);
        not boundary_in_direction.faces.empty()) {
      evolution::dg::dg_patch::scatter_elements(
          exec, faces_.exterior_data()[face].view(),
          boundary_faces_.exterior(face).view(), boundary_in_direction.slots);
      boundary_terms_on_device(
          exec, make_not_null(&faces_.corrections()[face]),
          faces_.packaged_data()[face], faces_.exterior_data()[face],
          boundary_faces_.mask(face),
          meshes.has_several_meshes()
              ? Kokkos::View<
                    const size_t*>{meshes.device_tables().face_points
                                       [face_directions[face].dimension()]}
              : Kokkos::View<const size_t*>{});
    }
    faces_.lift(exec, patch_elements_, face, dt_variables.view());
  }
  // The corrections of the boundary conditions at the points of the faces on
  // external boundaries
  if (not boundary_faces_.empty()) {
    boundary_faces_.add_dt_corrections(exec, dt_variables.view());
  }
  TimeSteppers::record_value_on_device(exec, record, *evolved_variables);
  // The data of the faces with neighbors of other equal-rate regions, as an
  // element records its mortar data with `LtsMode::Conservative`
  faces_.record_lts(exec, time_step_id, history->integration_order());
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
const LtsTimeStepper&
Patch<OrderedListOfPrimitiveRecoverySchemes>::lts_time_stepper(
    const TimeStepper& time_stepper) {
  const auto* const lts_time_stepper =
      dynamic_cast<const LtsTimeStepper*>(&time_stepper);
  if (lts_time_stepper == nullptr) {
    ERROR("Local time stepping needs an LtsTimeStepper.");
  }
  return *lts_time_stepper;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
bool Patch<OrderedListOfPrimitiveRecoverySchemes>::receive_lts(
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
      "GhValenciaDivClean::dg_patch::Patch::receive_lts"};
  return faces_.receive_lts(exec, inbox, remote_inbox,
                            lts_time_stepper(time_stepper), time_step_id,
                            next_time_step_id);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::update_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<EvolvedVariables*> evolved_variables,
    const gsl::not_null<PrimitiveVariables*> primitives,
    const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
    const TimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id, const TimeDelta& time_step) {
  std::optional<Kokkos::Profiling::ScopedRegion> region{};
  region.emplace("GhValenciaDivClean::dg_patch::Patch::update_u");
  TimeSteppers::update_u_on_device(
      exec, evolved_variables, make_not_null(&stepper_errors_), history,
      time_stepper, time_step_id, next_time_step_id, time_step,
      stepper_tolerances_.estimates != StepperErrorTolerances::Estimates::None,
      stepper_tolerances_);
  if (faces_.has_lts_faces()) {
    // As `evolution::dg::Actions::ApplyLtsBoundaryCorrections` after the
    // update (not on steps that the self start discards), and
    // `CleanMortarHistory`
    region.emplace("GhValenciaDivClean::dg_patch::Patch::lts_corrections");
    faces_.add_lts_corrections(exec, patch_elements_, evolved_variables->view(),
                               lts_time_stepper(time_stepper), time_step_id,
                               next_time_step_id, time_step);
  }
  // As `dg::Actions::SpectralFilter` after the update
  region.emplace("GhValenciaDivClean::dg_patch::filter");
  faces_.filter_volume(exec, patch_elements_, evolved_variables->view(),
                       next_time_step_id.substep() == 0);
  region.emplace("GhValenciaDivClean::dg_patch::fix_and_recover");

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
TimeSteppers::DeviceHistory<>
Patch<OrderedListOfPrimitiveRecoverySchemes>::initial_history(
    const TimeStepper& time_stepper) const {
  return patch_elements_.initial_history(
      time_stepper, TimeSteppers::history_values_of_batches<
                        typename EvolvedVariables::tags_list>(
                        number_of_grid_points(), number_of_batch_elements()));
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

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::pup(PUP::er& p) {
  p | faces_;
  p | stepper_errors_;
}

template class Patch<
    tmpl::list<ValenciaDivClean::PrimitiveRecoverySchemes::KastaunEtAl,
               ValenciaDivClean::PrimitiveRecoverySchemes::NewmanHamlin,
               ValenciaDivClean::PrimitiveRecoverySchemes::PalenzuelaEtAl>>;
}  // namespace grmhd::GhValenciaDivClean::dg_patch

template class evolution::dg::dg_patch::DgPatchFaces<
    grmhd::GhValenciaDivClean::packaged_data_tags,
    grmhd::GhValenciaDivClean::subcell::evolved_tags_on_device>;
#endif  // SPECTRE_KOKKOS
