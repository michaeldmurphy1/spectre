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
namespace {
// The products of `apply_matrix_products` that project the packaged data of
// faces (one product per face, in the `slots` of the padded `faces`) onto
// their mortars (padded `mortars`), with column-major matrices at the
// `offsets`
struct ProjectOntoMortars {
  Kokkos::View<const size_t*> slots;
  Kokkos::View<const size_t*> face_points;
  Kokkos::View<const size_t*> mortar_points;
  Kokkos::View<const size_t*> offsets;
  Kokkos::View<const double*> matrices;
  Kokkos::View<const double***, Kokkos::LayoutStride> faces;
  Kokkos::View<double***, Kokkos::LayoutStride> mortars;

  KOKKOS_FUNCTION size_t rows(const size_t p) const { return mortar_points(p); }
  KOKKOS_FUNCTION size_t columns(const size_t p) const {
    return face_points(p);
  }
  KOKKOS_FUNCTION double matrix(const size_t p, const size_t i,
                                const size_t k) const {
    return matrices(offsets(p) + k * mortar_points(p) + i);
  }
  KOKKOS_FUNCTION double x(const size_t p, const size_t k,
                           const size_t c) const {
    return faces(k, c, slots(p));
  }
  KOKKOS_FUNCTION void store(const size_t p, const size_t i, const size_t c,
                             const double value) const {
    mortars(i, c, p) = value;
  }
};

// The products that project corrections on the mortars back onto the faces
struct ProjectFromMortars {
  Kokkos::View<const size_t*> slots;
  Kokkos::View<const size_t*> face_points;
  Kokkos::View<const size_t*> mortar_points;
  Kokkos::View<const size_t*> offsets;
  Kokkos::View<const double*> matrices;
  Kokkos::View<const double***, Kokkos::LayoutStride> mortars;
  Kokkos::View<double***, Kokkos::LayoutStride> faces;

  KOKKOS_FUNCTION size_t rows(const size_t p) const { return face_points(p); }
  KOKKOS_FUNCTION size_t columns(const size_t p) const {
    return mortar_points(p);
  }
  KOKKOS_FUNCTION double matrix(const size_t p, const size_t i,
                                const size_t k) const {
    return matrices(offsets(p) + k * face_points(p) + i);
  }
  KOKKOS_FUNCTION double x(const size_t p, const size_t k,
                           const size_t c) const {
    return mortars(k, c, p);
  }
  KOKKOS_FUNCTION void store(const size_t p, const size_t i, const size_t c,
                             const double value) const {
    faces(i, c, slots(p)) = value;
  }
};
}  // namespace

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

  // The elements with each filter, in the order the filters first appear,
  // without the filters that never act
  using FilterTags = typename System::variables_tag::tags_list;
  if (filters.size() != number_of_elements) {
    ERROR("Got the filters of " << filters.size() << " elements instead of "
                                << number_of_elements);
  }
  std::vector<
      std::pair<std::pair<const Filters::Filter<3, FilterTags>*, size_t>,
                std::vector<size_t>>>
      filter_groups{};
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    const auto& filter = *filters[slot];
    if (dynamic_cast<const Filters::None<3, FilterTags>*>(&filter) != nullptr or
        not(filter.apply_volume_filter_on_substep() or
            filter.apply_volume_filter_on_this_step(0) or
            filter.apply_boundary_filter_on_substep() or
            filter.apply_boundary_filter_on_this_step(0))) {
      continue;
    }
    // Groups of the same filter and mesh, with the slots of the elements
    // in that mesh's segment of the data
    const size_t mesh_index = meshes.mesh_of_slot(slot);
    const size_t local_slot = slot - meshes.first_slot(mesh_index);
    const auto group =
        std::find_if(filter_groups.begin(), filter_groups.end(),
                     [&filter, mesh_index](const auto& filter_and_slots) {
                       return filter_and_slots.first.first->is_equal(filter) and
                              filter_and_slots.first.second == mesh_index;
                     });
    if (group == filter_groups.end()) {
      filter_groups.emplace_back(std::pair{&filter, mesh_index},
                                 std::vector<size_t>{local_slot});
    } else {
      group->second.push_back(local_slot);
    }
  }
  // The filter of each of the `filters_`
  std::vector<const Filters::Filter<3, FilterTags>*> filter_of_device_filters{};
  for (auto& [filter_and_mesh, slots] : filter_groups) {
    const auto& [filter, mesh_index] = filter_and_mesh;
    if (const auto* const shell =
            dynamic_cast<const Filters::SphericalShell<FilterTags>*>(filter);
        shell != nullptr) {
      shell_filters_.push_back(make_device_shell_filter(
          exec, *shell, meshes.mesh(mesh_index),
          patch_elements_.face_directions(), std::move(slots),
          meshes.number_of_slots(mesh_index)));
      shell_filter_meshes_.push_back(mesh_index);
    } else {
      filters_.push_back(evolution::dg::dg_patch::make_device_filter(
          *filter, meshes.mesh(mesh_index), patch_elements_.face_directions(),
          std::move(slots), meshes.number_of_slots(mesh_index)));
      filter_meshes_.push_back(mesh_index);
      filter_of_device_filters.push_back(filter);
    }
  }
  // With several meshes, the filters of the same filter on all meshes
  if (patch_elements_.has_several_meshes()) {
    std::vector<bool> done(filters_.size(), false);
    for (size_t k = 0; k < filters_.size(); ++k) {
      if (done[k]) {
        continue;
      }
      std::vector<const evolution::dg::dg_patch::DeviceFilter*> same_filter{};
      std::vector<size_t> mesh_indices{};
      for (size_t j = k; j < filters_.size(); ++j) {
        if (not done[j] and filter_of_device_filters[j]->is_equal(
                                *filter_of_device_filters[k])) {
          same_filter.push_back(&filters_[j]);
          mesh_indices.push_back(filter_meshes_[j]);
          done[j] = true;
        }
      }
      several_meshes_filters_.emplace_back(exec, meshes,
                                           patch_elements_.face_directions(),
                                           same_filter, mesh_indices);
    }
  }

  // The faces
  std::vector<std::pair<size_t, Direction<3>>> nonconforming_and_fd_faces{};
  for (const auto& [slot, face] :
       patch_elements_.nonconforming_and_fd_faces()) {
    nonconforming_and_fd_faces.emplace_back(
        slot, patch_elements_.face_directions()[face]);
  }
  // The faces with FD and non-conforming neighbors, which exchange their data
  // with them in device memory and reconstruct or interpolate it there
  std::vector<Mesh<3>> slot_meshes(number_of_elements);
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    slot_meshes[slot] = meshes.slot_mesh(slot);
  }
  nonconforming_and_fd_faces_ =
      evolution::dg::dg_patch::NonconformingAndFdFaces{
          domain,
          patch_table,
          patch_elements_.elements(),
          slot_meshes,
          nonconforming_and_fd_faces,
          initial_refinement_levels,
          initial_extents,
          quadrature};
  // The faces with FD neighbors, of the elements of each mesh
  {
    std::vector<std::vector<FdNeighborFaces::Face>> fd_neighbor_faces(
        meshes.number_of_meshes());
    for (size_t f = 0; f < nonconforming_and_fd_faces_.size(); ++f) {
      if (nonconforming_and_fd_faces_.neighbor_is_fd(f)) {
        const auto [slot, face] =
            patch_elements_.nonconforming_and_fd_faces()[f];
        const Element<3>& element = patch_elements_.elements()[slot];
        const Direction<3>& direction = patch_elements_.face_directions()[face];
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
              std::next(patch_elements_.elements().begin(),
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
  }
  {
    std::vector<evolution::dg::dg_patch::DeviceInterpolatedFaces::Face>
        interpolated{};
    for (size_t f = 0; f < nonconforming_and_fd_faces_.size(); ++f) {
      if (nonconforming_and_fd_faces_.interpolates_neighbor(f)) {
        interpolating_faces_.push_back(f);
        interpolated.push_back(
            {.direction =
                 patch_elements_.nonconforming_and_fd_faces()[f].second,
             .slot = patch_elements_.nonconforming_and_fd_faces()[f].first,
             .matrix = nonconforming_and_fd_faces_.interpolation_matrix(f)});
      }
    }
    if (not interpolated.empty()) {
      interpolated_faces_ = evolution::dg::dg_patch::DeviceInterpolatedFaces{
          exec, interpolated, patch_elements_.face_directions().size(),
          Variables<packaged_data_tags>::number_of_independent_components};
    }
  }
  // The faces of non-conforming interfaces exchanged in device memory
  {
    using NonconformingFaces =
        evolution::dg::dg_patch::DeviceNonconformingFaces;
    std::vector<NonconformingFaces::InterpolatingFace> interpolating{};
    std::vector<NonconformingFaces::AveragingFace> averaging{};
    for (size_t f = 0; f < nonconforming_and_fd_faces_.size(); ++f) {
      if (nonconforming_and_fd_faces_.neighbor_is_fd(f)) {
        continue;
      }
      const auto [slot, face] = patch_elements_.nonconforming_and_fd_faces()[f];
      const Element<3>& element = patch_elements_.elements()[slot];
      const Direction<3>& direction = patch_elements_.face_directions()[face];
      const auto& neighbors = element.neighbors().at(direction);
      // The points of the face, at the first of its (padded) points
      const size_t points = meshes.slot_mesh(slot)
                                .slice_away(direction.dimension())
                                .number_of_grid_points();
      // The neighbor's face, by its direction and element
      const auto neighbor_face = [&](const ElementId<3>& neighbor) {
        return std::pair{patch_table.location(neighbor).patch,
                         DirectionalId<3>{neighbors.orientation(neighbor)(
                                              direction.opposite()),
                                          neighbor}};
      };
      if (nonconforming_and_fd_faces_.averages_neighbors(f)) {
        auto& averaging_face =
            averaging.emplace_back(NonconformingFaces::AveragingFace{
                .face = face,
                .slot = slot,
                .id = DirectionalId<3>{direction, element.id()},
                .neighbors = {},
                .points = points});
        for (const auto& neighbor : neighbors) {
          averaging_face.neighbors.push_back(neighbor_face(neighbor));
        }
      } else {
        const auto [neighbor_patch, neighbor_id] =
            neighbor_face(*neighbors.begin());
        interpolating.push_back(NonconformingFaces::InterpolatingFace{
            .face = face,
            .slot = slot,
            .id = DirectionalId<3>{direction, element.id()},
            .neighbor_patch = neighbor_patch,
            .neighbor = neighbor_id,
            .interpolated = static_cast<size_t>(
                std::distance(interpolating_faces_.begin(),
                              std::ranges::find(interpolating_faces_, f))),
            .to_neighbor = nonconforming_and_fd_faces_.matrix_to_neighbor(f),
            .neighbor_points = nonconforming_and_fd_faces_.neighbor_points(f),
            .neighbor_interpolates =
                nonconforming_and_fd_faces_.neighbor_interpolates(f),
            .points = points});
      }
    }
    // The points of the (padded) faces in each direction
    std::vector<size_t> face_points{};
    for (const auto& direction : patch_elements_.face_directions()) {
      face_points.push_back(number_of_elements == 0
                                ? 0
                                : meshes.face_points(direction.dimension()));
    }
    nonconforming_faces_ = NonconformingFaces{
        exec,
        patch,
        face_points,
        Variables<packaged_data_tags>::number_of_independent_components,
        std::move(interpolating),
        std::move(averaging),
        interpolated_faces_};
  }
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
  const auto& face_directions = patch_elements_.face_directions();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    // Padded to the largest face in the dimension (see
    // `evolution::dg::dg_patch::PatchMeshes`)
    const size_t number_of_face_points =
        number_of_elements == 0
            ? 0
            : meshes.face_points(face_directions[face].dimension());
    packaged_data_.emplace_back(exec, number_of_face_points,
                                number_of_elements);
    normals_.emplace_back(exec, number_of_face_points, number_of_elements);
    exterior_data_.emplace_back(exec, number_of_face_points,
                                number_of_elements);
    corrections_.emplace_back(exec, number_of_face_points, number_of_elements);
    use_hydro_speeds_.emplace_back();
    if (patch_elements_.has_several_meshes()) {
      auto& factors = lift_factors_.emplace_back(
          Kokkos::view_alloc(exec, "DG patch lift factors"),
          number_of_elements);
      const auto host_factors = Kokkos::create_mirror_view(factors);
      for (size_t slot = 0; slot < number_of_elements; ++slot) {
        host_factors(slot) = ::dg::lift_flux_factor(meshes.slot_mesh(slot),
                                                    face_directions[face]);
      }
      Kokkos::deep_copy(exec, factors, host_factors);
      exec.fence("DG patch lift factors");
    }
    const auto& in_direction =
        patch_elements_.nonconforming_and_fd_faces_in_direction(face);
    // The faces whose boundary terms are computed at the points of the faces
    auto& at_face_points = boundary_terms_at_face_points_.emplace_back(
        Kokkos::view_alloc(exec, "DG patch boundary terms at face points"),
        number_of_elements);
    {
      // A copy, as a mirror view would alias the faces' view on host backends
      const auto host_at_face_points = Kokkos::create_mirror(
          Kokkos::HostSpace{},
          patch_elements_.gathered_faces(face).is_gathered);
      Kokkos::deep_copy(exec, host_at_face_points,
                        patch_elements_.gathered_faces(face).is_gathered);
      exec.fence("DG patch boundary terms at face points");
      // The neighbors' data of the faces with FD and non-conforming
      // neighbors is at the points of the faces
      for (const size_t f : in_direction.faces) {
        host_at_face_points(
            patch_elements_.nonconforming_and_fd_faces()[f].first) = true;
      }
      for (const auto& exchanged : patch_elements_.exchanged_faces()) {
        if (exchanged.face == face and not exchanged.projected) {
          host_at_face_points(exchanged.slot) = true;
        }
      }
      Kokkos::deep_copy(exec, at_face_points, host_at_face_points);
      exec.fence("DG patch boundary terms at face points");
    }
  }

  // With local time stepping, the faces with neighbors of other equal-rate
  // regions, which are exchanged separately, whose corrections aren't part of
  // the time derivative, and which project their data onto their mortars
  // themselves
  {
    std::vector<size_t> face_points{};
    std::vector<Kokkos::View<const size_t*>> points_of_faces{};
    for (size_t face = 0; face < face_directions.size(); ++face) {
      face_points.push_back(packaged_data_[face].number_of_grid_points());
      points_of_faces.emplace_back(
          meshes.has_several_meshes()
              ? Kokkos::View<
                    const size_t*>{meshes.device_tables().face_points
                                       [face_directions[face].dimension()]}
              : Kokkos::View<const size_t*>{});
    }
    lts_faces_ =
        LtsFaces{exec,
                 patch,
                 patch_table,
                 patch_elements_,
                 face_points,
                 std::move(points_of_faces),
                 LtsFaces::number_of_buffers(patch_table),
                 [](const Kokkos::DefaultExecutionSpace& local_exec,
                    const gsl::not_null<LtsFaces::Corrections*> corrections,
                    const LtsFaces::PackagedData& interior,
                    const LtsFaces::PackagedData& exterior,
                    const Kokkos::View<const size_t*>& points) {
                   boundary_terms_on_device(local_exec, corrections, interior,
                                            exterior, {}, points);
                 }};
  }
  // The other exchanged faces whose data is projected onto their mortars,
  // whose corrections the device computes on the mortars, grouped by
  // direction and mortar
  const auto add_mortar_face =
      [this](const size_t index, const size_t face, const size_t slot,
             const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
             const MortarSize& mortar_size) {
        auto group =
            std::ranges::find_if(mortar_faces_, [&](const MortarFaces& faces) {
              return faces.face == face and faces.face_mesh == face_mesh and
                     faces.mortar_mesh == mortar_mesh and
                     faces.mortar_size == mortar_size;
            });
        if (group == mortar_faces_.end()) {
          // A mortar covering part of the face (h refinement) is one of
          // several, whose corrections add up
          group = mortar_faces_.insert(
              mortar_faces_.end(),
              MortarFaces{.face = face,
                          .face_mesh = face_mesh,
                          .mortar_mesh = mortar_mesh,
                          .mortar_size = mortar_size,
                          .adds_corrections =
                              alg::any_of(mortar_size, [](const auto segment) {
                                return segment != Spectral::SegmentSize::Full;
                              })});
        }
        group->faces.push_back(index);
        group->host_slots.push_back(slot);
      };
  const auto& exchanged_faces = patch_elements_.exchanged_faces();
  // The slots of the faces with several mortars in each direction, whose
  // corrections are the sum of those of their mortars
  std::vector<std::vector<size_t>> multi_mortar_slots(face_directions.size());
  // With several meshes, the projected faces of each direction, grouped by
  // the index of their mortar among the mortars of their face (h refinement),
  // so that each face appears once in a group, whose projections back onto
  // the faces run in parallel
  std::vector<std::vector<std::vector<size_t>>> projected_faces(
      face_directions.size());
  // The projected mortars of each face so far, by (slot, face)
  std::map<std::pair<size_t, size_t>, size_t> mortars_of_face{};
  for (size_t k = 0; k < exchanged_faces.size(); ++k) {
    const auto& exchanged = exchanged_faces[k];
    if (lts_faces_.exchanged()[k]) {
      // (Its face's other mortars may be exchanged here)
    } else if (exchanged.projected and patch_elements_.has_several_meshes()) {
      const size_t index =
          mortars_of_face[std::pair{exchanged.slot, exchanged.face}]++;
      auto& groups = projected_faces[exchanged.face];
      if (groups.size() <= index) {
        groups.resize(index + 1);
      }
      groups[index].push_back(k);
    } else if (exchanged.projected) {
      add_mortar_face(
          k, exchanged.face, exchanged.slot,
          patch_elements_.slot_meshes()[exchanged.slot].on_interface(
              face_directions[exchanged.face].dimension()),
          exchanged.mortar_mesh, exchanged.mortar_size);
    }
    if (exchanged.number_of_mortars > 1 and
        not alg::found(multi_mortar_slots[exchanged.face], exchanged.slot)) {
      multi_mortar_slots[exchanged.face].push_back(exchanged.slot);
    }
  }
  for (const auto& slots : multi_mortar_slots) {
    auto& device_slots = multi_mortar_slots_.emplace_back(
        Kokkos::view_alloc(exec, "DG patch faces with several mortars"),
        slots.size());
    const auto host_slots = Kokkos::create_mirror_view(device_slots);
    for (size_t k = 0; k < slots.size(); ++k) {
      host_slots(k) = slots[k];
    }
    Kokkos::deep_copy(exec, device_slots, host_slots);
    exec.fence("DG patch faces with several mortars");
  }
  // The sources and destinations of the exchanged faces' data: the batches of
  // the faces, followed by those of the mortars
  std::vector<std::pair<size_t, size_t>> exchange_batches(
      exchanged_faces.size());
  for (size_t k = 0; k < exchanged_faces.size(); ++k) {
    exchange_batches[k] = {exchanged_faces[k].face, exchanged_faces[k].slot};
  }
  for (size_t g = 0; g < mortar_faces_.size(); ++g) {
    MortarFaces& faces = mortar_faces_[g];
    const size_t number_of_faces = faces.faces.size();
    const size_t face_points = faces.face_mesh.number_of_grid_points();
    const size_t mortar_points = faces.mortar_mesh.number_of_grid_points();
    std::tie(faces.to_mortar, faces.from_mortar) =
        evolution::dg::dg_patch::device_mortar_projections(
            faces.face_mesh, faces.mortar_mesh, faces.mortar_size);
    faces.slots = Kokkos::View<size_t*>{
        Kokkos::view_alloc(exec, "DG patch mortar faces"), number_of_faces};
    const auto host_slots = Kokkos::create_mirror_view(faces.slots);
    for (size_t k = 0; k < number_of_faces; ++k) {
      host_slots(k) = faces.host_slots[k];
    }
    Kokkos::deep_copy(exec, faces.slots, host_slots);
    exec.fence("DG patch mortar faces");
    faces.exterior = PatchVariables<packaged_data_tags>{exec, mortar_points,
                                                        number_of_faces};
    faces.packaged_on_face =
        PatchVariables<packaged_data_tags>{exec, face_points, number_of_faces};
    faces.packaged_on_mortar = PatchVariables<packaged_data_tags>{
        exec, mortar_points, number_of_faces};
    faces.corrections = PatchVariables<subcell::evolved_tags_on_device>{
        exec, mortar_points, number_of_faces};
    faces.corrections_on_face = PatchVariables<subcell::evolved_tags_on_device>{
        exec, face_points, number_of_faces};
    for (size_t j = 0; j < number_of_faces; ++j) {
      exchange_batches[faces.faces[j]] = {face_directions.size() + g, j};
    }
  }
  // With several meshes, one batch of the projected faces of each direction
  {
    // The projections of each (face mesh, mortar mesh), computed once
    std::vector<std::tuple<Mesh<2>, Mesh<2>, Matrix, Matrix>> projections{};
    const auto projections_of = [&projections](const Mesh<2>& face_mesh,
                                               const Mesh<2>& mortar_mesh)
        -> const std::tuple<Mesh<2>, Mesh<2>, Matrix, Matrix>& {
      const auto found =
          std::ranges::find_if(projections, [&](const auto& entry) {
            return std::get<0>(entry) == face_mesh and
                   std::get<1>(entry) == mortar_mesh;
          });
      if (found != projections.end()) {
        return *found;
      }
      auto [to_mortar, from_mortar] =
          evolution::dg::dg_patch::mortar_projection_matrices(
              face_mesh, mortar_mesh,
              make_array<2>(Spectral::SegmentSize::Full));
      return projections.emplace_back(
          face_mesh, mortar_mesh, std::move(to_mortar), std::move(from_mortar));
    };
    const auto to_device = [&exec]<typename T>(const std::vector<T>& values,
                                               const std::string& label) {
      Kokkos::View<T*> result{Kokkos::view_alloc(exec, label),
                              values.size()};
      const auto host = Kokkos::create_mirror_view(result);
      for (size_t i = 0; i < values.size(); ++i) {
        host(i) = values[i];
      }
      Kokkos::deep_copy(exec, result, host);
      exec.fence("DG patch mortar batch");
      return result;
    };
    for (size_t face = 0; face < face_directions.size(); ++face) {
      for (const auto& group : projected_faces[face]) {
        MortarBatch batch{.face = face, .faces = group};
        // The meshes of the faces and their mortars, the mortar sizes, whether
        // the corrections of the faces are those of several mortars, and
        // whether their projections are tensor products
        std::vector<Mesh<2>> face_meshes{};
        std::vector<Mesh<2>> mortar_meshes{};
        std::vector<MortarSize> mortar_sizes{};
        std::vector<bool> adds_corrections{};
        bool tensor_product = true;
        bool full_mortars = true;
        for (const size_t k : batch.faces) {
          const auto& exchanged = exchanged_faces[k];
          face_meshes.push_back(
              patch_elements_.slot_meshes()[exchanged.slot].on_interface(
                  face_directions[face].dimension()));
          mortar_meshes.push_back(exchanged.mortar_mesh);
          mortar_sizes.push_back(exchanged.mortar_size);
          adds_corrections.push_back(exchanged.number_of_mortars > 1);
          tensor_product =
              tensor_product and
              evolution::dg::dg_patch::DeviceFaceProjections::supports(
                  face_meshes.back(), mortar_meshes.back());
          full_mortars =
              full_mortars and exchanged.number_of_mortars == 1 and
              alg::all_of(exchanged.mortar_size, [](const auto size) {
                return size == Spectral::SegmentSize::Full;
              });
        }
        if (not(tensor_product or full_mortars)) {
          ERROR(
              "Patches with several meshes support h refinement only for "
              "faces whose projections are tensor products.");
        }
        std::vector<size_t> slots{};
        std::vector<size_t> face_points{};
        std::vector<size_t> mortar_points{};
        std::vector<size_t> to_offsets{};
        std::vector<size_t> from_offsets{};
        std::vector<double> to_mortar{};
        std::vector<double> from_mortar{};
        for (const size_t k : batch.faces) {
          const auto& exchanged = exchanged_faces[k];
          const Mesh<2> face_mesh =
              patch_elements_.slot_meshes()[exchanged.slot].on_interface(
                  face_directions[face].dimension());
          slots.push_back(exchanged.slot);
          face_points.push_back(face_mesh.number_of_grid_points());
          mortar_points.push_back(
              exchanged.mortar_mesh.number_of_grid_points());
          batch.max_face_points =
              std::max(batch.max_face_points, face_points.back());
          batch.max_mortar_points =
              std::max(batch.max_mortar_points, mortar_points.back());
          if (tensor_product) {
            continue;
          }
          const auto& projection =
              projections_of(face_mesh, exchanged.mortar_mesh);
          const Matrix& to = std::get<2>(projection);
          const Matrix& from = std::get<3>(projection);
          // Column-major
          to_offsets.push_back(to_mortar.size());
          for (size_t column = 0; column < to.columns(); ++column) {
            for (size_t row = 0; row < to.rows(); ++row) {
              to_mortar.push_back(to(row, column));
            }
          }
          from_offsets.push_back(from_mortar.size());
          for (size_t column = 0; column < from.columns(); ++column) {
            for (size_t row = 0; row < from.rows(); ++row) {
              from_mortar.push_back(from(row, column));
            }
          }
        }
        batch.slots = to_device(slots, "DG patch mortar batch slots");
        if (tensor_product) {
          batch.projections.emplace(exec, face_meshes, mortar_meshes,
                                    mortar_sizes, adds_corrections);
        }
        batch.face_points = to_device(face_points, "DG patch mortar batch");
        batch.mortar_points = to_device(mortar_points, "DG patch mortar batch");
        batch.to_mortar_offsets =
            to_device(to_offsets, "DG patch mortar batch");
        batch.from_mortar_offsets =
            to_device(from_offsets, "DG patch mortar batch");
        batch.to_mortar = to_device(to_mortar, "DG patch mortar batch");
        batch.from_mortar = to_device(from_mortar, "DG patch mortar batch");
        const size_t number_of_faces = batch.faces.size();
        batch.packaged_on_mortar = PatchVariables<packaged_data_tags>{
            exec, batch.max_mortar_points, number_of_faces};
        batch.exterior = PatchVariables<packaged_data_tags>{
            exec, batch.max_mortar_points, number_of_faces};
        batch.corrections = PatchVariables<subcell::evolved_tags_on_device>{
            exec, batch.max_mortar_points, number_of_faces};
        for (size_t j = 0; j < number_of_faces; ++j) {
          exchange_batches[batch.faces[j]] = {face_directions.size() +
                                                  mortar_faces_.size() +
                                                  mortar_batches_.size(),
                                              j};
        }
        mortar_batches_.push_back(std::move(batch));
      }
    }
  }
  // With local time stepping, the faces with neighbors of other equal-rate
  // regions, which are exchanged separately and whose corrections aren't part
  // of the time derivative
  {
    // The elements of each group among those of each shell filter, which
    // filter only those
    for (const auto& [face, group_slots] : lts_faces_.groups()) {
      auto& filter_slots = lts_shell_filter_slots_.emplace_back();
      for (size_t k = 0; k < shell_filters_.size(); ++k) {
        const size_t mesh_index = shell_filter_meshes_[k];
        std::vector<size_t> local_slots{};
        for (const size_t slot : group_slots) {
          if (meshes.mesh_of_slot(slot) == mesh_index) {
            const size_t local_slot = slot - meshes.first_slot(mesh_index);
            if (alg::found(shell_filters_[k].slots(), local_slot)) {
              local_slots.push_back(local_slot);
            }
          }
        }
        auto& device_slots = filter_slots.emplace_back(
            Kokkos::view_alloc(exec, "DG patch LTS filter slots"),
            local_slots.size());
        const auto host_slots = Kokkos::create_mirror_view(device_slots);
        for (size_t i = 0; i < local_slots.size(); ++i) {
          host_slots(i) = local_slots[i];
        }
        Kokkos::deep_copy(exec, device_slots, host_slots);
      }
    }
    for (size_t face = 0; face < face_directions.size(); ++face) {
      const auto& slots =
          lts_faces_.empty() ? std::vector<size_t>{} : lts_faces_.slots()[face];
      auto& device_slots = lts_slots_.emplace_back(
          Kokkos::view_alloc(exec, "DG patch LTS faces"), slots.size());
      const auto host_slots = Kokkos::create_mirror_view(device_slots);
      for (size_t k = 0; k < slots.size(); ++k) {
        host_slots(k) = slots[k];
      }
      Kokkos::deep_copy(exec, device_slots, host_slots);
      if (const auto& unprojected_slots =
              lts_faces_.empty() ? std::vector<size_t>{}
                                 : lts_faces_.unprojected_slots()[face];
          not unprojected_slots.empty()) {
        // Their exterior data isn't gathered
        const auto host_at_face_points = Kokkos::create_mirror(
            Kokkos::HostSpace{}, boundary_terms_at_face_points_[face]);
        Kokkos::deep_copy(exec, host_at_face_points,
                          boundary_terms_at_face_points_[face]);
        exec.fence("DG patch LTS faces");
        for (const size_t slot : unprojected_slots) {
          host_at_face_points(slot) = false;
        }
        Kokkos::deep_copy(exec, boundary_terms_at_face_points_[face],
                          host_at_face_points);
      }
      exec.fence("DG patch LTS faces");
    }
  }
  // Each side sends its data on the mortar and receives the neighbor's there,
  // so the sources are the destinations
  std::vector<bool> exchanged_with_same_ratio(
      patch_elements_.exchanged_faces().size(), true);
  if (not lts_faces_.empty()) {
    for (size_t k = 0; k < exchanged_with_same_ratio.size(); ++k) {
      exchanged_with_same_ratio[k] = not lts_faces_.exchanged()[k];
    }
  }
  face_exchange_ = evolution::dg::dg_patch::DeviceFaceExchange{
      exec,
      patch,
      patch_elements_,
      Variables<packaged_data_tags>::number_of_independent_components,
      exchange_batches,
      exchange_batches,
      exchanged_with_same_ratio};
  // The patches that exchange data with this one in device memory: DG patches
  // (`face_exchange_` and `nonconforming_faces_`) and FD patches
  // (`fd_neighbor_faces_`)
  std::vector<size_t> dg_neighbor_patches{};
  std::ranges::set_union(face_exchange_.neighbor_patches(),
                         nonconforming_faces_.neighbor_patches(),
                         std::back_inserter(dg_neighbor_patches));
  std::vector<size_t> fd_neighbor_patches{};
  for (const auto& part : fd_neighbor_faces_) {
    std::vector<size_t> union_of_patches{};
    std::ranges::set_union(fd_neighbor_patches, part.device_neighbor_patches(),
                           std::back_inserter(union_of_patches));
    fd_neighbor_patches = std::move(union_of_patches);
  }
  std::ranges::set_union(dg_neighbor_patches, fd_neighbor_patches,
                         std::back_inserter(device_neighbor_patches_));
  // The remote patches among them get the data of the outboxes in messages
  // (The faces with neighbors of other equal-rate regions have their own, see
  // `LtsFaces`)
  remote_outboxes_ = evolution::patches::RemoteOutboxes{
      exec, patch, patch_elements_.elements(), patch_table,
      [](const std::string& name) { return not name.starts_with("dg_lts_"); }};
  remote_outboxes_.check_readers(device_neighbor_patches_);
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
  if (not lts_faces_.empty()) {
    // As `evolution::dg::ApplyLtsDenseBoundaryCorrections`
    const auto variables = dense_evolved_variables_.view();
    lts_faces_.add_dense_output(
        exec, lts_time_stepper(time_stepper), time,
        [this, &exec, &variables](
            const size_t face,
            const Kokkos::View<const double***, Kokkos::LayoutStride>&
                corrections,
            const Kokkos::View<const double**, Kokkos::LayoutStride>&
                magnitude_of_normal) {
          lift_corrections(exec, face, variables, corrections,
                           magnitude_of_normal);
        });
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
  step_complete_ = next_time_step_id.substep() == 0;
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
  for (size_t face = 0; face < face_directions.size(); ++face) {
    package_data_on_faces_on_device(
        exec, make_not_null(&packaged_data_[face]),
        make_not_null(&normals_[face]), make_not_null(&use_hydro_speeds_[face]),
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
  // The packaged data on the mortars onto which it's projected, which the
  // neighbors of exchanged faces read too
  for (MortarFaces& faces : mortar_faces_) {
    evolution::dg::dg_patch::gather_device_elements(
        exec, faces.packaged_on_face.view(), packaged_data_[faces.face].view(),
        faces.slots);
    faces.to_mortar.apply(exec, faces.packaged_on_mortar.view(),
                          faces.packaged_on_face.view());
  }
  for (const MortarBatch& batch : mortar_batches_) {
    if (batch.projections.has_value()) {
      batch.projections->to_mortars(exec, batch.packaged_on_mortar.view(),
                                    packaged_data_[batch.face].view(),
                                    batch.slots);
      continue;
    }
    evolution::dg::dg_patch::apply_matrix_products(
        exec, "GhValenciaDivClean::dg_patch::project_onto_mortars",
        batch.faces.size(), batch.max_mortar_points,
        batch.packaged_on_mortar.view().extent(1),
        ProjectOntoMortars{.slots = batch.slots,
                           .face_points = batch.face_points,
                           .mortar_points = batch.mortar_points,
                           .offsets = batch.to_mortar_offsets,
                           .matrices = batch.to_mortar,
                           .faces = packaged_data_[batch.face].view(),
                           .mortars = batch.packaged_on_mortar.view()});
  }
  // The faces that other patches read in device memory, complete after the
  // wait below, before the notices are sent
  device_data_buffer_ = face_exchange_.write(exec, exchange_batches());
  // The faces with neighbors of other equal-rate regions, in their own outboxes
  lts_faces_.write(exec, exchange_batches());
  // The faces of non-conforming interfaces exchanged in device memory, in the
  // same buffer
  nonconforming_faces_.write(exec, exchange_batches(), device_data_buffer_);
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
        patch_elements_.mesh_is_moving(), normals_, packaged_data_,
        device_data_buffer_);
  }
  // The data of the outboxes for remote patches, sent after the wait below
  remote_outboxes_.enqueue(exec, device_data_buffer_);
  // The only wait for the device in a substep: the failures of the last
  // substep are reported before its state is sent
  stage.emplace("GhValenciaDivClean::dg_patch::wait_for_device");
  check_last_step(exec);
  lts_faces_.device_waited();
  if (not boundary_faces_.empty()) {
    // The host reads the data of the faces on external boundaries
    exec.fence("GhValenciaDivClean::dg_patch::host_read_faces");
  }
  if (not device_neighbor_patches_.empty()) {
    // The neighbors read the outbox once notified, and they notify this patch
    // of the next substep only after their reads of the last outbox completed
    // (`DeviceFaceExchange`). `check_last_step()` already waited, so this
    // costs nothing, but the exchange doesn't depend on how it waits.
    exec.fence("GhValenciaDivClean::dg_patch::face_exchange");
  }
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>>
Patch<OrderedListOfPrimitiveRecoverySchemes>::exchange_batches() const {
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>> result{};
  result.reserve(packaged_data_.size() + mortar_faces_.size() +
                 mortar_batches_.size());
  for (const auto& face_data : packaged_data_) {
    result.emplace_back(face_data.view());
  }
  for (const MortarFaces& faces : mortar_faces_) {
    result.emplace_back(faces.packaged_on_mortar.view());
  }
  for (const MortarBatch& batch : mortar_batches_) {
    result.emplace_back(batch.packaged_on_mortar.view());
  }
  return result;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
bool Patch<OrderedListOfPrimitiveRecoverySchemes>::received_all(
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages) const {
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::Patch::received_all"};
  return device_messages.size() >= device_neighbor_patches_.size();
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::receive(
    const Kokkos::DefaultExecutionSpace& /*exec*/,
    evolution::patches::Tags::DeviceDataInbox::messages_type device_messages) {
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::Patch::receive"};
  // One notice from each neighbor patch, read in `compute_time_derivative()`
  std::ranges::sort(device_messages);
  std::vector<size_t> senders{};
  for (const auto& [sender, buffer] : device_messages) {
    senders.push_back(sender);
  }
  if (senders != device_neighbor_patches_) {
    ERROR("Got notices of data in device memory from "
          << senders << " instead of the patches " << device_neighbor_patches_);
  }
  device_notices_ = std::move(device_messages);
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
  if (nonconforming_and_fd_faces_.size() > 0) {
    stage.emplace("GhValenciaDivClean::dg_patch::nonconforming_and_fd_faces");
    // The neighbors' data of faces with FD neighbors, reconstructed from their
    // ghost cells
    for (auto& part : fd_neighbor_faces_) {
      part.reconstruct(exec, device_notices_,
                       boundary_correction_->valencia_correction(),
                       fixing_.equation_of_state());
    }
    // The neighbors' data of faces with non-conforming neighbors, which is
    // interpolated or averaged below
    nonconforming_faces_.read(exec, device_notices_);
  }

  // The boundary corrections of the faces with neighbors, filtered, and then
  // (below) those of the faces on external boundaries and the lifting of all
  // corrections. The host applies the boundary conditions while the device
  // computes the former.
  stage.emplace("GhValenciaDivClean::dg_patch::boundary_terms");
  const auto& meshes = patch_elements_.meshes();
  const auto& face_directions = patch_elements_.face_directions();
  // The data that the exchanged faces whose neighbors are in the patch read
  const auto exchanged = exchange_batches();
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>> packaged{};
  packaged.reserve(packaged_data_.size());
  for (const auto& face_data : packaged_data_) {
    packaged.emplace_back(face_data.view());
  }
  for (size_t face = 0; face < face_directions.size(); ++face) {
    patch_elements_.gather_exterior(exec, exterior_data_[face].view(), packaged,
                                    face);
    // The neighbors' data of the faces with FD and non-conforming neighbors
    const auto& in_direction =
        patch_elements_.nonconforming_and_fd_faces_in_direction(face);
    if (not in_direction.faces.empty()) {
      // Those whose neighbor's data is interpolated
      interpolated_faces_.apply(exec, face, exterior_data_[face].view());
      // Those whose FD neighbor's data is reconstructed
      for (const auto& part : fd_neighbor_faces_) {
        part.scatter_exterior(exec, face, exterior_data_[face].view());
      }
      // Those whose non-conforming neighbors' data is averaged
      nonconforming_faces_.apply(exec, face, exterior_data_[face].view());
    }
    // The neighbors' data of the faces exchanged in device memory
    face_exchange_.gather(exec, exterior_data_[face].view(), face, exchanged,
                          device_notices_);
    // On the points of each element's face (the faces of patches with
    // several meshes are padded, see `evolution::dg::dg_patch::PatchMeshes`)
    const size_t dimension = face_directions[face].dimension();
    boundary_terms_on_device(
        exec, make_not_null(&corrections_[face]), packaged_data_[face],
        exterior_data_[face], boundary_terms_at_face_points_[face],
        meshes.has_several_meshes()
            ? Kokkos::View<const size_t*>{meshes.device_tables()
                                              .face_points[dimension]}
            : Kokkos::View<const size_t*>{});
    // The faces with several mortars sum the corrections of their mortars
    if (multi_mortar_slots_[face].extent(0) > 0) {
      evolution::dg::dg_patch::zero_device_elements(
          exec, corrections_[face].view(), multi_mortar_slots_[face]);
    }
    // The faces whose corrections are computed on their mortars, as
    // `ApplyBoundaryCorrections` does before lifting
    for (size_t g = 0; g < mortar_faces_.size(); ++g) {
      MortarFaces& faces = mortar_faces_[g];
      if (faces.face != face) {
        continue;
      }
      // The data on the mortars is that of the last `prepare_send()`
      face_exchange_.gather(exec, faces.exterior.view(),
                            face_directions.size() + g, exchanged,
                            device_notices_);
      boundary_terms_on_device(exec, make_not_null(&faces.corrections),
                               faces.packaged_on_mortar, faces.exterior);
      faces.from_mortar.apply(exec, faces.corrections_on_face.view(),
                              faces.corrections.view());
      evolution::dg::dg_patch::scatter_device_elements(
          exec, corrections_[face].view(), faces.corrections_on_face.view(),
          faces.slots, faces.adds_corrections);
    }
    // With several meshes, the projected faces of the direction at once
    for (size_t b = 0; b < mortar_batches_.size(); ++b) {
      MortarBatch& batch = mortar_batches_[b];
      if (batch.face != face) {
        continue;
      }
      face_exchange_.gather(exec, batch.exterior.view(),
                            face_directions.size() + mortar_faces_.size() + b,
                            exchanged, device_notices_);
      boundary_terms_on_device(exec, make_not_null(&batch.corrections),
                               batch.packaged_on_mortar, batch.exterior, {},
                               batch.mortar_points);
      if (batch.projections.has_value()) {
        batch.projections->from_mortars(exec, corrections_[face].view(),
                                        batch.slots, batch.corrections.view());
        continue;
      }
      evolution::dg::dg_patch::apply_matrix_products(
          exec, "GhValenciaDivClean::dg_patch::project_from_mortars",
          batch.faces.size(), batch.max_face_points,
          batch.corrections.view().extent(1),
          ProjectFromMortars{.slots = batch.slots,
                             .face_points = batch.face_points,
                             .mortar_points = batch.mortar_points,
                             .offsets = batch.from_mortar_offsets,
                             .matrices = batch.from_mortar,
                             .mortars = batch.corrections.view(),
                             .faces = corrections_[face].view()});
    }
    // The faces on external boundaries get their corrections after the
    // filters (below), which act on all faces of their elements
    if (not boundary_faces_.empty()) {
      boundary_faces_.zero_corrections(exec, corrections_[face].view(), face);
    }
    // The faces with neighbors of other equal-rate regions get their
    // corrections after the update (local time stepping)
    if (lts_slots_[face].extent(0) > 0) {
      evolution::dg::dg_patch::zero_device_elements(
          exec, corrections_[face].view(), lts_slots_[face]);
    }
    filter_corrections(exec, face, corrections_[face].view());
  }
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
  for (size_t face = 0; face < face_directions.size(); ++face) {
    // The faces on external boundaries, whose corrections aren't filtered, as
    // on the host
    if (const auto& boundary_in_direction =
            patch_elements_.boundary_faces_in_direction(face);
        not boundary_in_direction.faces.empty()) {
      evolution::dg::dg_patch::scatter_elements(
          exec, exterior_data_[face].view(),
          boundary_faces_.exterior(face).view(), boundary_in_direction.slots);
      boundary_terms_on_device(
          exec, make_not_null(&corrections_[face]), packaged_data_[face],
          exterior_data_[face], boundary_faces_.mask(face),
          meshes.has_several_meshes()
              ? Kokkos::View<
                    const size_t*>{meshes.device_tables().face_points
                                       [face_directions[face].dimension()]}
              : Kokkos::View<const size_t*>{});
    }
    lift_corrections(
        exec, face, dt_variables.view(), corrections_[face].view(),
        get(get<::Tags::PatchView<evolution::dg::Tags::MagnitudeOfNormal>>(
            normals_[face])));
  }
  // The corrections of the boundary conditions at the points of the faces on
  // external boundaries
  if (not boundary_faces_.empty()) {
    boundary_faces_.add_dt_corrections(exec, dt_variables.view());
  }
  TimeSteppers::record_value_on_device(exec, record, *evolved_variables);
  if (not lts_faces_.empty()) {
    // The data of the faces with neighbors of other equal-rate regions, as an
    // element records its mortar data with `LtsMode::Conservative`
    std::vector<Kokkos::View<const double**, Kokkos::LayoutStride>>
        magnitudes{};
    magnitudes.reserve(normals_.size());
    for (const auto& normals : normals_) {
      magnitudes.emplace_back(
          get(get<::Tags::PatchView<evolution::dg::Tags::MagnitudeOfNormal>>(
              normals)));
    }
    lts_faces_.record(exec, time_step_id, history->integration_order(),
                      packaged_data_, magnitudes);
  }
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::filter_corrections(
    const Kokkos::DefaultExecutionSpace& exec, const size_t face,
    const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
    const std::optional<size_t> lts_group) {
  const auto& meshes = patch_elements_.meshes();
  if (meshes.has_several_meshes()) {
    for (const auto& filter : several_meshes_filters_) {
      if (filter.filters_faces(step_complete_)) {
        filter.apply_on_face(exec, face, corrections);
      }
    }
  } else {
    for (auto& filter : filters_) {
      if (filter.filters_faces(step_complete_)) {
        filter.apply_on_face(exec, face, corrections);
      }
    }
  }
  for (size_t k = 0; k < shell_filters_.size(); ++k) {
    if (not shell_filters_[k].filters_faces(step_complete_)) {
      continue;
    }
    // Only the faces of the group
    Kokkos::View<const size_t*> slots{};
    if (lts_group.has_value()) {
      slots = lts_shell_filter_slots_[*lts_group][k];
      if (slots.extent(0) == 0) {
        continue;
      }
    }
    shell_filters_[k].apply_on_face(
        exec, face,
        meshes.face_segment(corrections,
                            patch_elements_.face_directions()[face].dimension(),
                            shell_filter_meshes_[k]),
        shell_filter_geometry(shell_filter_meshes_[k]), slots);
  }
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::lift_corrections(
    const Kokkos::DefaultExecutionSpace& exec, const size_t face,
    const Kokkos::View<double***, Kokkos::LayoutStride>& variables,
    const Kokkos::View<const double***, Kokkos::LayoutStride>& corrections,
    const Kokkos::View<const double**, Kokkos::LayoutStride>&
        magnitude_of_normal) const {
  const auto& meshes = patch_elements_.meshes();
  const auto& direction = patch_elements_.face_directions()[face];
  if (meshes.has_several_meshes()) {
    ::dg::lift_flux_on_device(
        exec, variables, 0, meshes.device_tables().extents,
        meshes.device_tables().offsets, lift_factors_[face], direction,
        corrections, magnitude_of_normal);
  } else {
    ::dg::lift_flux_on_device(exec, variables, 0, meshes.mesh(0), direction,
                              corrections, magnitude_of_normal);
  }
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
  if (lts_faces_.empty()) {
    return true;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::Patch::receive_lts"};
  return lts_faces_.receive(exec, inbox, remote_inbox,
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
  if (not lts_faces_.empty()) {
    // As `evolution::dg::Actions::ApplyLtsBoundaryCorrections` after the
    // update (not on steps that the self start discards), and
    // `CleanMortarHistory`
    region.emplace("GhValenciaDivClean::dg_patch::Patch::lts_corrections");
    const LtsTimeStepper& lts_stepper = lts_time_stepper(time_stepper);
    const auto variables = evolved_variables->view();
    if (not ::SelfStart::step_unused(time_step_id, next_time_step_id)) {
      lts_faces_.add_boundary_delta(
          exec, lts_stepper, time_step,
          [this, &exec](
              const size_t face,
              const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
              const size_t group) {
            filter_corrections(exec, face, corrections, group);
          },
          [this, &exec, &variables](
              const size_t face,
              const Kokkos::View<const double***, Kokkos::LayoutStride>&
                  corrections,
              const Kokkos::View<const double**, Kokkos::LayoutStride>&
                  magnitude_of_normal) {
            lift_corrections(exec, face, variables, corrections,
                             magnitude_of_normal);
          });
    }
    lts_faces_.clean(lts_stepper);
  }
  // As `dg::Actions::SpectralFilter` after the update
  const bool step_complete = next_time_step_id.substep() == 0;
  if (patch_elements_.has_several_meshes()) {
    for (const auto& filter : several_meshes_filters_) {
      if (filter.filters_volume(step_complete)) {
        region.emplace("GhValenciaDivClean::dg_patch::filter");
        filter.apply_in_volume(exec, evolved_variables->view());
      }
    }
  } else {
    for (auto& filter : filters_) {
      if (filter.filters_volume(step_complete)) {
        region.emplace("GhValenciaDivClean::dg_patch::filter");
        filter.apply_in_volume(exec, evolved_variables->view());
      }
    }
  }
  for (size_t k = 0; k < shell_filters_.size(); ++k) {
    if (shell_filters_[k].filters_volume(step_complete)) {
      region.emplace("GhValenciaDivClean::dg_patch::filter");
      shell_filters_[k].apply_in_volume(
          exec,
          patch_elements_.meshes().segment(evolved_variables->view(),
                                           shell_filter_meshes_[k]),
          shell_filter_geometry(shell_filter_meshes_[k]));
    }
  }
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
std::optional<evolution::dg::dg_patch::DeviceShellFilter::Geometry>
Patch<OrderedListOfPrimitiveRecoverySchemes>::shell_filter_geometry(
    const size_t mesh_index) const {
  if (not patch_elements_.mesh_is_moving()) {
    return std::nullopt;
  }
  // The inverse Jacobians follow the coordinates in the geometry's batches
  evolution::dg::dg_patch::DeviceShellFilter::Geometry result{};
  if (patch_elements_.has_several_meshes()) {
    const auto& meshes = patch_elements_.meshes();
    result.logical_to_grid = meshes.segment(
        patch_elements_.logical_to_grid_of_all().view(), mesh_index);
    result.logical_to_inertial =
        meshes.segment(patch_elements_.inertial_of_all().view(), mesh_index);
  } else {
    const auto& geometry = patch_elements_.geometry();
    result.logical_to_grid = geometry.logical_to_grid().view();
    result.logical_to_inertial = geometry.inertial().view();
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result.logical_to_grid_components[i * 3 + j] = static_cast<uint32_t>(
          3 + InverseJacobian<DataVector, 3, Frame::ElementLogical,
                              Frame::Grid>::get_storage_index(i, j));
      result.logical_to_inertial_components[i * 3 + j] = static_cast<uint32_t>(
          3 + InverseJacobian<DataVector, 3, Frame::ElementLogical,
                              Frame::Inertial>::get_storage_index(i, j));
    }
  }
  return result;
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
  p | lts_faces_;
  p | stepper_errors_;
}

template class Patch<
    tmpl::list<ValenciaDivClean::PrimitiveRecoverySchemes::KastaunEtAl,
               ValenciaDivClean::PrimitiveRecoverySchemes::NewmanHamlin,
               ValenciaDivClean::PrimitiveRecoverySchemes::PalenzuelaEtAl>>;
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
