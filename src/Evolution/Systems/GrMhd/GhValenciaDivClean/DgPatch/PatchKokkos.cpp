// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/PatchKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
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
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/RdmpTciData.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/HostFaces.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryCorrections/Factory.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/CouplingKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FdPatch/FixingAndRecoveryKokkos.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/KastaunEtAl.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/NewmanHamlin.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PalenzuelaEtAl.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Subcell/SetInitialRdmpData.hpp"
#include "Evolution/VariableFixing/LimitLorentzFactorOnDeviceKokkos.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/DefiniteIntegral.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/None.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeStepperOnDeviceKokkos.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeString.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
// Copies the variables `Tags` of the batch `source` into `destination`, which
// may hold other variables
template <typename Tags, typename DestinationTags, typename SourceTags>
void copy_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<DestinationTags>*> destination,
    const PatchVariables<SourceTags>& source) {
  tmpl::for_each<Tags>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    const auto& from = get<::Tags::PatchView<Tag>>(source);
    const auto& to = get<::Tags::PatchView<Tag>>(*destination);
    for (size_t component = 0; component < from.size(); ++component) {
      Kokkos::deep_copy(exec, to[component], from[component]);
    }
  });
}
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
    const std::vector<bool>& local_patches,
    const std::vector<DirectionMap<
        3, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>&
        external_boundary_conditions)
    : patch_elements_(exec, domain, patch_table, patch,
                      initial_refinement_levels, time, functions_of_time,
                      local_patches),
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

  const Mesh<3>& mesh = patch_elements_.dg_mesh();
  const size_t number_of_elements = patch_elements_.number_of_elements();
  const size_t number_of_points = mesh.number_of_grid_points();
  volume_terms_ = VolumeTermsOnDevice{exec, number_of_elements, mesh, gauge_};
  volume_dt_ = PatchVariables<subcell::dt_tags_on_device>{
      exec, number_of_points, number_of_elements};
  fixing_metric_ = PatchVariables<subcell::fixing_metric_tags>{
      exec, number_of_points, number_of_elements};
  stepper_errors_.resize(number_of_elements);

  // The elements with each filter, in the order the filters first appear,
  // without the filters that never act
  using FilterTags = typename System::variables_tag::tags_list;
  if (filters.size() != number_of_elements) {
    ERROR("Got the filters of " << filters.size() << " elements instead of "
                                << number_of_elements);
  }
  std::vector<
      std::pair<const Filters::Filter<3, FilterTags>*, std::vector<size_t>>>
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
    const auto group =
        std::find_if(filter_groups.begin(), filter_groups.end(),
                     [&filter](const auto& filter_and_slots) {
                       return filter_and_slots.first->is_equal(filter);
                     });
    if (group == filter_groups.end()) {
      filter_groups.emplace_back(&filter, std::vector<size_t>{slot});
    } else {
      group->second.push_back(slot);
    }
  }
  for (auto& [filter, slots] : filter_groups) {
    if (const auto* const shell =
            dynamic_cast<const Filters::SphericalShell<FilterTags>*>(filter);
        shell != nullptr) {
      shell_filters_.push_back(make_device_shell_filter(
          exec, *shell, mesh, patch_elements_.face_directions(),
          std::move(slots), number_of_elements));
    } else {
      filters_.push_back(evolution::dg::dg_patch::make_device_filter(
          *filter, mesh, patch_elements_.face_directions(), std::move(slots),
          number_of_elements));
    }
  }

  // The neighbors outside patches for the initial TCI, as
  // `SetAndCommunicateInitialRdmpData` sends to them
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    const Element<3>& element = patch_elements_.elements()[slot];
    for (const auto& [direction, neighbors] : element.neighbors()) {
      for (const auto& neighbor : neighbors) {
        if (not patch_table.location(neighbor).has_value()) {
          initial_tci_neighbors_.emplace_back(
              slot, neighbor,
              DirectionalId<3>{
                  neighbors.orientation(neighbor)(direction.opposite()),
                  element.id()});
        }
      }
    }
  }

  // The faces
  std::vector<std::pair<size_t, Direction<3>>> host_faces{};
  for (const auto& [slot, face] : patch_elements_.host_faces()) {
    host_faces.emplace_back(slot, patch_elements_.face_directions()[face]);
  }
  // The neighbors' data of the faces with non-conforming neighbors that the
  // faces interpolate to their points is interpolated on the device
  // The faces with FD neighbors, or of non-conforming interfaces, in patches of
  // this process exchange their data with them in device memory
  host_faces_ = HostFaces{domain,
                          patch_table,
                          patch_elements_.elements(),
                          mesh,
                          host_faces,
                          initial_refinement_levels,
                          initial_extents,
                          quadrature,
                          true,
                          local_patches};
  // The faces with FD neighbors
  {
    std::vector<FdNeighborFaces::Face> fd_neighbor_faces{};
    for (size_t f = 0; f < host_faces_.size(); ++f) {
      if (host_faces_.neighbor_is_fd(f)) {
        const auto [slot, face] = patch_elements_.host_faces()[f];
        const Element<3>& element = patch_elements_.elements()[slot];
        const Direction<3>& direction = patch_elements_.face_directions()[face];
        const auto& neighbors = element.neighbors().at(direction);
        const ElementId<3>& neighbor = *neighbors.begin();
        fd_neighbor_faces.push_back(
            {.host_face = f,
             .slot = slot,
             .face = face,
             .on_device = host_faces_.exchanged_on_device(f),
             .neighbor_patch = patch_table.location(neighbor)->patch,
             .neighbor_face = DirectionalId<3>{
                 neighbors.orientation(neighbor)(direction.opposite()),
                 neighbor}});
      }
    }
    fd_neighbor_faces_ = FdNeighborFaces{
        exec,
        patch,
        patch_elements_.dg_mesh(),
        patch_elements_.elements(),
        patch_elements_.face_directions(),
        fd_neighbor_faces,
        fd_patch::Patch<
            OrderedListOfPrimitiveRecoverySchemes>::number_of_rdmp_values,
        reconstructor,
        reconstruction_method,
        fix_to_atmosphere};
  }
  {
    std::vector<evolution::dg::dg_patch::DeviceInterpolatedFaces::Face>
        interpolated{};
    for (size_t f = 0; f < host_faces_.size(); ++f) {
      if (host_faces_.interpolated_on_device(f)) {
        interpolated_host_faces_.push_back(f);
        interpolated.push_back(
            {.direction = patch_elements_.host_faces()[f].second,
             .slot = patch_elements_.host_faces()[f].first,
             .matrix = host_faces_.interpolation_matrix(f)});
      }
    }
    if (not interpolated.empty()) {
      interpolated_faces_ = evolution::dg::dg_patch::DeviceInterpolatedFaces{
          exec, interpolated, patch_elements_.face_directions().size(),
          HostFaces::PackagedData::number_of_independent_components};
    }
  }
  // The faces of non-conforming interfaces exchanged in device memory
  {
    using NonconformingFaces =
        evolution::dg::dg_patch::DeviceNonconformingFaces;
    std::vector<NonconformingFaces::InterpolatingFace> interpolating{};
    std::vector<NonconformingFaces::AveragingFace> averaging{};
    for (size_t f = 0; f < host_faces_.size(); ++f) {
      if (not host_faces_.exchanged_on_device(f) or
          host_faces_.neighbor_is_fd(f)) {
        continue;
      }
      const auto [slot, face] = patch_elements_.host_faces()[f];
      const Element<3>& element = patch_elements_.elements()[slot];
      const Direction<3>& direction = patch_elements_.face_directions()[face];
      const auto& neighbors = element.neighbors().at(direction);
      // The neighbor's face, by its direction and element
      const auto neighbor_face = [&](const ElementId<3>& neighbor) {
        return std::pair{patch_table.location(neighbor)->patch,
                         DirectionalId<3>{neighbors.orientation(neighbor)(
                                              direction.opposite()),
                                          neighbor}};
      };
      if (host_faces_.averages_neighbors(f)) {
        auto& averaging_face =
            averaging.emplace_back(NonconformingFaces::AveragingFace{
                .face = face,
                .slot = slot,
                .id = DirectionalId<3>{direction, element.id()},
                .neighbors = {}});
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
                std::distance(interpolated_host_faces_.begin(),
                              std::ranges::find(interpolated_host_faces_, f))),
            .to_neighbor = host_faces_.matrix_to_neighbor(f),
            .neighbor_points = host_faces_.neighbor_points(f)});
      }
    }
    std::vector<size_t> face_points{};
    for (const auto& direction : patch_elements_.face_directions()) {
      face_points.push_back(
          mesh.slice_away(direction.dimension()).number_of_grid_points());
    }
    nonconforming_faces_ = NonconformingFaces{
        exec,
        patch,
        face_points,
        HostFaces::PackagedData::number_of_independent_components,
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
  host_face_packaged_data_.resize(host_faces.size());
  host_face_corrections_.resize(host_faces.size());
  host_face_exterior_.resize(host_faces.size());
  const auto& face_directions = patch_elements_.face_directions();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    const size_t number_of_face_points =
        mesh.slice_away(face_directions[face].dimension())
            .number_of_grid_points();
    packaged_data_.emplace_back(exec, number_of_face_points,
                                number_of_elements);
    normals_.emplace_back(exec, number_of_face_points, number_of_elements);
    exterior_data_.emplace_back(exec, number_of_face_points,
                                number_of_elements);
    corrections_.emplace_back(exec, number_of_face_points, number_of_elements);
    use_hydro_speeds_.emplace_back();
    const auto& in_direction = patch_elements_.host_faces_in_direction(face);
    // The faces whose boundary terms the device computes
    auto& on_device = boundary_terms_on_device_.emplace_back(
        Kokkos::view_alloc(exec, "DG patch boundary terms on device"),
        number_of_elements);
    {
      // A copy, as a mirror view would alias the faces' view on host backends
      const auto host_on_device = Kokkos::create_mirror(
          Kokkos::HostSpace{}, patch_elements_.device_faces(face).on_device);
      Kokkos::deep_copy(exec, host_on_device,
                        patch_elements_.device_faces(face).on_device);
      exec.fence("DG patch boundary terms on device");
      for (const size_t f : in_direction.host_faces) {
        if (host_faces_.corrections_from_exterior(f)) {
          host_on_device(patch_elements_.host_faces()[f].first) = true;
        }
      }
      for (const auto& exchanged : patch_elements_.exchanged_faces()) {
        if (exchanged.face == face and not exchanged.projected) {
          host_on_device(exchanged.slot) = true;
        }
      }
      Kokkos::deep_copy(exec, on_device, host_on_device);
      exec.fence("DG patch boundary terms on device");
    }
    if (in_direction.host_faces.empty()) {
      host_packaged_data_.emplace_back();
      host_corrections_.emplace_back();
      host_exterior_.emplace_back();
      continue;
    }
    auto& packaged = host_packaged_data_.emplace_back(
        exec, number_of_face_points, in_direction.host_faces.size());
    auto& corrections = host_corrections_.emplace_back(
        exec, number_of_face_points, in_direction.host_faces.size());
    auto& exterior = host_exterior_.emplace_back(
        exec, number_of_face_points, in_direction.host_faces.size());
    for (size_t k = 0; k < in_direction.host_faces.size(); ++k) {
      const size_t f = in_direction.host_faces[k];
      set_data_ref_to_element(make_not_null(&host_face_packaged_data_[f]),
                              packaged, k);
      set_data_ref_to_element(make_not_null(&host_face_corrections_[f]),
                              corrections, k);
      set_data_ref_to_element(make_not_null(&host_face_exterior_[f]), exterior,
                              k);
    }
  }

  // The faces whose corrections the device computes on their mortars,
  // grouped by direction and mortar: those processed on the host and the
  // exchanged faces whose data is projected
  const auto add_mortar_face =
      [this](const bool exchanged, const size_t index, const size_t face,
             const size_t slot, const Mesh<2>& face_mesh,
             const Mesh<2>& mortar_mesh, const MortarSize& mortar_size) {
        auto group =
            std::ranges::find_if(mortar_faces_, [&](const MortarFaces& faces) {
              return faces.exchanged == exchanged and faces.face == face and
                     faces.mortar_mesh == mortar_mesh and
                     faces.mortar_size == mortar_size;
            });
        if (group == mortar_faces_.end()) {
          group = mortar_faces_.insert(mortar_faces_.end(),
                                       MortarFaces{.face = face,
                                                   .exchanged = exchanged,
                                                   .face_mesh = face_mesh,
                                                   .mortar_mesh = mortar_mesh,
                                                   .mortar_size = mortar_size});
        }
        group->faces.push_back(index);
        group->host_slots.push_back(slot);
      };
  for (size_t f = 0; f < host_faces.size(); ++f) {
    if (host_faces_.corrections_on_mortar(f)) {
      add_mortar_face(false, f, patch_elements_.host_faces()[f].second,
                      patch_elements_.host_faces()[f].first,
                      host_faces_.face_mesh(f), host_faces_.mortar_mesh(f),
                      host_faces_.mortar_size(f));
    }
  }
  const auto& exchanged_faces = patch_elements_.exchanged_faces();
  for (size_t k = 0; k < exchanged_faces.size(); ++k) {
    const auto& exchanged = exchanged_faces[k];
    if (exchanged.projected) {
      add_mortar_face(
          true, k, exchanged.face, exchanged.slot,
          mesh.on_interface(face_directions[exchanged.face].dimension()),
          exchanged.mortar_mesh, exchanged.mortar_size);
    }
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
    if (faces.exchanged) {
      for (size_t j = 0; j < number_of_faces; ++j) {
        exchange_batches[faces.faces[j]] = {face_directions.size() + g, j};
      }
    } else {
      faces.host_exterior = PatchVariables<packaged_data_tags, PinnedSpace>{
          exec, mortar_points, number_of_faces};
      for (size_t j = 0; j < number_of_faces; ++j) {
        set_data_ref_to_element(
            make_not_null(&host_face_exterior_[faces.faces[j]]),
            faces.host_exterior, j);
      }
    }
  }
  // Each side sends its data on the mortar and receives the neighbor's there,
  // so the sources are the destinations
  face_exchange_ = evolution::dg::dg_patch::DeviceFaceExchange{
      exec,
      patch,
      patch_elements_,
      Variables<packaged_data_tags>::number_of_independent_components,
      exchange_batches,
      exchange_batches};
  // The patches that exchange data with this one in device memory: DG patches
  // (`face_exchange_` and `nonconforming_faces_`) and FD patches
  // (`fd_neighbor_faces_`)
  std::vector<size_t> dg_neighbor_patches{};
  std::ranges::set_union(face_exchange_.neighbor_patches(),
                         nonconforming_faces_.neighbor_patches(),
                         std::back_inserter(dg_neighbor_patches));
  std::ranges::set_union(dg_neighbor_patches,
                         fd_neighbor_faces_.device_neighbor_patches(),
                         std::back_inserter(device_neighbor_patches_));
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
auto Patch<OrderedListOfPrimitiveRecoverySchemes>::initial_state(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Variables<fd_patch::initial_data_tags>>& initial_data)
    -> tuples::tagged_tuple_from_typelist<state_tags> {
  const size_t number_of_elements = patch_elements_.number_of_elements();
  const size_t number_of_points = number_of_grid_points();
  if (initial_data.size() != number_of_elements) {
    ERROR("Got the initial data of " << initial_data.size()
                                     << " elements, but the patch has "
                                     << number_of_elements);
  }
  PatchVariables<fd_patch::initial_data_tags, Kokkos::HostSpace> host_batch{
      Kokkos::DefaultHostExecutionSpace{}, number_of_points,
      number_of_elements};
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    Variables<fd_patch::initial_data_tags> element{};
    set_data_ref_to_element(make_not_null(&element), host_batch, slot);
    element.assign_subset(initial_data[slot]);
  }
  PatchVariables<fd_patch::initial_data_tags> device_batch{
      exec, number_of_points, number_of_elements};
  deep_copy(exec, make_not_null(&device_batch), host_batch);

  tuples::tagged_tuple_from_typelist<state_tags> result{
      EvolvedVariables{exec, number_of_points, number_of_elements},
      PrimitiveVariables{exec, number_of_points, number_of_elements}};
  auto& evolved_variables = get<evolved_variables_tag>(result);
  auto& primitives = get<primitive_variables_tag>(result);
  copy_variables<subcell::gh_tags_on_device>(
      exec, make_not_null(&evolved_variables), device_batch);
  copy_variables<hydro::grmhd_tags<DataVector>>(
      exec, make_not_null(&primitives), device_batch);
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
  for (auto& element_variables : result) {
    tmpl::for_each<fd_patch::element_variables_tags>(
        [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          get<Tag>(element_variables).initialize(number_of_grid_points());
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
        exec, number_of_grid_points(), patch_elements_.number_of_elements()};
  }
  auto& host_evolved =
      host_evolved_variables_.enqueue_copy(exec, evolved_variables);
  auto& host_primitives = host_primitives_.enqueue_copy(exec, primitives);
  auto& host_dt = host_dt_variables_.enqueue_copy(exec, dt_variables_);
  exec.fence("grmhd::GhValenciaDivClean::dg_patch::Patch::element_variables");
  using tags = fd_patch::element_variables_tags;
  std::vector<ElementVariables> result(patch_elements_.number_of_elements());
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
    const size_t number_of_elements = patch_elements_.number_of_elements();
    dense_evolved_variables_ =
        EvolvedVariables{exec, number_of_grid_points(), number_of_elements};
    dense_primitives_ =
        PrimitiveVariables{exec, number_of_grid_points(), number_of_elements};
    dense_fixing_metric_ = PatchVariables<subcell::fixing_metric_tags>{
        exec, number_of_grid_points(), number_of_elements};
    dense_statuses_ = typename ValenciaDivClean::fd_patch::FixingAndRecovery<
        OrderedListOfPrimitiveRecoverySchemes>::Statuses{exec};
  }
  if (not TimeSteppers::dense_update_u_on_device(
          exec, make_not_null(&dense_evolved_variables_), history, time_stepper,
          time)) {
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
  const Mesh<3>& mesh = patch_elements_.dg_mesh();
  const size_t number_of_points = mesh.number_of_grid_points();
  if (observation_weights_.extent(0) != number_of_points) {
    // The weights of `definite_integral`, with which the elements compute
    // their volume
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
    observation_weights_ = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "GhValenciaDivClean DG patch observation weights"),
        number_of_points};
    Kokkos::deep_copy(exec, observation_weights_, host_weights);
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
      .grid_coordinates = fd_patch::ObservablesKokkos_detail::components<
          ::domain::Tags::Coordinates<3, Frame::Grid>>(
          logical_to_grid, {0, logical_to_grid.number_of_elements()}),
      .damping_functions = observation_gaussian_sums_.device_array(),
      .gauge = gauge_,
      .mesh = mesh,
      .weights = observation_weights_,
      .buffers = &device_observables_scratch_};
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
std::vector<evolution::dg::subcell::fd_patch::OutgoingInitialRdmpData<3>>
Patch<OrderedListOfPrimitiveRecoverySchemes>::initial_rdmp_data(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& /*primitives*/) const {
  // On the host, since the RDMP data of DG elements includes the variables
  // projected to the subcell grid. (Once per evolution, so the host memory
  // isn't kept.)
  PatchVariables<typename EvolvedVariables::tags_list, Kokkos::HostSpace>
      host_evolved{Kokkos::DefaultHostExecutionSpace{},
                   evolved_variables.number_of_grid_points(),
                   evolved_variables.number_of_elements()};
  deep_copy(exec, make_not_null(&host_evolved), evolved_variables);
  exec.fence("grmhd::GhValenciaDivClean::dg_patch::Patch::initial_rdmp_data");
  const Mesh<3>& dg_mesh = patch_elements_.dg_mesh();
  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
      dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
  std::vector<evolution::dg::subcell::RdmpTciData> rdmp_tci_data(
      patch_elements_.number_of_elements());
  for (size_t slot = 0; slot < rdmp_tci_data.size(); ++slot) {
    typename System::variables_tag::type element_variables{};
    set_data_ref_to_element(make_not_null(&element_variables), host_evolved,
                            slot);
    ValenciaDivClean::subcell::SetInitialRdmpData::apply(
        make_not_null(&rdmp_tci_data[slot]),
        get<ValenciaDivClean::Tags::TildeD>(element_variables),
        get<ValenciaDivClean::Tags::TildeYe>(element_variables),
        get<ValenciaDivClean::Tags::TildeTau>(element_variables),
        get<ValenciaDivClean::Tags::TildeB<>>(element_variables),
        evolution::dg::subcell::ActiveGrid::Dg, dg_mesh, subcell_mesh);
  }
  std::vector<evolution::dg::subcell::fd_patch::OutgoingInitialRdmpData<3>>
      result{};
  result.reserve(initial_tci_neighbors_.size());
  for (const auto& [slot, receiver, sender] : initial_tci_neighbors_) {
    result.push_back({receiver, sender, rdmp_tci_data[slot]});
  }
  return result;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
std::vector<evolution::patches::OutgoingBoundaryData<3>>
Patch<OrderedListOfPrimitiveRecoverySchemes>::prepare_send(
    const Kokkos::DefaultExecutionSpace& exec,
    const EvolvedVariables& evolved_variables,
    const PrimitiveVariables& primitives, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id, const size_t integration_order,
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
  const auto& geometry = patch_elements_.geometry();
  using inverse_jacobian_tag =
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>;
  using geometry_tags = ::domain::inertial_geometry_tags<3, true>;
  constexpr size_t first_inverse_jacobian_component =
      tmpl::front<geometry_tags>::type::size();
  static_assert(
      std::is_same_v<tmpl::at_c<geometry_tags, 1>, inverse_jacobian_tag>);
  const VolumeTermsOnDevice::InverseJacobianView inverse_jacobian =
      Kokkos::subview(geometry.inertial().view(), Kokkos::ALL(),
                      Kokkos::make_pair(first_inverse_jacobian_component,
                                        first_inverse_jacobian_component + 9),
                      Kokkos::ALL());
  std::optional<VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>>
      mesh_velocity{};
  std::optional<
      VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::DivMeshVelocity>>
      div_mesh_velocity{};
  if (patch_elements_.mesh_is_moving()) {
    mesh_velocity =
        get<::Tags::PatchView<::domain::Tags::MeshVelocityTensor<3>>>(
            geometry.inertial());
    div_mesh_velocity =
        get<::Tags::PatchView<evolution::dg::dg_patch::Tags::DivMeshVelocity>>(
            geometry.div_mesh_velocity());
  }
  volume_terms_.apply(
      exec, make_not_null(&volume_dt_), evolved_variables, primitives,
      inverse_jacobian,
      get<::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Grid>>>(
          geometry.logical_to_grid()),
      get<::Tags::PatchView<::domain::Tags::Coordinates<3, Frame::Inertial>>>(
          geometry.inertial()),
      mesh_velocity, div_mesh_velocity, gaussian_sums_.device_array(),
      constraint_damping_parameter_, atmosphere_density_);

  // The packaged data on the faces
  stage.emplace("GhValenciaDivClean::dg_patch::package_faces");
  const Mesh<3>& mesh = patch_elements_.dg_mesh();
  const auto& face_directions = patch_elements_.face_directions();
  for (size_t face = 0; face < face_directions.size(); ++face) {
    package_data_on_faces_on_device(
        exec, make_not_null(&packaged_data_[face]),
        make_not_null(&normals_[face]), make_not_null(&use_hydro_speeds_[face]),
        mesh, face_directions[face], evolved_variables, primitives,
        volume_terms_, inverse_jacobian, mesh_velocity,
        boundary_correction_->valencia_correction(),
        fixing_.equation_of_state());
    // Only the faces processed on the host, which the device writes into
    // pinned host memory
    const auto& in_direction = patch_elements_.host_faces_in_direction(face);
    if (not in_direction.host_faces.empty()) {
      evolution::dg::dg_patch::gather_elements(
          exec, host_packaged_data_[face].view(), packaged_data_[face].view(),
          in_direction.slots);
    }
  }
  // The data of the faces on external boundaries for their boundary
  // conditions, which the host applies after the wait below
  if (not boundary_faces_.empty()) {
    boundary_faces_.gather(exec, evolved_variables, primitives, volume_terms_,
                           volume_dt_, geometry.inertial());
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
  // The faces that other patches of the process read in device memory,
  // complete after the wait below, before the notices are sent
  device_data_buffer_ = face_exchange_.write(exec, exchange_batches());
  // The faces of non-conforming interfaces exchanged in device memory, in the
  // same buffer
  nonconforming_faces_.write(exec, exchange_batches(), device_data_buffer_);
  // The data of the elements with FD neighbors: for their ghost data, which
  // the host computes after the wait below for the neighbors outside this
  // process, the outboxes for the FD patches of this process (in the same
  // buffer as the faces exchanged with DG patches), and the first steps of
  // the reconstruction of the neighbors' data
  fd_neighbor_faces_.gather(exec, evolved_variables, primitives,
                            volume_terms_.gammas(), geometry.inertial(),
                            patch_elements_.mesh_is_moving(), normals_,
                            packaged_data_, device_data_buffer_);
  // The only wait for the device in a substep: the failures of the last
  // substep are reported before its state is sent
  stage.emplace("GhValenciaDivClean::dg_patch::wait_for_device");
  check_last_step(exec);
  if (not boundary_faces_.empty() or not fd_neighbor_faces_.empty()) {
    // The host reads the data of the faces on external boundaries and with
    // FD neighbors
    exec.fence("GhValenciaDivClean::dg_patch::host_read_faces");
  }
  if (not device_neighbor_patches_.empty()) {
    // The neighbors read the outbox once notified, and they notify this patch
    // of the next substep only after their reads of the last outbox completed
    // (`DeviceFaceExchange`). `check_last_step()` already waited, so this
    // costs nothing, but the exchange doesn't depend on how it waits.
    exec.fence("GhValenciaDivClean::dg_patch::face_exchange");
  }

  stage.emplace("GhValenciaDivClean::dg_patch::host_messages");
  // The messages copy the packaged data, which the next substep overwrites
  return host_faces_.messages(host_face_packaged_data_, next_time_step_id,
                              integration_order,
                              fd_neighbor_faces_.ghost_data());
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>>
Patch<OrderedListOfPrimitiveRecoverySchemes>::exchange_batches() const {
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>> result{};
  result.reserve(packaged_data_.size() + mortar_faces_.size());
  for (const auto& face_data : packaged_data_) {
    result.emplace_back(face_data.view());
  }
  for (const MortarFaces& faces : mortar_faces_) {
    result.emplace_back(faces.packaged_on_mortar.view());
  }
  return result;
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
bool Patch<OrderedListOfPrimitiveRecoverySchemes>::received_all(
    const BoundaryMessages& messages,
    const evolution::patches::Tags::DeviceDataInbox::messages_type&
        device_messages) const {
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::Patch::received_all"};
  return host_faces_.received_all(messages) and
         device_messages.size() >= device_neighbor_patches_.size();
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void Patch<OrderedListOfPrimitiveRecoverySchemes>::receive(
    const Kokkos::DefaultExecutionSpace& /*exec*/, BoundaryMessages messages,
    evolution::patches::Tags::DeviceDataInbox::messages_type device_messages) {
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::Patch::receive"};
  host_faces_.receive(std::move(messages));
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
      record, number_of_grid_points());
  auto& dt_variables = dt_variables_;
  deep_copy(exec, make_not_null(&dt_variables), volume_dt_);

  // The boundary corrections of the faces processed on the host that need
  // projections, which are copied to the device first, so that the device
  // corrections of the other faces overwrite the rest of the batches. For the
  // other faces processed on the host, the neighbors' data on the faces.
  std::optional<Kokkos::Profiling::ScopedRegion> stage{};
  // The boundary conditions on external boundaries, from the data of the last
  // `prepare_send()`, into pinned memory that the device reads below. The
  // device's reads of the last substep are done, since `prepare_send()`
  // waited for the device.
  if (not boundary_faces_.empty()) {
    stage.emplace("GhValenciaDivClean::dg_patch::boundary_conditions");
    boundary_faces_.apply(*boundary_correction_, fixing_.equation_of_state(),
                          patch_elements_.mesh_is_moving());
  }
  if (host_faces_.size() > 0) {
    stage.emplace("GhValenciaDivClean::dg_patch::host_corrections");
    // Into the pinned memory, which the device reads directly. The previous
    // substep's reads are done, since `prepare_send()` waited for the device.
    host_faces_.exterior_data(make_not_null(&host_face_exterior_));
    // The neighbors' data of faces with FD neighbors, reconstructed from their
    // ghost cells on the device
    fd_neighbor_faces_.reconstruct(
        exec,
        [this](const size_t f) -> const DataVector& {
          if (not host_faces_.neighbor_is_fd(f)) {
            ERROR("The host face " << f << " has no FD neighbor");
          }
          return host_faces_.neighbor_data(f);
        },
        device_notices_, boundary_correction_->valencia_correction(),
        fixing_.equation_of_state());
    // The neighbors' data that the device interpolates, through pinned memory
    // unless it is in device memory (copied after the pinned memory)
    Parallel::parallel_for_on_node(
        interpolated_host_faces_.size(), [this](const size_t i) {
          if (host_faces_.exchanged_on_device(interpolated_host_faces_[i])) {
            return;
          }
          const DataVector& data =
              host_faces_.neighbor_data(interpolated_host_faces_[i]);
          const gsl::span<double> destination =
              interpolated_faces_.neighbor_data(i);
          ASSERT(data.size() == destination.size(),
                 "The neighbor's data of interpolated face "
                     << interpolated_host_faces_[i] << " has " << data.size()
                     << " values instead of " << destination.size());
          for (size_t k = 0; k < data.size(); ++k) {
            destination[k] = data[k];
          }
        });
    interpolated_faces_.copy_to_device(exec);
    nonconforming_faces_.read(exec, device_notices_);
    host_faces_.boundary_corrections(make_not_null(&host_face_corrections_),
                                     host_face_packaged_data_,
                                     *boundary_correction_, false);
    for (size_t face = 0; face < corrections_.size(); ++face) {
      const auto& in_direction = patch_elements_.host_faces_in_direction(face);
      if (not in_direction.host_faces.empty()) {
        evolution::dg::dg_patch::scatter_elements(
            exec, corrections_[face].view(), host_corrections_[face].view(),
            in_direction.slots);
      }
    }
  }

  // The boundary corrections of the faces with neighbors in the patch, and
  // the lifting of all corrections
  stage.emplace("GhValenciaDivClean::dg_patch::boundary_terms_and_lift");
  const Mesh<3>& mesh = patch_elements_.dg_mesh();
  const auto& face_directions = patch_elements_.face_directions();
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>> packaged{};
  packaged.reserve(packaged_data_.size());
  for (const auto& face_data : packaged_data_) {
    packaged.emplace_back(face_data.view());
  }
  for (size_t face = 0; face < face_directions.size(); ++face) {
    patch_elements_.gather_exterior(exec, exterior_data_[face].view(), packaged,
                                    face);
    // The neighbors' data of the faces processed on the host
    const auto& in_direction = patch_elements_.host_faces_in_direction(face);
    if (not in_direction.host_faces.empty()) {
      evolution::dg::dg_patch::scatter_elements(
          exec, exterior_data_[face].view(), host_exterior_[face].view(),
          in_direction.slots);
      // Those whose neighbor's data is interpolated on the device
      interpolated_faces_.apply(exec, face, exterior_data_[face].view());
      // Those whose FD neighbor's data is reconstructed on the device
      fd_neighbor_faces_.scatter_exterior(exec, face,
                                          exterior_data_[face].view());
      // Those whose non-conforming neighbors' data is averaged on the device
      nonconforming_faces_.apply(exec, face, exterior_data_[face].view());
    }
    // The neighbors' data of the faces exchanged in device memory
    face_exchange_.gather(exec, exterior_data_[face].view(), face,
                          device_notices_);
    boundary_terms_on_device(exec, make_not_null(&corrections_[face]),
                             packaged_data_[face], exterior_data_[face],
                             boundary_terms_on_device_[face]);
    // The faces processed on the host whose corrections are computed on their
    // mortars, as `HostFaces::boundary_corrections` does
    for (size_t g = 0; g < mortar_faces_.size(); ++g) {
      MortarFaces& faces = mortar_faces_[g];
      if (faces.face != face) {
        continue;
      }
      // The data on the mortars is that of the last `prepare_send()`
      if (faces.exchanged) {
        face_exchange_.gather(exec, faces.exterior.view(),
                              face_directions.size() + g, device_notices_);
      } else {
        Kokkos::deep_copy(exec, faces.exterior.view(),
                          faces.host_exterior.view());
      }
      boundary_terms_on_device(exec, make_not_null(&faces.corrections),
                               faces.packaged_on_mortar, faces.exterior);
      faces.from_mortar.apply(exec, faces.corrections_on_face.view(),
                              faces.corrections.view());
      evolution::dg::dg_patch::scatter_device_elements(
          exec, corrections_[face].view(), faces.corrections_on_face.view(),
          faces.slots);
    }
    // The faces on external boundaries get their corrections after the
    // filters (below), which act on all faces of their elements
    if (not boundary_faces_.empty()) {
      boundary_faces_.zero_corrections(exec, corrections_[face].view(), face);
    }
    // As `ApplyBoundaryCorrections` filters the corrections before lifting
    for (auto& filter : filters_) {
      if (filter.filters_faces(step_complete_)) {
        filter.apply_on_face(exec, face, corrections_[face].view());
      }
    }
    for (auto& filter : shell_filters_) {
      if (filter.filters_faces(step_complete_)) {
        filter.apply_on_face(exec, face, corrections_[face].view(),
                             shell_filter_geometry());
      }
    }
    // The faces on external boundaries, whose corrections aren't filtered, as
    // on the host
    if (const auto& boundary_in_direction =
            patch_elements_.boundary_faces_in_direction(face);
        not boundary_in_direction.host_faces.empty()) {
      evolution::dg::dg_patch::scatter_elements(
          exec, exterior_data_[face].view(),
          boundary_faces_.exterior(face).view(), boundary_in_direction.slots);
      boundary_terms_on_device(exec, make_not_null(&corrections_[face]),
                               packaged_data_[face], exterior_data_[face],
                               boundary_faces_.mask(face));
    }
    ::dg::lift_flux_on_device(
        exec, dt_variables.view(), 0, mesh, face_directions[face],
        corrections_[face].view(),
        get(get<::Tags::PatchView<evolution::dg::Tags::MagnitudeOfNormal>>(
            normals_[face])));
  }
  // The corrections of the boundary conditions at the points of the faces on
  // external boundaries
  if (not boundary_faces_.empty()) {
    boundary_faces_.add_dt_corrections(exec, dt_variables.view());
  }
  TimeSteppers::record_value_on_device(exec, record, *evolved_variables);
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
      time_stepper, time_step_id, next_time_step_id, time_step, false,
      StepperErrorTolerances{});
  history->clean(time_stepper);
  // As `dg::Actions::SpectralFilter` after the update
  const bool step_complete = next_time_step_id.substep() == 0;
  for (auto& filter : filters_) {
    if (filter.filters_volume(step_complete)) {
      region.emplace("GhValenciaDivClean::dg_patch::filter");
      filter.apply_in_volume(exec, evolved_variables->view());
    }
  }
  for (auto& filter : shell_filters_) {
    if (filter.filters_volume(step_complete)) {
      region.emplace("GhValenciaDivClean::dg_patch::filter");
      filter.apply_in_volume(exec, evolved_variables->view(),
                             shell_filter_geometry());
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
Patch<OrderedListOfPrimitiveRecoverySchemes>::shell_filter_geometry() const {
  if (not patch_elements_.mesh_is_moving()) {
    return std::nullopt;
  }
  // The inverse Jacobians follow the coordinates in the geometry's batches
  evolution::dg::dg_patch::DeviceShellFilter::Geometry result{};
  const auto& geometry = patch_elements_.geometry();
  result.logical_to_grid = geometry.logical_to_grid().view();
  result.logical_to_inertial = geometry.inertial().view();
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
  fd_neighbor_faces_.check_last_step();
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
TimeSteppers::DeviceHistory<>
Patch<OrderedListOfPrimitiveRecoverySchemes>::initial_history(
    const TimeStepper& time_stepper) const {
  return patch_elements_.initial_history(
      time_stepper, number_of_grid_points() *
                        EvolvedVariables::number_of_independent_components);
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
void Patch<OrderedListOfPrimitiveRecoverySchemes>::pup(PUP::er& /*p*/) {}

template class Patch<
    tmpl::list<ValenciaDivClean::PrimitiveRecoverySchemes::KastaunEtAl,
               ValenciaDivClean::PrimitiveRecoverySchemes::NewmanHamlin,
               ValenciaDivClean::PrimitiveRecoverySchemes::PalenzuelaEtAl>>;
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
