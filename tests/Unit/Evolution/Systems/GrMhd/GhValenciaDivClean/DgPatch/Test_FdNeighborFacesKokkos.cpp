// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/SliceVariables.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Slice.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Block.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DgSubcell/GhostData.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Projection.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DgSubcell/SliceData.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryCorrections/ProductOfCorrections.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/FdNeighborFacesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/MonotonisedCentral.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/PositivityPreservingAdaptiveOrder.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/NeighborPackagedData.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/PrimitiveGhostData.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/FiniteDifference/FallbackReconstructorType.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/WrappedGr.hpp"
#include "PointwiseFunctions/AnalyticSolutions/RelativisticEuler/TovStar.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/Equilibrium3D.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/HybridEos.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/PolytropicFluid.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/Spectral.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
using TheSystem = fd_patch::System;
using prim_tags = hydro::grmhd_tags<DataVector>;
using gh_tags = subcell::gh_tags_on_device;
using evolved_tags = subcell::evolved_tags_on_device;
using ghost_tags = Tags::primitive_grmhd_and_spacetime_reconstruction_tags;
using gamma_tags = VolumeTermsOnDevice::gamma_tags;
using geometry_tags = domain::inertial_geometry_tags<3, true>;
using BoundaryCorrection = BoundaryCorrectionOnDevice;
constexpr size_t number_of_rdmp_values = 8;

template <typename Tags>
PatchVariables<Tags> to_device(const Kokkos::DefaultExecutionSpace& exec,
                               const Variables<Tags>& vars) {
  PatchVariables<Tags, Kokkos::HostSpace> host{vars.number_of_grid_points(), 1};
  Variables<Tags> element{};
  set_data_ref_to_element(make_not_null(&element), host, 0);
  element = vars;
  PatchVariables<Tags> result{exec, vars.number_of_grid_points(), 1};
  deep_copy(exec, make_not_null(&result), host);
  exec.fence();
  return result;
}

template <typename Tags>
Variables<Tags> to_host(const Kokkos::DefaultExecutionSpace& exec,
                        const PatchVariables<Tags>& batch) {
  PatchVariables<Tags, Kokkos::HostSpace> host{batch.number_of_grid_points(),
                                               batch.number_of_elements()};
  deep_copy(exec, make_not_null(&host), batch);
  exec.fence();
  Variables<Tags> element{};
  set_data_ref_to_element(make_not_null(&element), host, 0);
  // A copy that owns its data, since the batch is freed on return
  Variables<Tags> result = element;
  return result;
}

// The primitive and GH variables of the TOV star at the `coords`, with random
// perturbations, and with a velocity, a magnetic field and a temperature, so
// that all terms of the packaged data contribute (as in the test of the FD time
// derivative on the device)
template <typename Solution>
std::pair<Variables<prim_tags>, Variables<gh_tags>> perturbed_variables(
    const gsl::not_null<std::mt19937*> generator, const Solution& soln,
    const tnsr::I<DataVector, 3, Frame::Grid>& grid_coords) {
  // The grid frame is the inertial frame
  const size_t number_of_points = get<0>(grid_coords).size();
  tnsr::I<DataVector, 3> coords{number_of_points};
  for (size_t i = 0; i < 3; ++i) {
    coords.get(i) = grid_coords.get(i);
  }
  Variables<prim_tags> prims{number_of_points};
  prims.assign_subset(soln.variables(coords, 0.0, prim_tags{}));
  Variables<gh_tags> gh_vars{number_of_points};
  gh_vars.assign_subset(soln.variables(coords, 0.0, gh_tags{}));
  std::uniform_real_distribution<> unit(-1.0, 1.0);
  const auto random = [&generator, &unit, number_of_points]() {
    return make_with_random_values<DataVector>(generator, make_not_null(&unit),
                                               DataVector{number_of_points});
  };
  get(get<hydro::Tags::RestMassDensity<DataVector>>(prims)) *=
      1.0 + 0.05 * random();
  get(get<hydro::Tags::Temperature<DataVector>>(prims)) =
      0.01 + 0.005 * random();
  get(get<hydro::Tags::ElectronFraction<DataVector>>(prims)) =
      0.15 + 0.05 * random();
  get(get<hydro::Tags::DivergenceCleaningField<DataVector>>(prims)) =
      1.0e-3 * random();
  auto& velocity = get<hydro::Tags::SpatialVelocity<DataVector, 3>>(prims);
  auto& magnetic_field = get<hydro::Tags::MagneticField<DataVector, 3>>(prims);
  for (size_t i = 0; i < 3; ++i) {
    velocity.get(i) = 0.05 * random();
    magnetic_field.get(i) = 1.0e-3 * random();
  }
  for (auto& component :
       get<gr::Tags::SpacetimeMetric<DataVector, 3>>(gh_vars)) {
    component += 1.0e-4 * random();
  }
  for (auto& component : get<gh::Tags::Pi<DataVector, 3>>(gh_vars)) {
    component += 1.0e-3 * random();
  }
  for (auto& component : get<gh::Tags::Phi<DataVector, 3>>(gh_vars)) {
    component += 1.0e-3 * random();
  }
  // The Lorentz factor of the velocity in the perturbed metric
  const auto spatial_metric = gr::spatial_metric(
      get<gr::Tags::SpacetimeMetric<DataVector, 3>>(gh_vars));
  DataVector v_squared{number_of_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      v_squared += spatial_metric.get(i, j) * velocity.get(i) * velocity.get(j);
    }
  }
  get(get<hydro::Tags::LorentzFactor<DataVector>>(prims)) =
      1.0 / sqrt(1.0 - v_squared);
  return {std::move(prims), std::move(gh_vars)};
}

// The ghost variables of the primitive and GH variables
Variables<ghost_tags> ghost_variables(const Variables<prim_tags>& prims,
                                      const Variables<gh_tags>& gh_vars) {
  Variables<ghost_tags> result{prims.number_of_grid_points()};
  result.assign_subset(prims);
  result.assign_subset(gh_vars);
  auto& lorentz_factor_times_velocity =
      get<hydro::Tags::LorentzFactorTimesSpatialVelocity<DataVector, 3>>(
          result);
  for (size_t i = 0; i < 3; ++i) {
    lorentz_factor_times_velocity.get(i) =
        get<hydro::Tags::SpatialVelocity<DataVector, 3>>(prims).get(i) *
        get(get<hydro::Tags::LorentzFactor<DataVector>>(prims));
  }
  return result;
}

// The equation of state of the TOV star and the one the evolution uses
struct EquationsOfStateForTest {
  std::unique_ptr<EquationsOfState::EquationOfState<true, 1>> star;
  std::unique_ptr<EquationsOfState::EquationOfState<true, 3>> evolution;
};

EquationsOfStateForTest polytrope() {
  auto star =
      std::make_unique<EquationsOfState::PolytropicFluid<true>>(100.0, 2.0);
  auto evolution = star->promote_to_3d_eos();
  return {.star = std::move(star), .evolution = std::move(evolution)};
}

// The equation of state of the BNS runs
EquationsOfStateForTest hybrid_spectral() {
  const EquationsOfState::Spectral spectral{
      1.0118e-4, 3.3625e-7, {2.0, 0.0, 0.4029, -0.1008}, 0.005};
  return {.star = std::make_unique<EquationsOfState::Spectral>(spectral),
          .evolution = std::make_unique<EquationsOfState::Equilibrium3D<
              EquationsOfState::HybridEos<EquationsOfState::Spectral>>>(
              EquationsOfState::HybridEos<EquationsOfState::Spectral>{spectral,
                                                                      1.75})};
}

// The packaged data that the device reconstructs from the ghost cells of FD
// neighbors in all six directions of an element of a perturbed TOV star is
// the one that `subcell::neighbor_packaged_data_on_face` computes on the host
// (as `subcell::NeighborPackagedData` does for DG elements), to roundoff.
// With `on_device`, the neighbors are in an FD patch of the process (patch 1),
// whose outbox holds their ghost cells, and the DG patch (patch 0) writes its
// ghost variables and packaged data into its outboxes for them.
template <typename Reconstructor>
void test(const gsl::not_null<std::mt19937*> generator,
          const Reconstructor& reconstructor, const bool mesh_is_moving,
          const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
          const EquationsOfStateForTest& equations_of_state = polytrope(),
          const bool on_device = false) {
  CAPTURE(pretty_type::short_name<Reconstructor>());
  CAPTURE(on_device);
  CAPTURE(reconstructor.ghost_zone_size());
  CAPTURE(mesh_is_moving);
  CAPTURE(pretty_type::get_runtime_type_name(*equations_of_state.evolution));
  using Affine = domain::CoordinateMaps::Affine;
  using Affine3D =
      domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;
  const Kokkos::DefaultExecutionSpace exec{};
  std::uniform_real_distribution<> unit(-1.0, 1.0);

  const gh::Solutions::WrappedGr<::RelativisticEuler::Solutions::TovStar> soln{
      1.28e-3, equations_of_state.star->get_clone(),
      RelativisticEuler::Solutions::TovCoordinates::Schwarzschild};
  const Affine affine_map{-1.0, 1.0, -4.0, 4.0};
  const Affine3D coordinate_map{affine_map, affine_map, affine_map};
  std::vector<Block<3>> blocks;
  blocks.emplace_back(
      domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          coordinate_map),
      0, DirectionMap<3, BlockNeighbors<3>>{});
  // An element with neighbors in all directions
  const ElementId<3> element_id{
      0, {SegmentId{3, 4}, SegmentId{3, 4}, SegmentId{3, 4}}};
  const auto element = domain::create_initial_element(
      element_id, blocks,
      std::vector<std::array<size_t, 3>>{std::array<size_t, 3>{{3, 3, 3}}});
  const ElementMap<3, Frame::Grid> element_map{
      element_id,
      domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          coordinate_map)};

  const Mesh<3> dg_mesh{5, Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
      dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
  const size_t number_of_points = dg_mesh.number_of_grid_points();
  const size_t ghost_zone_size = reconstructor.ghost_zone_size();
  const auto dg_coords = element_map(logical_coordinates(dg_mesh));

  // The data of the element
  const auto [prims, gh_vars] = perturbed_variables(generator, soln, dg_coords);
  Variables<evolved_tags> evolved{number_of_points, 0.0};
  evolved.assign_subset(gh_vars);
  Variables<gamma_tags> gammas{number_of_points};
  get(get<gh::Tags::ConstraintGamma0>(gammas)) =
      0.1 + 0.05 * make_with_random_values<DataVector>(
                       generator, make_not_null(&unit), number_of_points);
  get(get<gh::Tags::ConstraintGamma1>(gammas)) =
      -0.5 + 0.4 * make_with_random_values<DataVector>(
                       generator, make_not_null(&unit), number_of_points);
  get(get<gh::Tags::ConstraintGamma2>(gammas)) =
      1.0 + 0.5 * make_with_random_values<DataVector>(
                      generator, make_not_null(&unit), number_of_points);
  Variables<geometry_tags> geometry{number_of_points, 0.0};
  auto& mesh_velocity = get<domain::Tags::MeshVelocityTensor<3>>(geometry);
  for (size_t i = 0; i < 3; ++i) {
    mesh_velocity.get(i) =
        0.1 * dg_coords.get(i) +
        0.05 * make_with_random_values<DataVector>(
                   generator, make_not_null(&unit), number_of_points);
  }
  const auto spatial_metric = gr::spatial_metric(
      get<gr::Tags::SpacetimeMetric<DataVector, 3>>(gh_vars));
  const auto inverse_spatial_metric =
      determinant_and_inverse(spatial_metric).second;

  // The faces in all directions, their FD neighbors' data (their ghost cells
  // and RDMP data), and the unit normal covectors of the element on them
  const auto& all_directions = Direction<3>::all_directions();
  const std::vector<Direction<3>> face_directions(all_directions.begin(),
                                                  all_directions.end());
  std::vector<FdNeighborFaces::Face> faces{};
  std::vector<DataVector> neighbor_data{};
  std::vector<PatchVariables<face_normal_tags>> normals{};
  std::vector<tnsr::i<DataVector, 3>> normal_covectors{};
  for (size_t face = 0; face < face_directions.size(); ++face) {
    const Direction<3>& direction = face_directions[face];
    faces.push_back({.host_face = face,
                     .slot = 0,
                     .face = face,
                     .on_device = on_device,
                     .neighbor_patch = 1,
                     .neighbor_face = DirectionalId<3>{
                         direction.opposite(),
                         *element.neighbors().at(direction).begin()}});
    auto neighbor_logical_coords = logical_coordinates(subcell_mesh);
    neighbor_logical_coords.get(direction.dimension()) +=
        2.0 * direction.sign();
    const auto [neighbor_prims, neighbor_gh_vars] = perturbed_variables(
        generator, soln, element_map(neighbor_logical_coords));
    const DataVector ghost_cells =
        evolution::dg::subcell::slice_data(
            ghost_variables(neighbor_prims, neighbor_gh_vars),
            subcell_mesh.extents(), ghost_zone_size,
            std::unordered_set{direction.opposite()}, 0, {})
            .at(direction.opposite());
    DataVector& data = neighbor_data.emplace_back(
        ghost_cells.size() + number_of_rdmp_values, 0.0);
    for (size_t i = 0; i < ghost_cells.size(); ++i) {
      data[i] = ghost_cells[i];
    }

    const size_t slice_index = direction.side() == Side::Lower
                                   ? 0
                                   : dg_mesh.extents(direction.dimension()) - 1;
    const auto face_inverse_metric =
        data_on_slice(inverse_spatial_metric, dg_mesh.extents(),
                      direction.dimension(), slice_index);
    const size_t face_points =
        dg_mesh.slice_away(direction.dimension()).number_of_grid_points();
    Variables<face_normal_tags> face_normals{face_points, 0.0};
    auto& covector = get<evolution::dg::Tags::NormalCovector<3>>(face_normals);
    covector.get(direction.dimension()) = direction.sign();
    auto& magnitude = get<evolution::dg::Tags::MagnitudeOfNormal>(face_normals);
    // The covector `direction.sign()` times the unit covector in the
    // dimension, normalized with the inverse spatial metric
    get(magnitude) = sqrt(
        face_inverse_metric.get(direction.dimension(), direction.dimension()));
    for (size_t i = 0; i < 3; ++i) {
      covector.get(i) /= get(magnitude);
    }
    normal_covectors.push_back(covector);
    normals.push_back(to_device(exec, face_normals));
  }

  // On the host, for each face
  const BoundaryCorrection boundary_correction{
      gh::BoundaryCorrections::UpwindPenalty<3>{},
      ValenciaDivClean::BoundaryCorrections::Hll{1.0e-30, 1.0e-8}};
  const auto subcell_volume_prims = evolution::dg::subcell::fd::project(
      prims, dg_mesh, subcell_mesh.extents());
  Variables<Tags::spacetime_reconstruction_tags> spacetime_vars{
      number_of_points};
  spacetime_vars.assign_subset(gh_vars);
  const auto subcell_volume_spacetime_vars =
      evolution::dg::subcell::fd::project(spacetime_vars, dg_mesh,
                                          subcell_mesh.extents());
  std::vector<DataVector> expected{};
  for (size_t face = 0; face < face_directions.size(); ++face) {
    const Direction<3>& direction = face_directions[face];
    DirectionalIdMap<3, evolution::dg::subcell::GhostData> ghost_data{};
    const DirectionalId<3> mortar_id{
        direction, *element.neighbors().at(direction).begin()};
    ghost_data[mortar_id] = evolution::dg::subcell::GhostData{1};
    DataVector& ghost_cells =
        ghost_data.at(mortar_id).neighbor_ghost_data_for_reconstruction();
    ghost_cells.destructive_resize(neighbor_data[face].size() -
                                   number_of_rdmp_values);
    std::copy(neighbor_data[face].begin(),
              std::prev(neighbor_data[face].end(),
                        static_cast<std::ptrdiff_t>(number_of_rdmp_values)),
              ghost_cells.begin());
    const size_t slice_index = direction.side() == Side::Lower
                                   ? 0
                                   : dg_mesh.extents(direction.dimension()) - 1;
    std::optional<tnsr::I<DataVector, 3>> mesh_velocity_on_face{};
    if (mesh_is_moving) {
      mesh_velocity_on_face = data_on_slice(mesh_velocity, dg_mesh.extents(),
                                            direction.dimension(), slice_index);
    }
    expected.push_back(subcell::neighbor_packaged_data_on_face<TheSystem>(
        boundary_correction, reconstructor, *equations_of_state.evolution,
        fix_to_atmosphere, element, ghost_data, dg_mesh, subcell_mesh,
        evolution::dg::subcell::fd::ReconstructionMethod::DimByDim,
        subcell_volume_prims, subcell_volume_spacetime_vars, direction,
        mesh_velocity_on_face,
        data_on_slice(get<gh::Tags::ConstraintGamma1>(gammas),
                      dg_mesh.extents(), direction.dimension(), slice_index),
        data_on_slice(get<gh::Tags::ConstraintGamma2>(gammas),
                      dg_mesh.extents(), direction.dimension(), slice_index),
        normal_covectors[face]));
  }

  // On the device. The FD patch's outbox holds the ghost cells in the buffer
  // of the notice, and other values in the other buffer.
  if (on_device) {
    evolution::patches::DeviceOutbox outbox{};
    std::vector<double> ghost_cells{};
    for (size_t face = 0; face < face_directions.size(); ++face) {
      const size_t size = neighbor_data[face].size() - number_of_rdmp_values;
      outbox.faces.emplace(faces[face].neighbor_face,
                           std::pair{ghost_cells.size(), size});
      ghost_cells.insert(
          ghost_cells.end(), neighbor_data[face].begin(),
          std::prev(neighbor_data[face].end(),
                    static_cast<std::ptrdiff_t>(number_of_rdmp_values)));
    }
    for (size_t buffer = 0; buffer < 2; ++buffer) {
      gsl::at(outbox.buffers, buffer) =
          Kokkos::View<double*>{"FD outbox", ghost_cells.size()};
      const auto host =
          Kokkos::create_mirror_view(gsl::at(outbox.buffers, buffer));
      for (size_t i = 0; i < ghost_cells.size(); ++i) {
        host(i) = buffer == 1 ? ghost_cells[i] : 1.0e10;
      }
      Kokkos::deep_copy(exec, gsl::at(outbox.buffers, buffer), host);
    }
    exec.fence();
    evolution::patches::publish_device_outbox(1, "fd_ghost_cells",
                                              std::move(outbox));
  }
  std::vector<PatchVariables<packaged_data_tags>> packaged_data{};
  std::vector<DataVector> host_packaged_data{};
  for (const Direction<3>& direction : face_directions) {
    const size_t face_points =
        dg_mesh.slice_away(direction.dimension()).number_of_grid_points();
    Variables<packaged_data_tags> packaged{face_points};
    fill_with_random_values(make_not_null(&packaged), generator,
                            make_not_null(&unit));
    const gsl::span<const double> values{packaged.data(), packaged.size()};
    DataVector& host_values = host_packaged_data.emplace_back(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      host_values[i] = values[i];
    }
    packaged_data.push_back(to_device(exec, packaged));
  }
  constexpr size_t buffer = 1;
  FdNeighborFaces fd_neighbor_faces{
      exec,
      0,
      dg_mesh,
      {element},
      face_directions,
      faces,
      number_of_rdmp_values,
      reconstructor,
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim,
      fix_to_atmosphere};
  CHECK_FALSE(fd_neighbor_faces.empty());
  CHECK(fd_neighbor_faces.device_neighbor_patches() ==
        (on_device ? std::vector<size_t>{1} : std::vector<size_t>{}));
  fd_neighbor_faces.gather(exec, to_device(exec, evolved),
                           to_device(exec, prims), to_device(exec, gammas),
                           to_device(exec, geometry), mesh_is_moving, normals,
                           packaged_data, buffer);
  exec.fence();
  // The ghost data that the element sends, as `PrimitiveGhostVariables`
  // computes it on the DG grid, with zero RDMP data in the messages
  DataVector expected_ghost_data = subcell::PrimitiveGhostVariables::apply(
      prims, get<gr::Tags::SpacetimeMetric<DataVector, 3>>(gh_vars),
      get<gh::Tags::Phi<DataVector, 3>>(gh_vars),
      get<gh::Tags::Pi<DataVector, 3>>(gh_vars), number_of_rdmp_values);
  std::fill(std::prev(expected_ghost_data.end(),
                      static_cast<std::ptrdiff_t>(number_of_rdmp_values)),
            expected_ghost_data.end(), 0.0);
  const auto& ghost_data = fd_neighbor_faces.ghost_data();
  REQUIRE(ghost_data.size() == 1);
  if (on_device) {
    // No messages, so no ghost data for them, but the ghost variables (without
    // RDMP data) and the packaged data of each face in the outboxes
    CHECK(ghost_data[0].empty());
    const auto read = [](const auto& outbox, const DirectionalId<3>& key) {
      const auto [offset, size] = outbox.faces.at(key);
      const auto host = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, gsl::at(outbox.buffers, buffer));
      DataVector result(size);
      for (size_t i = 0; i < size; ++i) {
        result[i] = host(offset + i);
      }
      return result;
    };
    const auto ghost_variables_outbox =
        evolution::patches::published_device_outbox(0, "dg_ghost_variables");
    const auto packaged_outbox =
        evolution::patches::published_device_outbox(0, "dg_packaged");
    const DataVector expected_ghost_variables{
        expected_ghost_data.data(),
        expected_ghost_data.size() - number_of_rdmp_values};
    for (size_t face = 0; face < face_directions.size(); ++face) {
      const DirectionalId<3> key{face_directions[face], element.id()};
      CHECK(read(ghost_variables_outbox, key) == expected_ghost_variables);
      CHECK(read(packaged_outbox, key) == host_packaged_data[face]);
    }
  } else {
    DataVector sent(ghost_data[0].size());
    for (size_t i = 0; i < sent.size(); ++i) {
      sent[i] = ghost_data[0][i];
    }
    CHECK(sent == expected_ghost_data);
  }
  fd_neighbor_faces.reconstruct(
      exec,
      [&neighbor_data, on_device](const size_t host_face) -> const DataVector& {
        if (on_device) {
          ERROR("The faces don't read their neighbors' data from messages");
        }
        return neighbor_data.at(host_face);
      },
      on_device ? std::vector<std::pair<size_t, size_t>>{{1, buffer}}
                : std::vector<std::pair<size_t, size_t>>{},
      boundary_correction.valencia_correction(), *equations_of_state.evolution);
  const Approx custom_approx = Approx::custom().epsilon(1.0e-11).scale(1.0);
  for (size_t face = 0; face < face_directions.size(); ++face) {
    CAPTURE(face_directions[face]);
    const size_t face_points =
        dg_mesh.slice_away(face_directions[face].dimension())
            .number_of_grid_points();
    PatchVariables<packaged_data_tags> exterior{exec, face_points, 1};
    fd_neighbor_faces.scatter_exterior(exec, face, exterior.view());
    const auto device_result = to_host(exec, exterior);
    const gsl::span<const double> values{device_result.data(),
                                         device_result.size()};
    DataVector device_data(values.size());
    for (size_t i = 0; i < device_data.size(); ++i) {
      device_data[i] = values[i];
    }
    CHECK_ITERABLE_CUSTOM_APPROX(device_data, expected[face], custom_approx);
  }
  exec.fence();
  CHECK_NOTHROW(fd_neighbor_faces.check_last_step());
}

// [[TimeOut, 30]]
SPECTRE_TEST_CASE("Unit.GhValenciaDivClean.DgPatch.FdNeighborFacesKokkos",
                  "[Unit][Evolution][Kokkos]") {
  MAKE_GENERATOR(generator);
  using ::fd::reconstruction::FallbackReconstructorType;
  using ::VariableFixing::FixReconstructedStateToAtmosphere;
  const VariableFixing::FixToAtmosphere<3> no_fix{1.0e-20, 1.1e-20,
                                                  std::nullopt, std::nullopt};
  // The density of the star in the element is about 1.2e-3, so this cutoff
  // fixes a part of the reconstructed states to the atmosphere if the
  // reconstructor does at DG-FD interfaces
  const VariableFixing::FixToAtmosphere<3> fix{1.1e-3, 1.2e-3, std::nullopt,
                                               std::nullopt};
  const fd::MonotonisedCentralPrim<TheSystem> monotonised_central{
      FixReconstructedStateToAtmosphere::Never, true};
  const fd::PositivityPreservingAdaptiveOrderPrim<TheSystem> adaptive_order{
      3.8,
      std::nullopt,
      std::nullopt,
      FallbackReconstructorType::MonotonisedCentral,
      FixReconstructedStateToAtmosphere::Never,
      false};
  for (const bool mesh_is_moving : {false, true}) {
    test(make_not_null(&generator), monotonised_central, mesh_is_moving,
         no_fix);
    test(make_not_null(&generator), adaptive_order, mesh_is_moving, no_fix);
  }
  // Fixing the reconstructed states to the atmosphere at DG-FD interfaces,
  // and reconstructing rho T
  const fd::MonotonisedCentralPrim<TheSystem> fixed_monotonised_central{
      FixReconstructedStateToAtmosphere::AtDgFdInterfaceOnly, true};
  const fd::PositivityPreservingAdaptiveOrderPrim<TheSystem>
      fixed_adaptive_order{3.8,
                           std::nullopt,
                           std::nullopt,
                           FallbackReconstructorType::MonotonisedCentral,
                           FixReconstructedStateToAtmosphere::Always,
                           true};
  test(make_not_null(&generator), fixed_monotonised_central, true, fix);
  test(make_not_null(&generator), fixed_adaptive_order, false, fix);
  // The equation of state and reconstruction of the BNS runs, which don't fix
  // the states at DG-FD interfaces
  const fd::PositivityPreservingAdaptiveOrderPrim<TheSystem> bns_adaptive_order{
      3.8,
      std::nullopt,
      std::nullopt,
      FallbackReconstructorType::MonotonisedCentral,
      FixReconstructedStateToAtmosphere::OnFdOnly,
      false};
  test(make_not_null(&generator), bns_adaptive_order, true, fix,
       hybrid_spectral());
  // The faces exchanging their data with FD patches of the process in device
  // memory
  test(make_not_null(&generator), monotonised_central, false, no_fix,
       polytrope(), true);
  test(make_not_null(&generator), bns_adaptive_order, true, fix,
       hybrid_spectral(), true);
}
}  // namespace
}  // namespace grmhd::GhValenciaDivClean::dg_patch
