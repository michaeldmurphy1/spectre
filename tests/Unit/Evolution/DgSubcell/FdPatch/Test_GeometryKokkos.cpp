// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/DeviceMap.hpp"
#include "Domain/CoordinateMaps/DeviceMapData.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/Rotation.hpp"
#include "Domain/CoordinateMaps/TimeDependent/CubicScale.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CoordinateMaps/TimeDependent/Translation.hpp"
#include "Domain/CoordinateMaps/Wedge.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Evolution/DgSubcell/FdPatch/GeometryKokkos.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Projection.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/GridToInertial.hpp"
#include "Evolution/TagsDomain.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Parity.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace {
namespace fd_patch = evolution::dg::subcell::fd_patch;
using GridToInertial =
    domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>;

template <typename View>
DataVector to_data_vector(const View& view) {
  DataVector result(view.extent(0));
  for (size_t i = 0; i < result.size(); ++i) {
    result[i] = view(i);
  }
  return result;
}

// The elements of a curved block, so the inverse Jacobians aren't diagonal,
// or of an affine block
std::vector<ElementMap<3, Frame::Grid>> make_element_maps(const bool curved) {
  using Affine = domain::CoordinateMaps::Affine;
  using Affine3D =
      domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;
  std::vector<ElementMap<3, Frame::Grid>> result{};
  for (size_t index = 0; index < 4; ++index) {
    const ElementId<3> id{
        0,
        {{SegmentId{1, index % 2}, SegmentId{1, index / 2}, SegmentId{0, 0}}}};
    if (curved) {
      result.emplace_back(
          id,
          domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
              domain::CoordinateMaps::Wedge<3>{
                  1.0, 3.0, 0.0, 1.0, OrientationMap<3>::create_aligned(),
                  true}));
    } else {
      result.emplace_back(
          id,
          domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
              Affine3D{Affine{-1.0, 1.0, 2.0, 4.0},
                       Affine{-1.0, 1.0, -3.0, -1.5},
                       Affine{-1.0, 1.0, 0.5, 3.0}}));
    }
  }
  return result;
}

domain::FunctionsOfTimeMap make_functions_of_time(const double time,
                                                  const bool uniform) {
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<2>;
  domain::FunctionsOfTimeMap result{};
  result["ExpansionA"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{1.1}, {0.2}, {0.03}}}, time + 1.0);
  result["ExpansionB"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{uniform ? 1.1 : 1.05}, {0.2}, {0.03}}},
      time + 1.0);
  result["Translation"] = std::make_unique<Polynomial>(
      0.0,
      std::array<DataVector, 3>{
          {{0.1, -0.2, 0.3}, {0.4, 0.5, -0.6}, {0.01, 0.02, 0.03}}},
      time + 1.0);
  return result;
}

// A rotation, a uniform expansion and a translation, so the map is affine
// with a matrix that isn't symmetric
std::unique_ptr<GridToInertial> make_grid_to_inertial() {
  return domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
      domain::CoordinateMaps::Rotation<3>{0.3, -0.5, 0.7},
      domain::CoordinateMaps::TimeDependent::CubicScale<3>{10.0, "ExpansionA",
                                                           "ExpansionB"},
      domain::CoordinateMaps::TimeDependent::Translation<3>{"Translation"});
}

// The grid to inertial map of the cubes of the BNS domain creator: a rotation
// by a quaternion function of time, an expansion and a translation inside the
// inner radius, all depending on time
std::unique_ptr<GridToInertial> make_rot_scale_trans() {
  using Map = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
  return domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
      Map{std::pair<std::string, std::string>{"ExpansionA", "ExpansionB"},
          "Rotation", "Translation", 20.0, 100.0, Map::BlockRegion::Inner});
}

domain::FunctionsOfTimeMap make_rot_scale_trans_functions_of_time(
    const double time) {
  auto result = make_functions_of_time(time, false);
  result["Rotation"] =
      std::make_unique<domain::FunctionsOfTime::QuaternionFunctionOfTime<3>>(
          0.0, std::array<DataVector, 1>{DataVector{{1.0, 0.0, 0.0, 0.0}}},
          std::array<DataVector, 4>{{{0.1, -0.2, 0.3},
                                     {0.2, 0.1, 0.5},
                                     {0.0, 0.0, 0.01},
                                     {0.0, 0.0, 0.0}}},
          time + 1.0);
  return result;
}

// Compares the inertial geometry on the device with the host computation of
// `grmhd::ValenciaDivClean::subcell::TimeDerivative` and the subcell compute
// tags.
void check_inertial_geometry(
    const std::vector<ElementMap<3, Frame::Grid>>& element_maps,
    const Mesh<3>& dg_mesh, const GridToInertial& grid_to_inertial,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time,
    const bool curved) {
  const Kokkos::DefaultExecutionSpace exec{};
  const size_t number_of_elements = element_maps.size();
  const auto logical_to_grid =
      fd_patch::logical_to_grid(exec, element_maps, dg_mesh);
  CHECK(get<0>(logical_to_grid.corners).size() == 8 * number_of_elements);
  const auto affine = evolution::patches::affine_grid_to_inertial(
      grid_to_inertial, time, functions_of_time, logical_to_grid.corners);
  CHECK(affine.is_moving == not grid_to_inertial.is_identity());
  // Without sample points the map isn't checked, and the parameters are the
  // same
  const auto unchecked = evolution::patches::affine_grid_to_inertial(
      grid_to_inertial, time, functions_of_time,
      tnsr::I<DataVector, 3, Frame::Grid>{});
  CHECK(unchecked.inverse_jacobian == affine.inverse_jacobian);
  CHECK(unchecked.det_inverse_jacobian == affine.det_inverse_jacobian);
  CHECK(unchecked.velocity_matrix == affine.velocity_matrix);
  CHECK(unchecked.velocity_offset == affine.velocity_offset);
  CHECK(unchecked.div_mesh_velocity == affine.div_mesh_velocity);
  CHECK(unchecked.is_moving == affine.is_moving);

  PatchVariables<fd_patch::inertial_face_tags> faces{
      exec, logical_to_grid.faces.number_of_grid_points(),
      3 * number_of_elements};
  PatchVariables<fd_patch::inertial_cell_tags> cells{
      exec, logical_to_grid.cells.number_of_grid_points(), number_of_elements};
  // The same map for the faces in every direction of every element
  const Kokkos::View<evolution::patches::AffineGridToInertial*> maps{
      "maps", 3 * number_of_elements};
  Kokkos::deep_copy(exec, maps, affine);
  fd_patch::inertial_geometry_on_device(exec, make_not_null(&faces),
                                        make_not_null(&cells), logical_to_grid,
                                        maps);
  ElementMajorPatchVariables<fd_patch::inertial_face_tags, Kokkos::HostSpace> host_faces{
      Kokkos::DefaultHostExecutionSpace{}, faces.number_of_grid_points(),
      faces.number_of_elements()};
  ElementMajorPatchVariables<fd_patch::inertial_cell_tags, Kokkos::HostSpace> host_cells{
      Kokkos::DefaultHostExecutionSpace{}, cells.number_of_grid_points(),
      cells.number_of_elements()};
  deep_copy(exec, make_not_null(&host_faces), faces);
  deep_copy(exec, make_not_null(&host_cells), cells);
  exec.fence();

  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
      dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
  const auto dg_logical_coords = logical_coordinates(dg_mesh);
  const auto cell_logical_coords = logical_coordinates(subcell_mesh);
  const Approx custom_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  for (size_t e = 0; e < number_of_elements; ++e) {
    CAPTURE(e);
    const auto& element_map = element_maps[e];
    // The logical to inertial inverse Jacobian as
    // `fd::Tags::InverseJacobianLogicalToInertialCompute` and the domain
    // compute tags
    const auto logical_to_inertial_inv_jacobian =
        [&](const tnsr::I<DataVector, 3, Frame::ElementLogical>& logical) {
          const auto grid_coords = element_map(logical);
          const auto grid_inv_jacobian = element_map.inv_jacobian(logical);
          const auto [inertial_coords, inertial_inv_jacobian, jacobian,
                      mesh_velocity] =
              grid_to_inertial.coords_frame_velocity_jacobians(
                  grid_coords, time, functions_of_time);
          InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>
              inv_jacobian{get<0>(logical).size(), 0.0};
          for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
              for (size_t k = 0; k < 3; ++k) {
                inv_jacobian.get(i, j) += grid_inv_jacobian.get(i, k) *
                                          inertial_inv_jacobian.get(k, j);
              }
            }
          }
          return std::tuple{inv_jacobian, mesh_velocity, inertial_coords};
        };

    const auto [cell_inv_jacobian, cell_mesh_velocity, cell_coords] =
        logical_to_inertial_inv_jacobian(cell_logical_coords);
    const auto element_cells = host_cells.element(e);
    CHECK_ITERABLE_CUSTOM_APPROX(
        to_data_vector(
            get(get<::Tags::MirrorView<fd_patch::Tags::CellDetInverseJacobian,
                                       Kokkos::HostSpace>>(element_cells))),
        get(determinant(cell_inv_jacobian)), custom_approx);

    const auto [dg_inv_jacobian, dg_mesh_velocity, dg_inertial_coords] =
        logical_to_inertial_inv_jacobian(dg_logical_coords);
    const auto dg_det_inv_jacobian = determinant(dg_inv_jacobian);
    // The host computes the divergence of the mesh velocity with spectral
    // derivatives, which are only exact for affine element maps
    if (affine.is_moving and not curved) {
      std::optional<Scalar<DataVector>> div_mesh_velocity{};
      evolution::domain::Tags::DivMeshVelocityCompute<3>::function(
          make_not_null(&div_mesh_velocity), std::optional{dg_mesh_velocity},
          dg_mesh, dg_inv_jacobian, dg_inertial_coords);
      CHECK_ITERABLE_CUSTOM_APPROX(
          get(div_mesh_velocity.value()),
          DataVector(dg_mesh.number_of_grid_points(), affine.div_mesh_velocity),
          custom_approx);
    }
    for (size_t i = 0; i < 3; ++i) {
      CAPTURE(i);
      Index<3> face_mesh_extents = subcell_mesh.extents();
      face_mesh_extents[i] += 1;
      const auto element_faces = host_faces.element(i * number_of_elements + e);
      for (size_t j = 0; j < 3; ++j) {
        CAPTURE(j);
        CHECK_ITERABLE_CUSTOM_APPROX(
            to_data_vector(
                get<::Tags::MirrorView<fd_patch::Tags::FaceConormal,
                                       Kokkos::HostSpace>>(element_faces)
                    .get(j)),
            evolution::dg::subcell::fd::project_to_faces(
                dg_inv_jacobian.get(i, j), dg_mesh, face_mesh_extents, i,
                (i == 0) != (j == 0) ? Spectral::Parity::Odd
                                     : Spectral::Parity::Even),
            custom_approx);
        const DataVector expected_mesh_velocity =
            affine.is_moving
                ? evolution::dg::subcell::fd::project_to_faces(
                      dg_mesh_velocity.get(j), dg_mesh, face_mesh_extents, i,
                      j == 0 ? Spectral::Parity::Odd : Spectral::Parity::Even)
                : DataVector(face_mesh_extents.product(), 0.0);
        CHECK_ITERABLE_CUSTOM_APPROX(
            to_data_vector(
                get<::Tags::MirrorView<fd_patch::Tags::FaceMeshVelocity,
                                       Kokkos::HostSpace>>(element_faces)
                    .get(j)),
            expected_mesh_velocity, custom_approx);
      }
      CHECK_ITERABLE_CUSTOM_APPROX(
          to_data_vector(
              get(get<::Tags::MirrorView<fd_patch::Tags::FaceDetInverseJacobian,
                                         Kokkos::HostSpace>>(element_faces))),
          evolution::dg::subcell::fd::project_to_faces(
              get(dg_det_inv_jacobian), dg_mesh, face_mesh_extents, i,
              Spectral::Parity::Even),
          custom_approx);
    }
  }

  // Each element uses its own map: give the first element the identity map,
  // so its geometry is the logical to grid geometry, and check that the other
  // elements are unchanged
  if (not affine.is_moving or number_of_elements < 2) {
    return;
  }
  const auto identity = evolution::patches::affine_grid_to_inertial(
      *domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
          domain::CoordinateMaps::Identity<3>{}),
      time, {}, logical_to_grid.corners);
  for (size_t d = 0; d < 3; ++d) {
    Kokkos::deep_copy(exec, Kokkos::subview(maps, d * number_of_elements),
                      identity);
  }
  PatchVariables<fd_patch::inertial_face_tags> mixed_faces{
      exec, faces.number_of_grid_points(), faces.number_of_elements()};
  PatchVariables<fd_patch::inertial_cell_tags> mixed_cells{
      exec, cells.number_of_grid_points(), cells.number_of_elements()};
  fd_patch::inertial_geometry_on_device(exec, make_not_null(&mixed_faces),
                                        make_not_null(&mixed_cells),
                                        logical_to_grid, maps);
  ElementMajorPatchVariables<fd_patch::inertial_face_tags, Kokkos::HostSpace>
      host_mixed_faces{Kokkos::DefaultHostExecutionSpace{},
                       faces.number_of_grid_points(),
                       faces.number_of_elements()};
  ElementMajorPatchVariables<fd_patch::inertial_cell_tags, Kokkos::HostSpace>
      host_mixed_cells{Kokkos::DefaultHostExecutionSpace{},
                       cells.number_of_grid_points(),
                       cells.number_of_elements()};
  ElementMajorPatchVariables<fd_patch::logical_to_grid_face_tags, Kokkos::HostSpace>
      host_grid_faces{Kokkos::DefaultHostExecutionSpace{},
                      faces.number_of_grid_points(), faces.number_of_elements()};
  ElementMajorPatchVariables<fd_patch::logical_to_grid_cell_tags, Kokkos::HostSpace>
      host_grid_cells{Kokkos::DefaultHostExecutionSpace{},
                      cells.number_of_grid_points(), cells.number_of_elements()};
  deep_copy(exec, make_not_null(&host_mixed_faces), mixed_faces);
  deep_copy(exec, make_not_null(&host_mixed_cells), mixed_cells);
  deep_copy(exec, make_not_null(&host_grid_faces), logical_to_grid.faces);
  deep_copy(exec, make_not_null(&host_grid_cells), logical_to_grid.cells);
  exec.fence();
  for (size_t e = 0; e < number_of_elements; ++e) {
    CAPTURE(e);
    const auto cell_det = to_data_vector(
        get(get<::Tags::MirrorView<fd_patch::Tags::CellDetInverseJacobian,
                                   Kokkos::HostSpace>>(
            host_mixed_cells.element(e))));
    if (e == 0) {
      CHECK(cell_det ==
            to_data_vector(
                get(get<::Tags::MirrorView<
                        fd_patch::Tags::LogicalToGridCellDetInverseJacobian,
                        Kokkos::HostSpace>>(host_grid_cells.element(e)))));
    } else {
      CHECK(cell_det ==
            to_data_vector(get(
                get<::Tags::MirrorView<fd_patch::Tags::CellDetInverseJacobian,
                                       Kokkos::HostSpace>>(
                    host_cells.element(e)))));
    }
    for (size_t d = 0; d < 3; ++d) {
      CAPTURE(d);
      const auto mixed = host_mixed_faces.element(d * number_of_elements + e);
      for (size_t j = 0; j < 3; ++j) {
        const auto mesh_velocity = to_data_vector(
            get<::Tags::MirrorView<fd_patch::Tags::FaceMeshVelocity,
                                   Kokkos::HostSpace>>(mixed)
                .get(j));
        const auto conormal =
            to_data_vector(get<::Tags::MirrorView<fd_patch::Tags::FaceConormal,
                                                  Kokkos::HostSpace>>(mixed)
                               .get(j));
        if (e == 0) {
          CHECK(mesh_velocity == DataVector(mesh_velocity.size(), 0.0));
          CHECK(conormal ==
                to_data_vector(
                    get<::Tags::MirrorView<
                        fd_patch::Tags::LogicalToGridFaceConormal,
                        Kokkos::HostSpace>>(
                        host_grid_faces.element(d * number_of_elements + e))
                        .get(j)));
        } else {
          const auto original = host_faces.element(d * number_of_elements + e);
          CHECK(mesh_velocity ==
                to_data_vector(
                    get<::Tags::MirrorView<fd_patch::Tags::FaceMeshVelocity,
                                           Kokkos::HostSpace>>(original)
                        .get(j)));
          CHECK(conormal ==
                to_data_vector(
                    get<::Tags::MirrorView<fd_patch::Tags::FaceConormal,
                                           Kokkos::HostSpace>>(original)
                        .get(j)));
        }
      }
    }
  }
}

// The grid to inertial map of the shells of the BNS domain creator: the
// transition region of a RotScaleTrans, which isn't affine
std::unique_ptr<GridToInertial> make_rot_scale_trans_transition() {
  using Map = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
  return domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
      Map{std::pair<std::string, std::string>{"ExpansionA", "ExpansionB"},
          "Rotation", "Translation", 0.5, 10.0, Map::BlockRegion::Transition});
}

// Compares `TimeDependentGeometry` with the host computation of
// `grmhd::GhValenciaDivClean::subcell::TimeDerivative` and the subcell and
// domain compute tags
void check_time_dependent_geometry(
    const std::vector<ElementMap<3, Frame::Grid>>& element_maps,
    const Mesh<3>& dg_mesh, const GridToInertial& grid_to_inertial,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time) {
  const Kokkos::DefaultExecutionSpace exec{};
  const size_t number_of_elements = element_maps.size();
  const auto logical_to_grid =
      fd_patch::logical_to_grid(exec, element_maps, dg_mesh);
  // The maps have no data outside of the `DeviceMap`
  domain::CoordinateMaps::DeviceMapData map_data{};
  const auto device_map = evolution::patches::device_grid_to_inertial(
      grid_to_inertial, time, functions_of_time, logical_to_grid.corners,
      make_not_null(&map_data));
  const Kokkos::View<domain::CoordinateMaps::DeviceMap<3>*> maps{
      "maps", number_of_elements};
  Kokkos::deep_copy(exec, maps, device_map);

  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
      dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
  const size_t number_of_cells = subcell_mesh.number_of_grid_points();
  PatchVariables<fd_patch::cell_geometry_tags> cells{exec, number_of_cells,
                                                     number_of_elements};
  PatchVariables<fd_patch::cell_mesh_velocity_tags> cell_mesh_velocity{
      exec, number_of_cells, number_of_elements};
  PatchVariables<fd_patch::inertial_face_tags> faces{
      exec, logical_to_grid.faces.number_of_grid_points(),
      3 * number_of_elements};
  fd_patch::TimeDependentGeometry geometry{exec, dg_mesh, number_of_elements};
  // Twice, to check that the buffers are reused
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    geometry.compute_cells(exec, make_not_null(&cells),
                           make_not_null(&cell_mesh_velocity), logical_to_grid,
                           maps);
    geometry.compute_faces(exec, make_not_null(&faces));
  }
  ElementMajorPatchVariables<fd_patch::cell_geometry_tags, Kokkos::HostSpace> host_cells{
      Kokkos::DefaultHostExecutionSpace{}, number_of_cells, number_of_elements};
  ElementMajorPatchVariables<fd_patch::cell_mesh_velocity_tags, Kokkos::HostSpace>
      host_cell_mesh_velocity{Kokkos::DefaultHostExecutionSpace{},
                              number_of_cells, number_of_elements};
  ElementMajorPatchVariables<fd_patch::inertial_face_tags, Kokkos::HostSpace> host_faces{
      Kokkos::DefaultHostExecutionSpace{}, faces.number_of_grid_points(),
      faces.number_of_elements()};
  deep_copy(exec, make_not_null(&host_cells), cells);
  deep_copy(exec, make_not_null(&host_cell_mesh_velocity), cell_mesh_velocity);
  deep_copy(exec, make_not_null(&host_faces), faces);
  exec.fence();

  const auto dg_logical_coords = logical_coordinates(dg_mesh);
  const auto cell_logical_coords = logical_coordinates(subcell_mesh);
  const Approx custom_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  for (size_t e = 0; e < number_of_elements; ++e) {
    CAPTURE(e);
    const auto& element_map = element_maps[e];
    // As the domain and subcell compute tags
    const auto inertial_geometry =
        [&](const tnsr::I<DataVector, 3, Frame::ElementLogical>& logical) {
          const auto grid_coords = element_map(logical);
          const auto grid_inv_jacobian = element_map.inv_jacobian(logical);
          const auto [inertial_coords, inertial_inv_jacobian, jacobian,
                      mesh_velocity] =
              grid_to_inertial.coords_frame_velocity_jacobians(
                  grid_coords, time, functions_of_time);
          InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>
              inv_jacobian{get<0>(logical).size(), 0.0};
          for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
              for (size_t k = 0; k < 3; ++k) {
                inv_jacobian.get(i, j) += grid_inv_jacobian.get(i, k) *
                                          inertial_inv_jacobian.get(k, j);
              }
            }
          }
          return std::tuple{inertial_coords, inv_jacobian, mesh_velocity};
        };
    const auto [cell_coords, cell_inv_jacobian, cell_velocity_unused] =
        inertial_geometry(cell_logical_coords);
    (void)cell_velocity_unused;
    const auto [dg_coords, dg_inv_jacobian, dg_mesh_velocity] =
        inertial_geometry(dg_logical_coords);

    Variables<fd_patch::cell_geometry_tags> element_cells{};
    set_data_ref_to_element(make_not_null(&element_cells), host_cells, e);
    CHECK_ITERABLE_CUSTOM_APPROX(
        (get<domain::Tags::Coordinates<3, Frame::Inertial>>(element_cells)),
        cell_coords, custom_approx);
    CHECK_ITERABLE_CUSTOM_APPROX(
        (get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                           Frame::Inertial>>(element_cells)),
        cell_inv_jacobian, custom_approx);
    CHECK_ITERABLE_CUSTOM_APPROX(
        (get<domain::Tags::DetInvJacobian<Frame::ElementLogical,
                                          Frame::Inertial>>(element_cells)),
        determinant(cell_inv_jacobian), custom_approx);

    // As `grmhd::GhValenciaDivClean::subcell::TimeDerivative`
    Variables<fd_patch::cell_mesh_velocity_tags> element_cell_mesh_velocity{};
    set_data_ref_to_element(make_not_null(&element_cell_mesh_velocity),
                            host_cell_mesh_velocity, e);
    std::optional<Scalar<DataVector>> div_mesh_velocity{};
    evolution::domain::Tags::DivMeshVelocityCompute<3>::function(
        make_not_null(&div_mesh_velocity), std::optional{dg_mesh_velocity},
        dg_mesh, dg_inv_jacobian, dg_coords);
    CHECK_ITERABLE_CUSTOM_APPROX(
        get(get<fd_patch::Tags::CellDivMeshVelocity>(
            element_cell_mesh_velocity)),
        evolution::dg::subcell::fd::project(get(div_mesh_velocity.value()),
                                            dg_mesh, subcell_mesh.extents(),
                                            Spectral::Parity::Even),
        custom_approx);
    for (size_t j = 0; j < 3; ++j) {
      CHECK_ITERABLE_CUSTOM_APPROX(
          get<fd_patch::Tags::CellMeshVelocity>(element_cell_mesh_velocity)
              .get(j),
          evolution::dg::subcell::fd::project(
              dg_mesh_velocity.get(j), dg_mesh, subcell_mesh.extents(),
              j == 0 ? Spectral::Parity::Odd : Spectral::Parity::Even),
          custom_approx);
    }

    // As `grmhd::GhValenciaDivClean::subcell::TimeDerivative` on the faces
    const auto dg_det_inv_jacobian = determinant(dg_inv_jacobian);
    for (size_t i = 0; i < 3; ++i) {
      CAPTURE(i);
      Index<3> face_mesh_extents = subcell_mesh.extents();
      face_mesh_extents[i] += 1;
      const auto element_faces = host_faces.element(i * number_of_elements + e);
      for (size_t j = 0; j < 3; ++j) {
        CAPTURE(j);
        CHECK_ITERABLE_CUSTOM_APPROX(
            to_data_vector(
                get<::Tags::MirrorView<fd_patch::Tags::FaceConormal,
                                       Kokkos::HostSpace>>(element_faces)
                    .get(j)),
            evolution::dg::subcell::fd::project_to_faces(
                dg_inv_jacobian.get(i, j), dg_mesh, face_mesh_extents, i,
                Spectral::Parity::Even),
            custom_approx);
        CHECK_ITERABLE_CUSTOM_APPROX(
            to_data_vector(
                get<::Tags::MirrorView<fd_patch::Tags::FaceMeshVelocity,
                                       Kokkos::HostSpace>>(element_faces)
                    .get(j)),
            evolution::dg::subcell::fd::project_to_faces(
                dg_mesh_velocity.get(j), dg_mesh, face_mesh_extents, i,
                Spectral::Parity::Even),
            custom_approx);
      }
      CHECK_ITERABLE_CUSTOM_APPROX(
          to_data_vector(
              get(get<::Tags::MirrorView<fd_patch::Tags::FaceDetInverseJacobian,
                                         Kokkos::HostSpace>>(element_faces))),
          evolution::dg::subcell::fd::project_to_faces(
              get(dg_det_inv_jacobian), dg_mesh, face_mesh_extents, i,
              Spectral::Parity::Even),
          custom_approx);
    }
  }
}

void test_geometry() {
  const Mesh<3> dg_mesh{5, Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  const double time = 0.7;
  for (const bool curved : {true, false}) {
    CAPTURE(curved);
    const auto element_maps = make_element_maps(curved);
    check_inertial_geometry(
        element_maps, dg_mesh,
        *domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
            domain::CoordinateMaps::Identity<3>{}),
        time, {}, curved);
    check_inertial_geometry(element_maps, dg_mesh, *make_grid_to_inertial(),
                            time, make_functions_of_time(time, true), curved);
    check_inertial_geometry(element_maps, dg_mesh, *make_rot_scale_trans(),
                            time, make_rot_scale_trans_functions_of_time(time),
                            curved);
    // Maps with and without a device version, affine and not
    check_time_dependent_geometry(element_maps, dg_mesh,
                                  *make_grid_to_inertial(), time,
                                  make_functions_of_time(time, true));
    check_time_dependent_geometry(element_maps, dg_mesh,
                                  *make_rot_scale_trans(), time,
                                  make_rot_scale_trans_functions_of_time(time));
    check_time_dependent_geometry(element_maps, dg_mesh,
                                  *make_rot_scale_trans_transition(), time,
                                  make_rot_scale_trans_functions_of_time(time));
    domain::CoordinateMaps::DeviceMapData map_data{};
    CHECK_FALSE(evolution::patches::device_grid_to_inertial(
                    *make_rot_scale_trans_transition(), time,
                    make_rot_scale_trans_functions_of_time(time),
                    fd_patch::logical_to_grid(Kokkos::DefaultExecutionSpace{},
                                              element_maps, dg_mesh)
                        .corners,
                    make_not_null(&map_data))
                    .is_affine());
  }
}

void test_non_affine_map() {
  const Kokkos::DefaultExecutionSpace exec{};
  const Mesh<3> dg_mesh{4, Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  const auto logical_to_grid =
      fd_patch::logical_to_grid(exec, make_element_maps(true), dg_mesh);
  const double time = 0.7;
  CHECK_THROWS_WITH(
      evolution::patches::affine_grid_to_inertial(
          *make_grid_to_inertial(), time, make_functions_of_time(time, false),
          logical_to_grid.corners),
      Catch::Matchers::ContainsSubstring(
          "FD patches only support affine grid to inertial maps"));
  // A map that isn't finite, e.g. because a function of time is NaN, isn't
  // taken as affine
  auto nan_functions_of_time = make_functions_of_time(time, true);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  nan_functions_of_time["Translation"] =
      std::make_unique<domain::FunctionsOfTime::PiecewisePolynomial<2>>(
          0.0,
          std::array<DataVector, 3>{
              {{nan, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}},
          time + 1.0);
  CHECK_THROWS_WITH(
      evolution::patches::affine_grid_to_inertial(*make_grid_to_inertial(),
                                                  time, nan_functions_of_time,
                                                  logical_to_grid.corners),
      Catch::Matchers::ContainsSubstring(
          "The grid to inertial map isn't finite at the grid origin"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Subcell.FdPatch.GeometryKokkos",
                  "[Evolution][Unit][Kokkos]") {
  test_geometry();
  test_non_affine_map();
}
