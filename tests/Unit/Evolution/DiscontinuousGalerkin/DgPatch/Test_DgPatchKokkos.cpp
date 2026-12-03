// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Creators/NonconformingSphericalShells.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Creators/RotatedBricks.hpp"
#include "Domain/Creators/TimeDependence/UniformTranslation.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Domain/Structure/OrientationMapHelpers.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/BoundaryData.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceExchangeKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/HostFaces.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/HostFaces.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingFacesKokkos.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/MortarHelpers.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/FilledCylinder.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/FilledCylinder.tpp"
#include "NumericalAlgorithms/LinearOperators/Filters/HollowCylinder.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/HollowCylinder.tpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Hypercube.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Hypercube.tpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Time/Slab.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using evolution::dg::dg_patch::DgPatchElements;
using evolution::patches::PatchTable;

// A boundary correction that is the difference of the data on both sides
struct DifferenceCorrection {
  using dg_package_field_tags = tmpl::list<::Tags::TempI<0, 3>>;
  static void dg_boundary_terms(
      const gsl::not_null<tnsr::I<DataVector, 3>*> correction,
      const tnsr::I<DataVector, 3>& interior,
      const tnsr::I<DataVector, 3>& exterior,
      const dg::Formulation /*formulation*/) {
    for (size_t i = 0; i < 3; ++i) {
      correction->get(i) = interior.get(i) - exterior.get(i);
    }
  }
};
using CorrectedTags = tmpl::list<::Tags::TempI<1, 3>>;
using HostFaces =
    evolution::dg::dg_patch::HostFaces<DifferenceCorrection, CorrectedTags>;

// The `RotatedBricks` domain with 8 blocks of different orientations and one
// element per block, periodic
domain::creators::RotatedBricks creator() {
  return domain::creators::RotatedBricks{{{0.0, 0.0, 0.0}},
                                         {{1.0, 1.0, 1.0}},
                                         {{2.0, 2.0, 2.0}},
                                         {{0, 0, 0}},
                                         {{{{4, 4}}, {{4, 4}}, {{4, 4}}}},
                                         {{true, true, true}},
                                         nullptr};
}

// All elements in DG patches, at most `max_elements_per_patch` per patch
PatchTable<3> table(const Domain<3>& domain,
                    const domain::creators::RotatedBricks& domain_creator,
                    const std::optional<size_t>& max_elements_per_patch) {
  return PatchTable<3>{
      domain.blocks(), domain_creator.initial_refinement_levels(),
      [&](const Element<3>& element) -> std::optional<PatchTable<3>::Kind> {
        return PatchTable<3>::Kind{
            .method = evolution::patches::Method::DiscontinuousGalerkin,
            .dg_mesh = domain::create_initial_mesh(
                domain_creator.initial_extents(), element,
                Spectral::Basis::Legendre, Spectral::Quadrature::GaussLobatto)};
      },
      max_elements_per_patch};
}

// Periodic values at the points of an element, different in each component
tnsr::I<DataVector, 3> values(const ElementMap<3, Frame::Grid>& element_map,
                              const Mesh<3>& mesh) {
  const auto coords = element_map(logical_coordinates(mesh));
  tnsr::I<DataVector, 3> result{};
  for (size_t i = 0; i < 3; ++i) {
    result.get(i) =
        sin(M_PI * coords.get(i) + 0.2 + 0.3 * static_cast<double>(i)) +
        0.1 * cos(M_PI * coords.get((i + 1) % 3));
  }
  return result;
}

// The values on the face in `direction`
tnsr::I<DataVector, 3> face_values(const tnsr::I<DataVector, 3>& volume_values,
                                   const Mesh<3>& mesh,
                                   const Direction<3>& direction) {
  const size_t number_of_face_points =
      mesh.slice_away(direction.dimension()).number_of_grid_points();
  tnsr::I<DataVector, 3> result{number_of_face_points};
  for (size_t f = 0; f < number_of_face_points; ++f) {
    const size_t i =
        dg::volume_point_on_face(mesh.extents(), direction.dimension(),
                                 direction.side() == Side::Upper, f);
    for (size_t c = 0; c < 3; ++c) {
      result.get(c)[f] = volume_values.get(c)[i];
    }
  }
  return result;
}

// With all elements in one patch, the exterior data that the device gathers
// on each face is the neighbor's data at the same points
void test_device_faces() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  const auto patch_table = table(domain, domain_creator, std::nullopt);
  REQUIRE(patch_table.number_of_patches() == 1);
  const Kokkos::DefaultExecutionSpace exec{};
  const DgPatchElements elements{
      exec, domain, patch_table, 0, domain_creator.initial_refinement_levels(),
      0.0,  {}};
  const Mesh<3>& mesh = elements.dg_mesh();
  const size_t number_of_elements = elements.number_of_elements();
  REQUIRE(number_of_elements == 8);
  CHECK(elements.face_directions().size() == 6);
  CHECK(elements.host_faces().empty());

  // The data on each face of each element
  std::vector<Kokkos::View<double***, Kokkos::LayoutLeft>> packaged{};
  std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>> sources{};
  std::vector<tnsr::I<DataVector, 3>> element_values{};
  element_values.reserve(number_of_elements);
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    element_values.push_back(values(elements.element_maps()[slot], mesh));
  }
  for (const Direction<3>& direction : elements.face_directions()) {
    const size_t number_of_face_points =
        mesh.slice_away(direction.dimension()).number_of_grid_points();
    const Kokkos::View<double***, Kokkos::LayoutLeft> face_data{
        "face data", number_of_face_points, 3, number_of_elements};
    const auto host_face_data = Kokkos::create_mirror_view(face_data);
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      const auto on_face = face_values(element_values[slot], mesh, direction);
      for (size_t f = 0; f < number_of_face_points; ++f) {
        for (size_t c = 0; c < 3; ++c) {
          host_face_data(f, c, slot) = on_face.get(c)[f];
        }
      }
    }
    Kokkos::deep_copy(face_data, host_face_data);
    packaged.push_back(face_data);
    sources.emplace_back(face_data);
  }
  for (size_t face = 0; face < elements.face_directions().size(); ++face) {
    CAPTURE(elements.face_directions()[face]);
    const Kokkos::View<double***, Kokkos::LayoutLeft> exterior{
        "exterior", packaged[face].extent(0), 3, number_of_elements};
    elements.gather_exterior(exec, exterior, sources, face);
    const auto host_exterior =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, exterior);
    const auto host_interior = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, packaged[face]);
    const auto on_device = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, elements.device_faces(face).on_device);
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      CHECK(on_device(slot));
      for (size_t f = 0; f < host_exterior.extent(0); ++f) {
        for (size_t c = 0; c < 3; ++c) {
          CHECK(host_exterior(f, c, slot) == approx(host_interior(f, c, slot)));
        }
      }
    }
  }
}

// With h refinement across the block boundaries (block 0 refined once), the
// faces between elements of different refinement exchange their data in
// messages on both sides, as `HostFaces` does: the fine side's mortar is its
// whole face, but the coarse side has several neighbors on its face. The
// other faces exchange their data in device memory, in a patch or between
// patches of the process.
void test_refined_neighbors() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  std::vector<std::array<size_t, 3>> refinement(8, {{0, 0, 0}});
  refinement[0] = {{1, 1, 1}};
  const auto level = [](const ElementId<3>& id) {
    return id.segment_id(0).refinement_level();
  };
  const Kokkos::DefaultExecutionSpace exec{};
  for (const std::optional<size_t> max_elements_per_patch :
       {std::optional<size_t>{}, std::optional<size_t>{1}}) {
    const PatchTable<3> patch_table{
        domain.blocks(), refinement,
        [&](const Element<3>& element) -> std::optional<PatchTable<3>::Kind> {
          return PatchTable<3>::Kind{
              .method = evolution::patches::Method::DiscontinuousGalerkin,
              .dg_mesh = domain::create_initial_mesh(
                  domain_creator.initial_extents(), element,
                  Spectral::Basis::Legendre,
                  Spectral::Quadrature::GaussLobatto)};
        },
        max_elements_per_patch};
    const std::vector<bool> local_patches(patch_table.number_of_patches(),
                                          true);
    size_t host_faces = 0;
    for (size_t patch = 0; patch < patch_table.number_of_patches(); ++patch) {
      const DgPatchElements elements{
          exec, domain, patch_table, patch, refinement, 0.0, {}, local_patches};
      const auto& ids = elements.element_ids();
      for (const auto& [slot, face] : elements.host_faces()) {
        const Direction<3>& direction = elements.face_directions()[face];
        const auto& neighbors =
            elements.elements()[slot].neighbors().at(direction);
        CHECK(level(*neighbors.begin()) != level(ids[slot]));
        ++host_faces;
      }
      for (const auto& exchanged : elements.exchanged_faces()) {
        CHECK(level(exchanged.neighbor) == level(ids[exchanged.slot]));
      }
      for (size_t face = 0; face < elements.face_directions().size(); ++face) {
        const auto on_device = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, elements.device_faces(face).on_device);
        const auto neighbor_slot = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, elements.device_faces(face).neighbor_slot);
        for (size_t slot = 0; slot < ids.size(); ++slot) {
          if (on_device(slot)) {
            CHECK(level(ids[static_cast<size_t>(neighbor_slot(slot))]) ==
                  level(ids[slot]));
          }
        }
      }
    }
    // The 8 fine elements have 3 faces each on other blocks, and the 3 blocks
    // next to block 0 in one dimension touch it on 2 faces (periodic)
    CHECK(host_faces == 8 * 3 + 3 * 2);
  }
}

// With one element per patch, all faces are processed on the host, and the
// neighbors' data that arrives is the data at the same points
void test_host_faces() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  const auto patch_table = table(domain, domain_creator, 1);
  const size_t number_of_patches = patch_table.number_of_patches();
  REQUIRE(number_of_patches == 8);
  const Kokkos::DefaultExecutionSpace exec{};
  std::vector<DgPatchElements> elements{};
  std::vector<HostFaces> host_faces{};
  std::vector<std::vector<HostFaces::PackagedData>> packaged{};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    elements.emplace_back(exec, domain, patch_table, patch,
                          domain_creator.initial_refinement_levels(), 0.0,
                          ::domain::FunctionsOfTimeMap{});
    const auto& patch_elements = elements.back();
    const Mesh<3>& mesh = patch_elements.dg_mesh();
    REQUIRE(patch_elements.host_faces().size() == 6);
    std::vector<std::pair<size_t, Direction<3>>> faces{};
    std::vector<HostFaces::PackagedData> patch_packaged{};
    const auto element_values = values(patch_elements.element_maps()[0], mesh);
    for (const auto& [slot, face] : patch_elements.host_faces()) {
      const Direction<3>& direction = patch_elements.face_directions()[face];
      faces.emplace_back(slot, direction);
      auto& data = patch_packaged.emplace_back(
          mesh.slice_away(direction.dimension()).number_of_grid_points());
      get<::Tags::TempI<0, 3>>(data) =
          face_values(element_values, mesh, direction);
    }
    host_faces.emplace_back(
        domain, patch_table, patch_elements.elements(), mesh, faces,
        domain_creator.initial_refinement_levels(),
        domain_creator.initial_extents(), Spectral::Quadrature::GaussLobatto);
    packaged.push_back(std::move(patch_packaged));
  }

  // The messages of all patches, routed to the patches of their receivers
  std::vector<HostFaces::Messages> received(number_of_patches);
  const TimeStepId next_time_step_id{true, 0, Time{Slab{0.0, 1.0}, {1, 2}}};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    for (auto& message :
         host_faces[patch].messages(packaged[patch], next_time_step_id, 2)) {
      CHECK_FALSE(message.receiver_is_dg);
      CHECK(message.data.validity_range == next_time_step_id);
      CHECK(message.data.integration_order == 2);
      CHECK(message.data.tci_status == 0);
      CHECK_FALSE(message.data.ghost_cell_data.has_value());
      CHECK(message.data.volume_mesh_ghost_cell_data ==
            elements[patch].dg_mesh());
      const size_t receiver_patch =
          patch_table.location(message.receiver)->patch;
      received[receiver_patch].emplace_back(message.receiver, message.sender,
                                            std::move(message.data));
    }
  }
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    CAPTURE(patch);
    CHECK(received[patch].size() == 6);
    CHECK(host_faces[patch].received_all(received[patch]));
    auto missing = received[patch];
    missing.pop_back();
    CHECK_FALSE(host_faces[patch].received_all(missing));
    // The right number of messages, but one neighbor's twice
    auto twice = missing;
    twice.push_back(missing.front());
    CHECK(host_faces[patch].received_all(twice));
    CHECK_THROWS_WITH(host_faces[patch].receive(std::move(twice)),
                      Catch::Matchers::ContainsSubstring("twice"));
    host_faces[patch].receive(std::move(received[patch]));
    std::vector<HostFaces::Corrections> corrections{};
    host_faces[patch].boundary_corrections(make_not_null(&corrections),
                                           packaged[patch],
                                           DifferenceCorrection{}, true);
    REQUIRE(corrections.size() == 6);
    for (const auto& face_corrections : corrections) {
      for (const auto& component : get<::Tags::TempI<1, 3>>(face_corrections)) {
        CHECK(max(abs(component)) < 1.0e-14);
      }
    }
    // The conforming faces get the neighbors' data at their points, which is
    // the data at the same points, and the corrections of the others only
    for (size_t f = 0; f < 6; ++f) {
      CHECK(host_faces[patch].corrections_from_exterior(f));
    }
    std::vector<HostFaces::PackagedData> exterior{};
    host_faces[patch].exterior_data(make_not_null(&exterior));
    REQUIRE(exterior.size() == 6);
    for (size_t f = 0; f < 6; ++f) {
      const auto& exterior_values = get<::Tags::TempI<0, 3>>(exterior[f]);
      const auto& interior_values =
          get<::Tags::TempI<0, 3>>(packaged[patch][f]);
      CHECK_ITERABLE_APPROX(exterior_values, interior_values);
      corrections[f].initialize(corrections[f].number_of_grid_points(), 7.0);
    }
    host_faces[patch].boundary_corrections(make_not_null(&corrections),
                                           packaged[patch],
                                           DifferenceCorrection{}, false);
    for (const auto& face_corrections : corrections) {
      for (const auto& component : get<::Tags::TempI<1, 3>>(face_corrections)) {
        CHECK(min(component) == 7.0);
      }
    }
  }
}

// With one element in an FD patch and one DG element per patch, the
// faces with the FD neighbor send it their ghost data with their packaged
// data, and keep the ghost data it sends for the caller. With all patches in
// the process, they exchange no messages with it.
void test_fd_neighbor_faces() {
  // A periodic brick of 2x2x2 elements in one block, so the FD neighbors are
  // aligned
  const domain::creators::Brick domain_creator{{{0.0, 0.0, 0.0}},
                                               {{2.0, 2.0, 2.0}},
                                               {{1, 1, 1}},
                                               {{4, 4, 4}},
                                               {{true, true, true}}};
  const auto domain = domain_creator.create_domain();
  const ElementId<3> fd_element{
      0, {{SegmentId{1, 0}, SegmentId{1, 0}, SegmentId{1, 0}}}};
  const PatchTable<3> patch_table{
      domain.blocks(), domain_creator.initial_refinement_levels(),
      [&](const Element<3>& element) -> std::optional<PatchTable<3>::Kind> {
        return PatchTable<3>::Kind{
            .method = element.id() == fd_element
                          ? evolution::patches::Method::FiniteDifference
                          : evolution::patches::Method::DiscontinuousGalerkin,
            .dg_mesh = domain::create_initial_mesh(
                domain_creator.initial_extents(), element,
                Spectral::Basis::Legendre, Spectral::Quadrature::GaussLobatto)};
      },
      1};
  const size_t number_of_patches = patch_table.number_of_patches();
  REQUIRE(number_of_patches == 8);
  const Kokkos::DefaultExecutionSpace exec{};
  const TimeStepId next_time_step_id{true, 0, Time{Slab{0.0, 1.0}, {1, 2}}};
  size_t number_of_fd_faces = 0;
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    if (patch_table.method(patch) !=
        evolution::patches::Method::DiscontinuousGalerkin) {
      continue;
    }
    CAPTURE(patch);
    const DgPatchElements elements{exec,
                                   domain,
                                   patch_table,
                                   patch,
                                   domain_creator.initial_refinement_levels(),
                                   0.0,
                                   ::domain::FunctionsOfTimeMap{}};
    const Mesh<3>& mesh = elements.dg_mesh();
    std::vector<std::pair<size_t, Direction<3>>> faces{};
    std::vector<HostFaces::PackagedData> packaged{};
    for (const auto& [slot, face] : elements.host_faces()) {
      const Direction<3>& direction = elements.face_directions()[face];
      faces.emplace_back(slot, direction);
      packaged.emplace_back(
          mesh.slice_away(direction.dimension()).number_of_grid_points(), 1.0);
    }
    const DataVector element_ghost_data{1.0, 2.0, 3.0};
    const std::vector<gsl::span<const double>> ghost_data{
        {element_ghost_data.data(), element_ghost_data.size()}};
    for (const bool all_in_process : {false, true}) {
      CAPTURE(all_in_process);
      HostFaces host_faces{
          domain,
          patch_table,
          elements.elements(),
          mesh,
          faces,
          domain_creator.initial_refinement_levels(),
          domain_creator.initial_extents(),
          Spectral::Quadrature::GaussLobatto,
          false,
          std::vector<bool>(number_of_patches, all_in_process)};
      std::vector<size_t> fd_faces{};
      for (size_t f = 0; f < faces.size(); ++f) {
        const auto& neighbors =
            elements.elements()[faces[f].first].neighbors().at(faces[f].second);
        const bool fd_neighbor = *neighbors.begin() == fd_element;
        CHECK(host_faces.neighbor_is_fd(f) == fd_neighbor);
        CHECK(host_faces.exchanged_on_device(f) ==
              (fd_neighbor and all_in_process));
        if (fd_neighbor) {
          fd_faces.push_back(f);
          CHECK(host_faces.corrections_from_exterior(f));
        }
      }
      number_of_fd_faces += fd_faces.size();
      // The messages to the FD neighbor hold the ghost data and the packaged
      // data, unless the data is exchanged in device memory
      const auto messages =
          host_faces.messages(packaged, next_time_step_id, 2, ghost_data);
      size_t messages_to_fd = 0;
      for (const auto& message : messages) {
        if (message.receiver == fd_element) {
          ++messages_to_fd;
          CHECK_FALSE(message.receiver_is_dg);
          CHECK(message.data.ghost_cell_data == element_ghost_data);
          CHECK(message.data.volume_mesh_ghost_cell_data == mesh);
          CHECK(message.data.boundary_correction_data.has_value());
        } else {
          CHECK_FALSE(message.data.ghost_cell_data.has_value());
        }
      }
      CHECK(messages_to_fd == (all_in_process ? 0 : fd_faces.size()));
      CHECK(messages.size() ==
            faces.size() - (all_in_process ? fd_faces.size() : 0));
      if (fd_faces.empty()) {
        continue;
      }
      if (not all_in_process) {
        CHECK_THROWS_WITH(
            host_faces.messages(packaged, next_time_step_id, 2),
            Catch::Matchers::ContainsSubstring("No ghost data for the FD"));
      }

      // The neighbors' messages: the FD neighbor's ghost cells (unless they
      // are exchanged in device memory) and the others' packaged data
      HostFaces::Messages received{};
      for (size_t f = 0; f < faces.size(); ++f) {
        const auto& [slot, direction] = faces[f];
        const ElementId<3>& receiver = elements.elements()[slot].id();
        const ElementId<3>& neighbor =
            *elements.elements()[slot].neighbors().at(direction).begin();
        evolution::dg::BoundaryData<3> data{};
        data.volume_mesh = mesh;
        data.volume_mesh_ghost_cell_data = mesh;
        data.validity_range = next_time_step_id;
        data.integration_order = 2;
        if (host_faces.neighbor_is_fd(f)) {
          if (all_in_process) {
            continue;
          }
          data.ghost_cell_data = DataVector{static_cast<double>(f), 5.0};
        } else {
          data.boundary_correction_mesh =
              mesh.slice_away(direction.dimension());
          data.boundary_correction_data =
              DataVector{3 * packaged[f].number_of_grid_points(), 1.0};
        }
        received.emplace_back(receiver, DirectionalId<3>{direction, neighbor},
                              std::move(data));
      }
      CHECK(host_faces.received_all(received));
      host_faces.receive(std::move(received));
      for (const size_t f : fd_faces) {
        if (not all_in_process) {
          CHECK(host_faces.neighbor_data(f) ==
                DataVector{static_cast<double>(f), 5.0});
        }
      }
      // The caller reconstructs the FD neighbors' data on the faces
      std::vector<HostFaces::PackagedData> exterior(faces.size());
      host_faces.exterior_data(make_not_null(&exterior));
      for (const size_t f : fd_faces) {
        CHECK(exterior[f].number_of_grid_points() == 0);
      }
      std::vector<HostFaces::Corrections> corrections{};
      CHECK_THROWS_WITH(
          host_faces.boundary_corrections(make_not_null(&corrections), packaged,
                                          DifferenceCorrection{}, true),
          Catch::Matchers::ContainsSubstring(
              "is interpolated or reconstructed by the caller"));
    }
  }
  CHECK(number_of_fd_faces > 0);
}

// The packaged data of the faces of the elements of a patch, scaled by
// `scale`, indexed by face point, component and element
std::vector<Kokkos::View<double***, Kokkos::LayoutLeft>> packaged_faces(
    const DgPatchElements& elements, const double scale) {
  const Mesh<3>& mesh = elements.dg_mesh();
  std::vector<Kokkos::View<double***, Kokkos::LayoutLeft>> result{};
  for (const Direction<3>& direction : elements.face_directions()) {
    const size_t number_of_face_points =
        mesh.slice_away(direction.dimension()).number_of_grid_points();
    const Kokkos::View<double***, Kokkos::LayoutLeft> face_data{
        "face data", number_of_face_points, 3, elements.number_of_elements()};
    const auto host_face_data = Kokkos::create_mirror_view(face_data);
    for (size_t slot = 0; slot < elements.number_of_elements(); ++slot) {
      const auto on_face = face_values(
          values(elements.element_maps()[slot], mesh), mesh, direction);
      for (size_t f = 0; f < number_of_face_points; ++f) {
        for (size_t c = 0; c < 3; ++c) {
          host_face_data(f, c, slot) = scale * on_face.get(c)[f];
        }
      }
    }
    Kokkos::deep_copy(face_data, host_face_data);
    result.push_back(face_data);
  }
  return result;
}

// With one element per patch and all patches in the process, all faces are
// exchanged in device memory, and each face gathers the neighbor's data at
// the same points from the outbox of the substep the notices name
void test_exchanged_faces() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  const auto patch_table = table(domain, domain_creator, 1);
  const size_t number_of_patches = patch_table.number_of_patches();
  REQUIRE(number_of_patches == 8);
  const Kokkos::DefaultExecutionSpace exec{};

  // Only the patch itself in the process: all faces on the host
  {
    std::vector<bool> local_patches(number_of_patches, false);
    local_patches[3] = true;
    const DgPatchElements elements{exec,
                                   domain,
                                   patch_table,
                                   3,
                                   domain_creator.initial_refinement_levels(),
                                   0.0,
                                   {},
                                   local_patches};
    CHECK(elements.host_faces().size() == 6);
    CHECK(elements.exchanged_faces().empty());
    const evolution::dg::dg_patch::DeviceFaceExchange exchange{
        exec, 3, elements, 3, {}, {}};
    CHECK(exchange.neighbor_patches().empty());
  }

  const std::vector<bool> local_patches(number_of_patches, true);
  std::vector<DgPatchElements> elements{};
  std::vector<evolution::dg::dg_patch::DeviceFaceExchange> exchanges{};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    elements.emplace_back(exec, domain, patch_table, patch,
                          domain_creator.initial_refinement_levels(), 0.0,
                          ::domain::FunctionsOfTimeMap{}, local_patches);
    CHECK(elements.back().host_faces().empty());
    REQUIRE(elements.back().exchanged_faces().size() == 6);
    // The faces' data is in the batches of the faces' directions
    std::vector<std::pair<size_t, size_t>> batches{};
    for (const auto& face : elements.back().exchanged_faces()) {
      CHECK_FALSE(face.projected);
      batches.emplace_back(face.face, face.slot);
    }
    exchanges.emplace_back(exec, patch, elements.back(), 3, batches, batches);
  }
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    // The neighbors are the patches whose elements are the faces' neighbors
    std::vector<size_t> expected_neighbors{};
    for (const auto& face : elements[patch].exchanged_faces()) {
      const size_t neighbor_patch = patch_table.location(face.neighbor)->patch;
      CHECK(face.neighbor_patch == neighbor_patch);
      if (not alg::found(expected_neighbors, neighbor_patch)) {
        expected_neighbors.push_back(neighbor_patch);
      }
    }
    alg::sort(expected_neighbors);
    CHECK(exchanges[patch].neighbor_patches() == expected_neighbors);
  }

  // Two substeps with different data, written into the two outboxes
  const std::array<double, 2> scales{{1.0, -2.0}};
  std::array<std::vector<std::vector<std::pair<size_t, size_t>>>, 2> notices{};
  std::array<
      std::vector<std::vector<Kokkos::View<double***, Kokkos::LayoutLeft>>>, 2>
      packaged{};
  for (size_t substep = 0; substep < 2; ++substep) {
    gsl::at(notices, substep).resize(number_of_patches);
    for (size_t patch = 0; patch < number_of_patches; ++patch) {
      gsl::at(packaged, substep)
          .push_back(packaged_faces(elements[patch], gsl::at(scales, substep)));
      std::vector<evolution::dg::dg_patch::DeviceFaceExchange::ConstView>
          sources{};
      for (const auto& face_data : gsl::at(packaged, substep).back()) {
        sources.emplace_back(face_data);
      }
      const size_t buffer = exchanges[patch].write(exec, sources);
      CHECK(buffer == substep);
      for (const size_t neighbor : exchanges[patch].neighbor_patches()) {
        gsl::at(notices, substep)[neighbor].emplace_back(patch, buffer);
      }
    }
    exec.fence();
  }
  // The data of both substeps is still in the outboxes
  for (size_t substep = 0; substep < 2; ++substep) {
    CAPTURE(substep);
    for (size_t patch = 0; patch < number_of_patches; ++patch) {
      CAPTURE(patch);
      const auto& patch_packaged = gsl::at(packaged, substep)[patch];
      for (size_t face = 0; face < 6; ++face) {
        CAPTURE(elements[patch].face_directions()[face]);
        const Kokkos::View<double***, Kokkos::LayoutLeft> exterior{
            "exterior", patch_packaged[face].extent(0), 3, 1};
        Kokkos::deep_copy(exterior, 7.0);
        exchanges[patch].gather(exec, exterior, face,
                                gsl::at(notices, substep)[patch]);
        const auto host_exterior =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, exterior);
        const auto host_interior = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, patch_packaged[face]);
        for (size_t f = 0; f < host_exterior.extent(0); ++f) {
          for (size_t c = 0; c < 3; ++c) {
            CHECK(host_exterior(f, c, 0) == approx(host_interior(f, c, 0)));
          }
        }
      }
    }
  }
}

// With one element per patch and 4 and 5 points per dimension in the lower
// and upper blocks in z, the faces between them are exchanged with the data of
// the side with fewer points projected onto the mortar, and each face gathers
// the neighbor's data that `HostFaces` would send: on the neighbor's mortar,
// oriented
void test_exchanged_projected_faces() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  const PatchTable<3> patch_table{
      domain.blocks(), domain_creator.initial_refinement_levels(),
      [&](const Element<3>& element) -> std::optional<PatchTable<3>::Kind> {
        return PatchTable<3>::Kind{
            .method = evolution::patches::Method::DiscontinuousGalerkin,
            .dg_mesh = Mesh<3>{element.id().block_id() < 4 ? 4_st : 5_st,
                               Spectral::Basis::Legendre,
                               Spectral::Quadrature::GaussLobatto}};
      },
      1};
  const size_t number_of_patches = patch_table.number_of_patches();
  REQUIRE(number_of_patches == 8);
  const Kokkos::DefaultExecutionSpace exec{};
  const std::vector<bool> local_patches(number_of_patches, true);
  std::vector<DgPatchElements> elements{};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    elements.emplace_back(exec, domain, patch_table, patch,
                          domain_creator.initial_refinement_levels(), 0.0,
                          ::domain::FunctionsOfTimeMap{}, local_patches);
    CHECK(elements.back().host_faces().empty());
    REQUIRE(elements.back().exchanged_faces().size() == 6);
  }
  using Data = Variables<tmpl::list<::Tags::TempI<0, 3>>>;
  // The data that the face `face` of the patch `patch` sends: on its mortar,
  // projected if it has fewer points
  const auto sent_data =
      [&](const size_t patch,
          const DgPatchElements::ExchangedFace& face) -> Data {
    const Mesh<3>& mesh = elements[patch].dg_mesh();
    const Direction<3>& direction =
        elements[patch].face_directions()[face.face];
    const auto on_face = face_values(
        values(elements[patch].element_maps()[0], mesh), mesh, direction);
    Data result{on_face.get(0).size()};
    get<::Tags::TempI<0, 3>>(result) = on_face;
    if (face.projected) {
      result = ::dg::project_to_mortar(result,
                                       mesh.slice_away(direction.dimension()),
                                       face.mortar_mesh, face.mortar_size);
    }
    return result;
  };

  // Each face's data in its own batch
  std::vector<evolution::dg::dg_patch::DeviceFaceExchange> exchanges{};
  std::vector<std::vector<Kokkos::View<double***, Kokkos::LayoutLeft>>> sources(
      number_of_patches);
  std::vector<std::vector<std::pair<size_t, size_t>>> notices(
      number_of_patches);
  size_t number_of_projected = 0;
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    std::vector<std::pair<size_t, size_t>> batches{};
    std::vector<evolution::dg::dg_patch::DeviceFaceExchange::ConstView>
        source_views{};
    const auto& faces = elements[patch].exchanged_faces();
    for (size_t k = 0; k < faces.size(); ++k) {
      batches.emplace_back(k, 0);
      number_of_projected += faces[k].projected ? 1 : 0;
      const Data data = sent_data(patch, faces[k]);
      CHECK(data.number_of_grid_points() ==
            faces[k].mortar_mesh.number_of_grid_points());
      const Kokkos::View<double***, Kokkos::LayoutLeft> source{
          "source", data.number_of_grid_points(), 3, 1};
      const auto host_source = Kokkos::create_mirror_view(source);
      for (size_t f = 0; f < data.number_of_grid_points(); ++f) {
        for (size_t c = 0; c < 3; ++c) {
          host_source(f, c, 0) = get<::Tags::TempI<0, 3>>(data).get(c)[f];
        }
      }
      Kokkos::deep_copy(source, host_source);
      sources[patch].push_back(source);
      source_views.emplace_back(source);
    }
    exchanges.emplace_back(exec, patch, elements[patch], 3, batches, batches);
    const size_t buffer = exchanges.back().write(exec, source_views);
    for (const size_t neighbor : exchanges.back().neighbor_patches()) {
      notices[neighbor].emplace_back(patch, buffer);
    }
  }
  exec.fence();
  // The faces between the lower and upper blocks in z, from both sides
  CHECK(number_of_projected == 8);

  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    CAPTURE(patch);
    const Element<3>& element = elements[patch].elements()[0];
    const auto& faces = elements[patch].exchanged_faces();
    for (size_t k = 0; k < faces.size(); ++k) {
      const auto& face = faces[k];
      CAPTURE(face.neighbor);
      CAPTURE(face.neighbor_direction);
      const size_t mortar_points = face.mortar_mesh.number_of_grid_points();
      const Kokkos::View<double***, Kokkos::LayoutLeft> exterior{
          "exterior", mortar_points, 3, 1};
      exchanges[patch].gather(exec, exterior, k, notices[patch]);
      const auto host_exterior =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, exterior);

      // The neighbor's face, its data and the orientation of the neighbor
      const size_t neighbor_patch = face.neighbor_patch;
      const auto& neighbor_faces = elements[neighbor_patch].exchanged_faces();
      const auto neighbor_face = std::ranges::find_if(
          neighbor_faces, [&](const DgPatchElements::ExchangedFace& other) {
            return other.neighbor == element.id() and
                   elements[neighbor_patch].face_directions()[other.face] ==
                       face.neighbor_direction;
          });
      REQUIRE(neighbor_face != neighbor_faces.end());
      CHECK_FALSE((face.projected and neighbor_face->projected));
      CHECK(neighbor_face->mortar_mesh.number_of_grid_points() ==
            mortar_points);
      const OrientationMap<3>& neighbor_orientation =
          elements[neighbor_patch]
              .elements()[0]
              .neighbors()
              .at(face.neighbor_direction)
              .orientation(element.id());
      const Data neighbor_data = sent_data(neighbor_patch, *neighbor_face);
      for (size_t c = 0; c < 3; ++c) {
        const DataVector expected = orient_variables_on_slice(
            get<::Tags::TempI<0, 3>>(neighbor_data).get(c),
            neighbor_face->mortar_mesh.extents(),
            face.neighbor_direction.dimension(), neighbor_orientation);
        for (size_t f = 0; f < mortar_points; ++f) {
          CHECK(host_exterior(f, c, 0) == approx(expected[f]));
        }
      }
    }
  }
}

// The geometry on the host of the elements of a translating brick is that on
// the device, and the translated grid
void test_host_geometry() {
  const std::array<double, 3> velocity{{0.3, -0.2, 0.5}};
  const domain::creators::Brick domain_creator{
      {{0.0, 0.0, 0.0}},
      {{1.0, 2.0, 1.0}},
      {{1, 0, 1}},
      {{4, 5, 3}},
      {{true, true, true}},
      {},
      std::make_unique<
          domain::creators::time_dependence::UniformTranslation<3>>(0.0,
                                                                    velocity)};
  const auto domain = domain_creator.create_domain();
  const auto functions_of_time = domain_creator.functions_of_time();
  const PatchTable<3> patch_table{
      domain.blocks(), domain_creator.initial_refinement_levels(),
      [&](const Element<3>& element) -> std::optional<PatchTable<3>::Kind> {
        return PatchTable<3>::Kind{
            .method = evolution::patches::Method::DiscontinuousGalerkin,
            .dg_mesh = domain::create_initial_mesh(
                domain_creator.initial_extents(), element,
                Spectral::Basis::Legendre, Spectral::Quadrature::GaussLobatto)};
      }};
  const double time = 0.7;
  const Kokkos::DefaultExecutionSpace exec{};
  const DgPatchElements elements{exec,
                                 domain,
                                 patch_table,
                                 0,
                                 domain_creator.initial_refinement_levels(),
                                 time,
                                 functions_of_time};
  REQUIRE(elements.number_of_elements() == 4);
  REQUIRE(elements.mesh_is_moving());
  using tags = domain::inertial_geometry_tags<3, true>;
  PatchVariables<tags, Kokkos::HostSpace> device_geometry{
      Kokkos::DefaultHostExecutionSpace{},
      elements.dg_mesh().number_of_grid_points(), 4};
  deep_copy(exec, make_not_null(&device_geometry),
            elements.geometry().inertial());
  exec.fence();
  for (size_t slot = 0; slot < 4; ++slot) {
    CAPTURE(slot);
    const auto host_geometry =
        elements.host_inertial_geometry(slot, time, functions_of_time);
    Variables<tags> on_device{};
    set_data_ref_to_element(make_not_null(&on_device), device_geometry, slot);
    const auto& coords =
        get<domain::Tags::Coordinates<3, Frame::Inertial>>(host_geometry);
    CHECK_ITERABLE_APPROX(
        coords,
        (get<domain::Tags::Coordinates<3, Frame::Inertial>>(on_device)));
    using inverse_jacobian_tag =
        domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                      Frame::Inertial>;
    CHECK_ITERABLE_APPROX(get<inverse_jacobian_tag>(host_geometry),
                          get<inverse_jacobian_tag>(on_device));
    const auto grid_coords =
        elements.element_maps()[slot](logical_coordinates(elements.dg_mesh()));
    for (size_t i = 0; i < 3; ++i) {
      CHECK_ITERABLE_APPROX(
          coords.get(i),
          DataVector(grid_coords.get(i) + gsl::at(velocity, i) * time));
    }
  }
}

// The data of chosen elements copied to and from host memory, and the faces
// processed on the host grouped by direction
void test_gather_and_scatter() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  // One element per patch, so all faces are processed on the host
  const auto patch_table = table(domain, domain_creator, 1);
  const Kokkos::DefaultExecutionSpace exec{};
  const DgPatchElements elements{
      exec, domain, patch_table, 0, domain_creator.initial_refinement_levels(),
      0.0,  {}};
  REQUIRE(elements.host_faces().size() == 6);
  for (size_t face = 0; face < elements.face_directions().size(); ++face) {
    const auto& in_direction = elements.host_faces_in_direction(face);
    REQUIRE(in_direction.host_faces.size() == 1);
    CHECK(elements.host_faces()[in_direction.host_faces[0]] ==
          std::pair<size_t, size_t>{0, face});
    CHECK(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                              in_direction.slots)(0) == 0);
  }

  // Gather elements 3 and 1 of 4, and scatter them back to 0 and 2
  const size_t points = 5;
  const size_t components = 3;
  const Kokkos::View<double***, Kokkos::LayoutLeft> source{"source", points,
                                                           components, 4};
  const auto host_source = Kokkos::create_mirror_view(source);
  for (size_t i = 0; i < points; ++i) {
    for (size_t c = 0; c < components; ++c) {
      for (size_t e = 0; e < 4; ++e) {
        host_source(i, c, e) = static_cast<double>(100 * e + 10 * c + i);
      }
    }
  }
  Kokkos::deep_copy(source, host_source);
  const Kokkos::View<size_t*> slots{"slots", 2};
  const auto host_slots = Kokkos::create_mirror_view(slots);
  host_slots(0) = 3;
  host_slots(1) = 1;
  Kokkos::deep_copy(slots, host_slots);
  const evolution::dg::dg_patch::HostBatchView gathered{"gathered", points,
                                                        components, 2};
  evolution::dg::dg_patch::gather_elements(exec, gathered, source, slots);
  exec.fence();
  for (size_t i = 0; i < points; ++i) {
    for (size_t c = 0; c < components; ++c) {
      CHECK(gathered(i, c, 0) == host_source(i, c, 3));
      CHECK(gathered(i, c, 1) == host_source(i, c, 1));
    }
  }
  host_slots(0) = 0;
  host_slots(1) = 2;
  Kokkos::deep_copy(slots, host_slots);
  evolution::dg::dg_patch::scatter_elements(exec, source, gathered, slots);
  Kokkos::deep_copy(host_source, source);
  for (size_t i = 0; i < points; ++i) {
    for (size_t c = 0; c < components; ++c) {
      CHECK(host_source(i, c, 0) == static_cast<double>(300 + 10 * c + i));
      CHECK(host_source(i, c, 1) == static_cast<double>(100 + 10 * c + i));
      CHECK(host_source(i, c, 2) == static_cast<double>(100 + 10 * c + i));
      CHECK(host_source(i, c, 3) == static_cast<double>(300 + 10 * c + i));
    }
  }
}

using FilterTags = tmpl::list<::Tags::TempScalar<0>, ::Tags::TempI<1, 3>>;

// The device filter of the elements in some slots (`apply_on_device`) on the
// pseudo-random values of 3 elements at `number_of_points` is the host filter
// (`apply_on_host`) of these elements, and leaves the others alone
template <typename ApplyOnDevice, typename ApplyOnHost>
void check_filtered(const size_t number_of_points,
                    const std::vector<size_t>& slots,
                    const ApplyOnDevice& apply_on_device,
                    const ApplyOnHost& apply_on_host) {
  constexpr size_t number_of_elements = 3;
  constexpr size_t number_of_components =
      Variables<FilterTags>::number_of_independent_components;
  const Kokkos::DefaultExecutionSpace exec{};
  std::vector<Variables<FilterTags>> host_values{};
  const Kokkos::View<double***, Kokkos::LayoutLeft> values{
      "values", number_of_points, number_of_components, number_of_elements};
  const auto host_view = Kokkos::create_mirror_view(values);
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    auto& element_values = host_values.emplace_back(number_of_points);
    const gsl::span<double> element_data{element_values.data(),
                                         element_values.size()};
    for (size_t i = 0; i < element_data.size(); ++i) {
      element_data[i] = std::sin(1.3 * static_cast<double>(i) +
                                 0.7 * static_cast<double>(slot));
      host_view(i % number_of_points, i / number_of_points, slot) =
          element_data[i];
    }
  }
  Kokkos::deep_copy(values, host_view);
  apply_on_device(exec, values);
  Kokkos::deep_copy(exec, host_view, values);
  exec.fence();
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    CAPTURE(slot);
    auto expected = host_values[slot];
    if (alg::found(slots, slot)) {
      apply_on_host(make_not_null(&expected));
    }
    const gsl::span<const double> expected_data{expected.data(),
                                                expected.size()};
    for (size_t i = 0; i < expected_data.size(); ++i) {
      CHECK(host_view(i % number_of_points, i / number_of_points, slot) ==
            approx(expected_data[i]));
    }
  }
}

// The device filter is the host filter in the volume and on each face
template <typename Filter>
void check_device_filter(const Filter& filter, const Mesh<3>& mesh) {
  CAPTURE(mesh);
  const auto face_directions = evolution::dg::dg_patch::face_directions(mesh);
  const std::vector<size_t> slots{0, 2};
  auto device_filter = evolution::dg::dg_patch::make_device_filter(
      filter, mesh, face_directions, slots, 3);
  CHECK(device_filter.filters_volume(false));
  CHECK(device_filter.filters_faces(false));
  check_filtered(
      mesh.number_of_grid_points(), slots,
      [&](const auto& exec, const auto& values) {
        device_filter.apply_in_volume(exec, values);
      },
      [&](const auto vars) {
        filter.apply_in_volume(vars, mesh, std::nullopt, std::nullopt);
      });
  for (size_t face = 0; face < face_directions.size(); ++face) {
    CAPTURE(face_directions[face]);
    const Mesh<2> face_mesh =
        mesh.on_interface(face_directions[face].dimension());
    check_filtered(
        face_mesh.number_of_grid_points(), slots,
        [&](const auto& exec, const auto& values) {
          device_filter.apply_on_face(exec, face, values);
        },
        [&](const auto vars) {
          filter.apply_on_boundary(vars, face_mesh, std::nullopt, std::nullopt);
        });
  }
  // All elements
  auto all_elements = evolution::dg::dg_patch::make_device_filter(
      filter, mesh, face_directions, {0, 1, 2}, 3);
  check_filtered(
      mesh.number_of_grid_points(), {0, 1, 2},
      [&](const auto& exec, const auto& values) {
        all_elements.apply_in_volume(exec, values);
      },
      [&](const auto vars) {
        filter.apply_in_volume(vars, mesh, std::nullopt, std::nullopt);
      });
}

void test_device_filters() {
  using Spectral::Basis;
  using Spectral::Quadrature;
  check_device_filter(
      Filters::Hypercube<3, FilterTags>{8, true, std::nullopt, true, true,
                                        std::nullopt, std::nullopt},
      Mesh<3>{{{5, 6, 4}}, Basis::Legendre, Quadrature::GaussLobatto});
  check_device_filter(
      Filters::HollowCylinder<FilterTags>{1, 6, 8, 4, true, std::nullopt, true,
                                          true, std::nullopt, std::nullopt},
      Mesh<3>{{{5, 7, 4}},
              {{Basis::Legendre, Basis::Fourier, Basis::Legendre}},
              {{Quadrature::GaussLobatto, Quadrature::Equiangular,
                Quadrature::GaussLobatto}}});
  check_device_filter(
      Filters::FilledCylinder<FilterTags>{1, 6, 8, true, std::nullopt, true,
                                          true, std::nullopt, std::nullopt},
      Mesh<3>{{{4, 13, 5}},
              {{Basis::ZernikeB2, Basis::ZernikeB2, Basis::Legendre}},
              {{Quadrature::GaussRadauUpper, Quadrature::Equiangular,
                Quadrature::GaussLobatto}}});
  // A filter that only acts at the end of a step, and not on faces
  const Filters::Hypercube<3, FilterTags> every_step{
      8, true, std::nullopt, false, false, 1, std::nullopt};
  const Mesh<3> mesh{4, Basis::Legendre, Quadrature::GaussLobatto};
  const auto device_filter = evolution::dg::dg_patch::make_device_filter(
      every_step, mesh, evolution::dg::dg_patch::face_directions(mesh), {1}, 3);
  CHECK(device_filter.filters_volume(true));
  CHECK_FALSE(device_filter.filters_volume(false));
  CHECK_FALSE(device_filter.filters_faces(true));
  CHECK(device_filter.slots() == std::vector<size_t>{1});
}

// The device projections to mortars and back are the host's
void test_mortar_projections() {
  using Spectral::Basis;
  using Spectral::Quadrature;
  using Values =
      Variables<tmpl::list<::Tags::TempScalar<0>, ::Tags::TempI<1, 3>>>;
  const auto check = [](const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh) {
    CAPTURE(face_mesh);
    CAPTURE(mortar_mesh);
    const auto mortar_size = make_array<2>(Spectral::SegmentSize::Full);
    auto [to_mortar, from_mortar] =
        evolution::dg::dg_patch::device_mortar_projections(
            face_mesh, mortar_mesh, mortar_size);
    const size_t face_points = face_mesh.number_of_grid_points();
    const size_t mortar_points = mortar_mesh.number_of_grid_points();
    const Kokkos::DefaultExecutionSpace exec{};
    for (const bool forward : {true, false}) {
      CAPTURE(forward);
      const size_t source_points = forward ? face_points : mortar_points;
      const size_t target_points = forward ? mortar_points : face_points;
      Values source{source_points};
      const gsl::span<double> source_data{source.data(), source.size()};
      for (size_t i = 0; i < source_data.size(); ++i) {
        source_data[i] = std::sin(0.7 * static_cast<double>(i));
      }
      const Values expected =
          forward ? ::dg::project_to_mortar(source, face_mesh, mortar_mesh,
                                            mortar_size)
                  : ::dg::project_from_mortar(source, face_mesh, mortar_mesh,
                                              mortar_size);
      const Kokkos::View<double***, Kokkos::LayoutLeft> device_source{
          "source", source_points, 4, 1};
      const Kokkos::View<double***, Kokkos::LayoutLeft> device_target{
          "target", target_points, 4, 1};
      const auto host_source = Kokkos::create_mirror_view(device_source);
      for (size_t i = 0; i < source_data.size(); ++i) {
        host_source(i % source_points, i / source_points, 0) = source_data[i];
      }
      Kokkos::deep_copy(device_source, host_source);
      (forward ? to_mortar : from_mortar)
          .apply(exec, device_target, device_source);
      const auto host_target = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, device_target);
      const gsl::span<const double> expected_data{expected.data(),
                                                  expected.size()};
      for (size_t i = 0; i < expected_data.size(); ++i) {
        CHECK(host_target(i % target_points, i / target_points, 0) ==
              approx(expected_data[i]));
      }
    }
  };
  check(Mesh<2>{{{4, 5}}, Basis::Legendre, Quadrature::GaussLobatto},
        Mesh<2>{{{6, 5}}, Basis::Legendre, Quadrature::GaussLobatto});
  check(Mesh<2>{{{13, 7}},
                {{Basis::Fourier, Basis::Legendre}},
                {{Quadrature::Equiangular, Quadrature::GaussLobatto}}},
        Mesh<2>{{{15, 7}},
                {{Basis::Fourier, Basis::Legendre}},
                {{Quadrature::Equiangular, Quadrature::GaussLobatto}}});
}
// The device interpolation of the neighbors' data of faces gives the matrix
// times each component, into the faces' slots of their direction: two faces
// in direction 1 (in slots 2 and 0) and one in direction 0, from neighbors with
// the `columns` points, e.g. more than fit in one tile of the matrix products
// (see `apply_matrix_products`), as do the face points and components. The
// last face's matrix has rows for only half of the face points (the others are
// left alone).
void test_interpolated_faces(const size_t number_of_components,
                             const size_t number_of_face_points,
                             const std::array<size_t, 3>& columns_of_faces) {
  CAPTURE(number_of_components);
  CAPTURE(number_of_face_points);
  const Kokkos::DefaultExecutionSpace exec{};
  constexpr size_t number_of_directions = 2;
  constexpr size_t number_of_slots = 3;
  std::vector<evolution::dg::dg_patch::DeviceInterpolatedFaces::Face> faces{};
  for (const auto& [direction, slot, columns] :
       std::array{std::array<size_t, 3>{1, 2, columns_of_faces[0]},
                  std::array<size_t, 3>{0, 1, columns_of_faces[1]},
                  std::array<size_t, 3>{1, 0, columns_of_faces[2]}}) {
    const size_t rows =
        slot == 0 ? number_of_face_points / 2 : number_of_face_points;
    Matrix matrix(rows, columns);
    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = 0; j < columns; ++j) {
        matrix(i, j) = 0.1 * static_cast<double>(i + 1) -
                       0.03 * static_cast<double>(j * j) +
                       0.01 * static_cast<double>(slot);
      }
    }
    faces.push_back({.direction = direction, .slot = slot, .matrix = matrix});
  }
  const evolution::dg::dg_patch::DeviceInterpolatedFaces interpolated{
      exec, faces, number_of_directions, number_of_components};
  CHECK(interpolated.size() == 3);
  for (size_t f = 0; f < faces.size(); ++f) {
    const auto data = interpolated.neighbor_data(f);
    REQUIRE(data.size() == faces[f].matrix.columns() * number_of_components);
    for (size_t k = 0; k < data.size(); ++k) {
      data[k] = std::sin(static_cast<double>(k + 7 * f));
    }
  }
  interpolated.copy_to_device(exec);
  for (size_t direction = 0; direction < number_of_directions; ++direction) {
    CAPTURE(direction);
    const Kokkos::View<double***, Kokkos::LayoutLeft> exterior{
        "exterior", number_of_face_points, number_of_components,
        number_of_slots};
    Kokkos::deep_copy(exec, exterior, -1.0);
    interpolated.apply(exec, direction, exterior);
    const auto host_exterior =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, exterior);
    for (size_t slot = 0; slot < number_of_slots; ++slot) {
      const auto face = alg::find_if(faces, [&](const auto& candidate) {
        return candidate.direction == direction and candidate.slot == slot;
      });
      for (size_t c = 0; c < number_of_components; ++c) {
        for (size_t i = 0; i < number_of_face_points; ++i) {
          if (face == faces.end() or i >= face->matrix.rows()) {
            CHECK(host_exterior(i, c, slot) == -1.0);
            continue;
          }
          const size_t f = static_cast<size_t>(face - faces.begin());
          const auto data = interpolated.neighbor_data(f);
          const size_t columns = face->matrix.columns();
          double expected = 0.0;
          for (size_t j = 0; j < columns; ++j) {
            expected += face->matrix(i, j) * data[j + c * columns];
          }
          CHECK(host_exterior(i, c, slot) == approx(expected));
        }
      }
    }
  }
}

// Across the non-conforming interface of wedges (in two patches) and a
// spherical shell, the data exchanged in device memory gives the exterior data
// that the messages give: the wedges interpolate the shell's data to their
// points, and the shell averages the wedges' data interpolated to its points
void test_nonconforming_faces() {
  using NonconformingFaces = evolution::dg::dg_patch::DeviceNonconformingFaces;
  const domain::creators::NonconformingSphericalShells domain_creator{
      1.0,
      2.0,
      4.0,
      domain::creators::NonconformingSphericalShells::Excision{},
      std::array{1_st, 0_st},
      0_st,
      std::array{4_st, 3_st},
      std::array{5_st, 4_st}};
  const auto domain = domain_creator.create_domain();
  const auto initial_extents = domain_creator.initial_extents();
  const auto initial_refinement_levels =
      domain_creator.initial_refinement_levels();
  const PatchTable<3> patch_table{
      domain.blocks(), initial_refinement_levels,
      [&](const Element<3>& element) -> std::optional<PatchTable<3>::Kind> {
        return PatchTable<3>::Kind{
            .method = evolution::patches::Method::DiscontinuousGalerkin,
            .dg_mesh = domain::create_initial_mesh(
                initial_extents, domain.blocks()[element.id().block_id()],
                element.id(), Spectral::Basis::Legendre,
                Spectral::Quadrature::GaussLobatto)};
      },
      12};
  const size_t number_of_patches = patch_table.number_of_patches();
  // The 24 wedges in two patches and the shell
  REQUIRE(number_of_patches == 3);
  const std::vector<bool> local_patches(number_of_patches, true);
  const Kokkos::DefaultExecutionSpace exec{};
  std::vector<DgPatchElements> elements{};
  // For each patch: the non-conforming faces (slot and face direction index),
  // their data through messages and in device memory, and the packaged data
  // on all faces (on the host and the device)
  std::vector<std::vector<std::pair<size_t, size_t>>> faces(number_of_patches);
  std::vector<HostFaces> host_faces{};
  std::vector<HostFaces> device_faces{};
  std::vector<std::vector<HostFaces::PackagedData>> packaged(number_of_patches);
  std::vector<std::vector<Kokkos::View<double***, Kokkos::LayoutLeft>>> batches(
      number_of_patches);
  size_t number_of_averaging_faces = 0;
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    const auto& patch_elements = elements.emplace_back(
        exec, domain, patch_table, patch, initial_refinement_levels, 0.0,
        ::domain::FunctionsOfTimeMap{});
    const Mesh<3>& mesh = patch_elements.dg_mesh();
    const auto& face_directions = patch_elements.face_directions();
    std::vector<tnsr::I<DataVector, 3>> element_values{};
    element_values.reserve(patch_elements.number_of_elements());
    for (size_t slot = 0; slot < patch_elements.number_of_elements(); ++slot) {
      element_values.push_back(
          values(patch_elements.element_maps()[slot], mesh));
    }
    for (const Direction<3>& direction : face_directions) {
      const size_t number_of_face_points =
          mesh.slice_away(direction.dimension()).number_of_grid_points();
      auto& batch =
          batches[patch].emplace_back("face data", number_of_face_points, 3,
                                      patch_elements.number_of_elements());
      const auto host_batch = Kokkos::create_mirror_view(batch);
      for (size_t slot = 0; slot < element_values.size(); ++slot) {
        const auto on_face = face_values(element_values[slot], mesh, direction);
        for (size_t f = 0; f < number_of_face_points; ++f) {
          for (size_t c = 0; c < 3; ++c) {
            host_batch(f, c, slot) = on_face.get(c)[f];
          }
        }
      }
      Kokkos::deep_copy(batch, host_batch);
    }
    std::vector<std::pair<size_t, Direction<3>>> face_list{};
    for (const auto& [slot, face] : patch_elements.host_faces()) {
      const Direction<3>& direction = face_directions[face];
      const auto& neighbors =
          patch_elements.elements()[slot].neighbors().at(direction);
      if (neighbors.are_conforming()) {
        continue;
      }
      faces[patch].emplace_back(slot, face);
      face_list.emplace_back(slot, direction);
      auto& data = packaged[patch].emplace_back(
          mesh.slice_away(direction.dimension()).number_of_grid_points());
      get<::Tags::TempI<0, 3>>(data) =
          face_values(element_values[slot], mesh, direction);
      number_of_averaging_faces += neighbors.size() > 1 ? 1 : 0;
    }
    CHECK_FALSE(faces[patch].empty());
    host_faces.emplace_back(domain, patch_table, patch_elements.elements(),
                            mesh, face_list, initial_refinement_levels,
                            initial_extents, Spectral::Quadrature::GaussLobatto,
                            true);
    device_faces.emplace_back(
        domain, patch_table, patch_elements.elements(), mesh, face_list,
        initial_refinement_levels, initial_extents,
        Spectral::Quadrature::GaussLobatto, true, local_patches);
    // Unless all faces of the interface are in the process, or without
    // interpolating on the device, the faces exchange messages
    for (const auto& [interpolate_on_device, patch_local_patches] :
         {std::pair{true, std::vector<bool>{true, false, true}},
          std::pair{false, local_patches}}) {
      const HostFaces partial_faces{domain,
                                    patch_table,
                                    patch_elements.elements(),
                                    mesh,
                                    face_list,
                                    initial_refinement_levels,
                                    initial_extents,
                                    Spectral::Quadrature::GaussLobatto,
                                    interpolate_on_device,
                                    patch_local_patches};
      for (size_t f = 0; f < partial_faces.size(); ++f) {
        CHECK_FALSE(partial_faces.exchanged_on_device(f));
      }
    }
  }
  CHECK(number_of_averaging_faces == 1);

  // Through messages, routed to the patches of their receivers
  std::vector<HostFaces::Messages> received(number_of_patches);
  const TimeStepId next_time_step_id{true, 0, Time{Slab{0.0, 1.0}, {1, 2}}};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    CHECK(device_faces[patch]
              .messages(packaged[patch], next_time_step_id, 2)
              .empty());
    CHECK(device_faces[patch].received_all({}));
    for (auto& message :
         host_faces[patch].messages(packaged[patch], next_time_step_id, 2)) {
      received[patch_table.location(message.receiver)->patch].emplace_back(
          message.receiver, message.sender, std::move(message.data));
    }
  }
  // The exterior data of each face, by patch and face
  std::vector<std::vector<DataVector>> expected(number_of_patches);
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    CAPTURE(patch);
    HostFaces& patch_faces = host_faces[patch];
    REQUIRE(patch_faces.received_all(received[patch]));
    // The faces exchanged in device memory expect no messages
    if (patch == 0) {
      auto messages = received[patch];
      CHECK_THROWS_WITH(device_faces[patch].receive(std::move(messages)),
                        Catch::Matchers::ContainsSubstring(
                            "instead of one from each of 0 neighbors"));
    }
    patch_faces.receive(std::move(received[patch]));
    std::vector<HostFaces::PackagedData> exterior{};
    patch_faces.exterior_data(make_not_null(&exterior));
    for (size_t f = 0; f < patch_faces.size(); ++f) {
      CHECK(device_faces[patch].exchanged_on_device(f));
      CHECK_FALSE(patch_faces.exchanged_on_device(f));
      CHECK(patch_faces.averages_neighbors(f) !=
            patch_faces.interpolated_on_device(f));
      if (patch_faces.averages_neighbors(f)) {
        DataVector& face_expected =
            expected[patch].emplace_back(exterior[f].size());
        std::copy_n(exterior[f].data(), exterior[f].size(),
                    face_expected.begin());
        continue;
      }
      // The matrix times each component of the neighbor's data
      const Matrix& matrix = patch_faces.interpolation_matrix(f);
      const DataVector& data = patch_faces.neighbor_data(f);
      DataVector& face_expected =
          expected[patch].emplace_back(matrix.rows() * 3, 0.0);
      for (size_t c = 0; c < 3; ++c) {
        for (size_t i = 0; i < matrix.rows(); ++i) {
          for (size_t j = 0; j < matrix.columns(); ++j) {
            face_expected[i + c * matrix.rows()] +=
                matrix(i, j) * data[j + c * matrix.columns()];
          }
        }
      }
    }
  }

  // In device memory, in the second buffer (the first is garbage)
  std::vector<evolution::dg::dg_patch::DeviceInterpolatedFaces> interpolated(
      number_of_patches);
  std::vector<NonconformingFaces> nonconforming(number_of_patches);
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    const HostFaces& patch_faces = device_faces[patch];
    const auto& patch_elements = elements[patch];
    std::vector<evolution::dg::dg_patch::DeviceInterpolatedFaces::Face>
        interpolated_faces{};
    std::vector<NonconformingFaces::InterpolatingFace> interpolating{};
    std::vector<NonconformingFaces::AveragingFace> averaging{};
    for (size_t f = 0; f < patch_faces.size(); ++f) {
      const auto [slot, face] = faces[patch][f];
      const Element<3>& element = patch_elements.elements()[slot];
      const Direction<3>& direction = patch_elements.face_directions()[face];
      const auto& neighbors = element.neighbors().at(direction);
      const auto neighbor_face = [&](const ElementId<3>& neighbor) {
        return std::pair{patch_table.location(neighbor)->patch,
                         DirectionalId<3>{neighbors.orientation(neighbor)(
                                              direction.opposite()),
                                          neighbor}};
      };
      if (patch_faces.averages_neighbors(f)) {
        auto& averaging_face =
            averaging.emplace_back(NonconformingFaces::AveragingFace{
                .face = face,
                .slot = slot,
                .id = DirectionalId<3>{direction, element.id()},
                .neighbors = {}});
        for (const auto& neighbor : neighbors) {
          averaging_face.neighbors.push_back(neighbor_face(neighbor));
        }
        continue;
      }
      const auto [neighbor_patch, neighbor_id] =
          neighbor_face(*neighbors.begin());
      interpolating.push_back(NonconformingFaces::InterpolatingFace{
          .face = face,
          .slot = slot,
          .id = DirectionalId<3>{direction, element.id()},
          .neighbor_patch = neighbor_patch,
          .neighbor = neighbor_id,
          .interpolated = interpolated_faces.size(),
          .to_neighbor = patch_faces.matrix_to_neighbor(f),
          .neighbor_points = patch_faces.neighbor_points(f)});
      interpolated_faces.push_back(
          {.direction = face,
           .slot = slot,
           .matrix = patch_faces.interpolation_matrix(f)});
    }
    if (not interpolated_faces.empty()) {
      interpolated[patch] = evolution::dg::dg_patch::DeviceInterpolatedFaces{
          exec, interpolated_faces, patch_elements.face_directions().size(), 3};
    }
    std::vector<size_t> face_points{};
    for (const auto& batch : batches[patch]) {
      face_points.push_back(batch.extent(0));
    }
    nonconforming[patch] = NonconformingFaces{exec,
                                              patch,
                                              face_points,
                                              3,
                                              std::move(interpolating),
                                              std::move(averaging),
                                              interpolated[patch]};
    CHECK_FALSE(nonconforming[patch].empty());
    CHECK(nonconforming[patch].neighbor_patches() ==
          (patch == 2 ? std::vector<size_t>{0, 1} : std::vector<size_t>{2}));
  }
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    std::vector<NonconformingFaces::ConstView> sources{};
    for (const auto& batch : batches[patch]) {
      sources.emplace_back(batch);
    }
    Kokkos::deep_copy(
        exec,
        evolution::patches::published_device_outbox(patch, "dg_nonconforming")
            .buffers[0],
        1.0e10);
    nonconforming[patch].write(exec, sources, 1);
  }
  exec.fence();
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    CAPTURE(patch);
    CHECK_THROWS_WITH(nonconforming[patch].read(exec, {}),
                      Catch::Matchers::ContainsSubstring("Got no notice"));
    std::vector<std::pair<size_t, size_t>> notices{};
    for (const size_t neighbor_patch :
         nonconforming[patch].neighbor_patches()) {
      notices.emplace_back(neighbor_patch, 1);
    }
    interpolated[patch].copy_to_device(exec);
    nonconforming[patch].read(exec, notices);
    const auto& patch_elements = elements[patch];
    for (size_t face = 0; face < batches[patch].size(); ++face) {
      const Kokkos::View<double***, Kokkos::LayoutLeft> exterior{
          "exterior", batches[patch][face].extent(0), 3,
          patch_elements.number_of_elements()};
      Kokkos::deep_copy(exec, exterior, -1.0);
      interpolated[patch].apply(exec, face, exterior);
      nonconforming[patch].apply(exec, face, exterior);
      const auto host_exterior =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, exterior);
      for (size_t f = 0; f < faces[patch].size(); ++f) {
        if (faces[patch][f].second != face) {
          continue;
        }
        const size_t slot = faces[patch][f].first;
        const DataVector& face_expected = expected[patch][f];
        REQUIRE(face_expected.size() == host_exterior.extent(0) * 3);
        for (size_t c = 0; c < 3; ++c) {
          for (size_t i = 0; i < host_exterior.extent(0); ++i) {
            CHECK(host_exterior(i, c, slot) ==
                  approx(face_expected[i + c * host_exterior.extent(0)]));
          }
        }
      }
    }
  }
}

}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.DgPatch.Faces", "[Unit][Evolution][Kokkos]") {
  test_device_faces();
  test_refined_neighbors();
  test_host_faces();
  test_fd_neighbor_faces();
  test_exchanged_faces();
  test_exchanged_projected_faces();
  test_host_geometry();
  test_gather_and_scatter();
  test_device_filters();
  test_mortar_projections();
  test_interpolated_faces(3, 4, {{5, 3, 6}});
  test_interpolated_faces(40, 70, {{45, 3, 97}});
  test_nonconforming_faces();
}
