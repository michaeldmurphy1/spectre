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
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingAndFdFaces.hpp"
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
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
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

using evolution::dg::dg_patch::NonconformingAndFdFaces;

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
      [&](const Element<3>& element) -> PatchTable<3>::Kind {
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
void test_gathered_faces() {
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
  CHECK(elements.nonconforming_and_fd_faces().empty());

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
    const auto is_gathered = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, elements.gathered_faces(face).is_gathered);
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      CHECK(is_gathered(slot));
      for (size_t f = 0; f < host_exterior.extent(0); ++f) {
        for (size_t c = 0; c < 3; ++c) {
          CHECK(host_exterior(f, c, slot) == approx(host_interior(f, c, slot)));
        }
      }
    }
  }
}

// With h refinement across the block boundaries (block 0 refined once), the
// faces between elements of different refinement exchange their data on their
// mortars in device memory, as the other faces do: the fine side's mortar is
// its whole face, but the coarse side has a mortar with each of its four
// neighbors on its face, onto which it projects its data.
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
        [&](const Element<3>& element) -> PatchTable<3>::Kind {
          return PatchTable<3>::Kind{
              .method = evolution::patches::Method::DiscontinuousGalerkin,
              .dg_mesh = domain::create_initial_mesh(
                  domain_creator.initial_extents(), element,
                  Spectral::Basis::Legendre,
                  Spectral::Quadrature::GaussLobatto)};
        },
        max_elements_per_patch};
    size_t fine_mortars = 0;
    size_t coarse_mortars = 0;
    for (size_t patch = 0; patch < patch_table.number_of_patches(); ++patch) {
      const DgPatchElements elements{exec,       domain, patch_table, patch,
                                     refinement, 0.0,    {}};
      const auto& ids = elements.element_ids();
      CHECK(elements.nonconforming_and_fd_faces().empty());
      const auto full = [](const auto& mortar_size) {
        return alg::all_of(mortar_size, [](const auto segment) {
          return segment == Spectral::SegmentSize::Full;
        });
      };
      for (const auto& exchanged : elements.exchanged_faces()) {
        CAPTURE(ids[exchanged.slot]);
        CAPTURE(exchanged.neighbor);
        const size_t own_level = level(ids[exchanged.slot]);
        const size_t neighbor_level = level(exchanged.neighbor);
        if (own_level > neighbor_level) {
          ++fine_mortars;
          CHECK(exchanged.number_of_mortars == 1);
          CHECK(exchanged.neighbor_has_mortars);
          CHECK(full(exchanged.mortar_size));
          CHECK_FALSE(exchanged.projected);
        } else if (own_level < neighbor_level) {
          ++coarse_mortars;
          CHECK(exchanged.number_of_mortars == 4);
          CHECK_FALSE(exchanged.neighbor_has_mortars);
          CHECK_FALSE(full(exchanged.mortar_size));
          CHECK(exchanged.projected);
        } else {
          CHECK(exchanged.number_of_mortars == 1);
          CHECK_FALSE(exchanged.neighbor_has_mortars);
          CHECK(exchanged.neighbor_patch != patch);
        }
      }
      for (size_t face = 0; face < elements.face_directions().size(); ++face) {
        const auto is_gathered = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, elements.gathered_faces(face).is_gathered);
        const auto neighbor_slot = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, elements.gathered_faces(face).neighbor_slot);
        for (size_t slot = 0; slot < ids.size(); ++slot) {
          if (is_gathered(slot)) {
            CHECK(level(ids[static_cast<size_t>(neighbor_slot(slot))]) ==
                  level(ids[slot]));
          }
        }
      }
    }
    // The 8 fine elements have 3 faces each on other blocks, and the 3 blocks
    // next to block 0 in one dimension touch it on 2 faces (periodic), each
    // with 4 mortars
    CHECK(fine_mortars == 8_st * 3);
    CHECK(coarse_mortars == 3_st * 2 * 4);
  }
}

// With one element in an FD patch and one DG element per patch, the faces
// with the FD neighbor are the only faces with FD or non-conforming neighbors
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
      [&](const Element<3>& element) -> PatchTable<3>::Kind {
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
    std::vector<std::pair<size_t, Direction<3>>> faces{};
    for (const auto& [slot, face] : elements.nonconforming_and_fd_faces()) {
      const Direction<3>& direction = elements.face_directions()[face];
      const auto& neighbors =
          elements.elements()[slot].neighbors().at(direction);
      CHECK(*neighbors.begin() == fd_element);
      faces.emplace_back(slot, direction);
    }
    const NonconformingAndFdFaces nonconforming_and_fd_faces{
        domain,
        patch_table,
        elements.elements(),
        std::vector<Mesh<3>>(elements.elements().size(), elements.dg_mesh()),
        faces,
        domain_creator.initial_refinement_levels(),
        domain_creator.initial_extents(),
        Spectral::Quadrature::GaussLobatto};
    REQUIRE(nonconforming_and_fd_faces.size() == faces.size());
    for (size_t f = 0; f < faces.size(); ++f) {
      CHECK(nonconforming_and_fd_faces.neighbor_is_fd(f));
      CHECK_FALSE(nonconforming_and_fd_faces.interpolates_neighbor(f));
      CHECK_FALSE(nonconforming_and_fd_faces.averages_neighbors(f));
    }
    number_of_fd_faces += faces.size();
  }
  // The FD element's 6 faces (two in each dimension, periodic)
  CHECK(number_of_fd_faces == 6);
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

// With one element per patch, all faces are exchanged in device memory, and
// each face gathers the neighbor's data at the same points from the outbox of
// the substep the notices name
void test_exchanged_faces() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  const auto patch_table = table(domain, domain_creator, 1);
  const size_t number_of_patches = patch_table.number_of_patches();
  REQUIRE(number_of_patches == 8);
  const Kokkos::DefaultExecutionSpace exec{};

  std::vector<DgPatchElements> elements{};
  std::vector<evolution::dg::dg_patch::DeviceFaceExchange> exchanges{};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    elements.emplace_back(exec, domain, patch_table, patch,
                          domain_creator.initial_refinement_levels(), 0.0,
                          ::domain::FunctionsOfTimeMap{});
    CHECK(elements.back().nonconforming_and_fd_faces().empty());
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
      const size_t neighbor_patch = patch_table.location(face.neighbor).patch;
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
      // The batches of the faces whose neighbors are in the patch
      const std::vector<evolution::dg::dg_patch::DeviceFaceExchange::ConstView>
          batches(patch_packaged.begin(), patch_packaged.end());
      for (size_t face = 0; face < 6; ++face) {
        CAPTURE(elements[patch].face_directions()[face]);
        const Kokkos::View<double***, Kokkos::LayoutLeft> exterior{
            "exterior", patch_packaged[face].extent(0), 3, 1};
        Kokkos::deep_copy(exterior, 7.0);
        exchanges[patch].gather(exec, exterior, face, batches,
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
// the neighbor's data that an element would send: on the neighbor's mortar,
// oriented
void test_exchanged_projected_faces() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  const PatchTable<3> patch_table{
      domain.blocks(), domain_creator.initial_refinement_levels(),
      [&](const Element<3>& element) -> PatchTable<3>::Kind {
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
  std::vector<DgPatchElements> elements{};
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    elements.emplace_back(exec, domain, patch_table, patch,
                          domain_creator.initial_refinement_levels(), 0.0,
                          ::domain::FunctionsOfTimeMap{});
    CHECK(elements.back().nonconforming_and_fd_faces().empty());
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
      exchanges[patch].gather(exec, exterior, k,
                              {sources[patch].begin(), sources[patch].end()},
                              notices[patch]);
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
      [&](const Element<3>& element) -> PatchTable<3>::Kind {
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
  ElementMajorPatchVariables<tags, Kokkos::HostSpace> device_geometry{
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

// The data of chosen elements copied between batches (and from host memory),
// and the faces with FD neighbors grouped by direction
void test_gather_and_scatter() {
  const auto domain_creator = creator();
  const auto domain = domain_creator.create_domain();
  // One DG element, whose neighbors are FD elements
  const PatchTable<3> patch_table{
      domain.blocks(), domain_creator.initial_refinement_levels(),
      [&](const Element<3>& element) -> PatchTable<3>::Kind {
        return PatchTable<3>::Kind{
            .method = element.id().block_id() == 0
                          ? evolution::patches::Method::DiscontinuousGalerkin
                          : evolution::patches::Method::FiniteDifference,
            .dg_mesh = domain::create_initial_mesh(
                domain_creator.initial_extents(), element,
                Spectral::Basis::Legendre, Spectral::Quadrature::GaussLobatto)};
      },
      1};
  REQUIRE(patch_table.method(0) ==
          evolution::patches::Method::DiscontinuousGalerkin);
  const Kokkos::DefaultExecutionSpace exec{};
  const DgPatchElements elements{
      exec, domain, patch_table, 0, domain_creator.initial_refinement_levels(),
      0.0,  {}};
  REQUIRE(elements.nonconforming_and_fd_faces().size() == 6);
  for (size_t face = 0; face < elements.face_directions().size(); ++face) {
    const auto& in_direction =
        elements.nonconforming_and_fd_faces_in_direction(face);
    REQUIRE(in_direction.faces.size() == 1);
    CHECK(elements.nonconforming_and_fd_faces()[in_direction.faces[0]] ==
          std::pair<size_t, size_t>{0, face});
    CHECK(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                              in_direction.slots)(0) == 0);
  }

  // Gather elements 3 and 1 of 4, and scatter them back to 0 and 2, from
  // device memory and from host memory
  const size_t points = 5;
  const size_t components = 3;
  const Kokkos::View<double***, Kokkos::LayoutLeft> source{"source", points,
                                                           components, 4};
  // A copy, as a mirror view would alias the source on host backends
  const auto host_source = Kokkos::create_mirror(Kokkos::HostSpace{}, source);
  const auto value = [](const size_t i, const size_t c, const size_t e) {
    return static_cast<double>(100 * e + 10 * c + i);
  };
  for (size_t i = 0; i < points; ++i) {
    for (size_t c = 0; c < components; ++c) {
      for (size_t e = 0; e < 4; ++e) {
        host_source(i, c, e) = value(i, c, e);
      }
    }
  }
  const auto to_slots = [&exec](const std::vector<size_t>& values) {
    const Kokkos::View<size_t*> result{"slots", values.size()};
    const auto host_result = Kokkos::create_mirror_view(result);
    for (size_t k = 0; k < values.size(); ++k) {
      host_result(k) = values[k];
    }
    Kokkos::deep_copy(exec, result, host_result);
    exec.fence();
    return result;
  };
  const Kokkos::View<double***, Kokkos::LayoutLeft> gathered{"gathered", points,
                                                             components, 2};
  const evolution::dg::dg_patch::HostBatchView host_gathered{
      "host gathered", points, components, 2};
  for (const bool from_host : {false, true}) {
    CAPTURE(from_host);
    Kokkos::deep_copy(source, host_source);
    evolution::dg::dg_patch::gather_device_elements(exec, gathered, source,
                                                    to_slots({3, 1}));
    const auto host_result =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gathered);
    for (size_t i = 0; i < points; ++i) {
      for (size_t c = 0; c < components; ++c) {
        CHECK(host_result(i, c, 0) == value(i, c, 3));
        CHECK(host_result(i, c, 1) == value(i, c, 1));
        host_gathered(i, c, 0) = host_result(i, c, 0);
        host_gathered(i, c, 1) = host_result(i, c, 1);
      }
    }
    if (from_host) {
      evolution::dg::dg_patch::scatter_elements(exec, source, host_gathered,
                                                to_slots({0, 2}));
    } else {
      evolution::dg::dg_patch::scatter_device_elements(exec, source, gathered,
                                                       to_slots({0, 2}));
    }
    const auto scattered =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, source);
    for (size_t i = 0; i < points; ++i) {
      for (size_t c = 0; c < components; ++c) {
        CHECK(scattered(i, c, 0) == value(i, c, 3));
        CHECK(scattered(i, c, 1) == value(i, c, 1));
        CHECK(scattered(i, c, 2) == value(i, c, 1));
        CHECK(scattered(i, c, 3) == value(i, c, 3));
      }
    }
  }

  // Adding to elements 0 and 2 after zeroing element 2
  Kokkos::deep_copy(source, host_source);
  evolution::dg::dg_patch::gather_device_elements(exec, gathered, source,
                                                  to_slots({3, 1}));
  evolution::dg::dg_patch::zero_device_elements(exec, source, to_slots({2}));
  evolution::dg::dg_patch::scatter_device_elements(exec, source, gathered,
                                                   to_slots({0, 2}), true);
  const auto added =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, source);
  for (size_t i = 0; i < points; ++i) {
    for (size_t c = 0; c < components; ++c) {
      CHECK(added(i, c, 0) == value(i, c, 0) + value(i, c, 3));
      CHECK(added(i, c, 1) == value(i, c, 1));
      CHECK(added(i, c, 2) == value(i, c, 1));
      CHECK(added(i, c, 3) == value(i, c, 3));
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
  CHECK(device_filter.filters_volume(false, 0));
  CHECK(device_filter.filters_faces(false, 0));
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
  CHECK(device_filter.filters_volume(true, 0));
  CHECK(device_filter.filters_volume(true, 3));
  CHECK_FALSE(device_filter.filters_volume(false, 0));
  CHECK_FALSE(device_filter.filters_faces(true, 0));
  CHECK(device_filter.slots() == std::vector<size_t>{1});
  // A filter that acts at the end of every third step within a slab, as the
  // host's filter with the number of the step within the slab
  const Filters::Hypercube<3, FilterTags> every_third_step{
      8, true, std::nullopt, false, false, 3, std::nullopt};
  const auto third_step_filter = evolution::dg::dg_patch::make_device_filter(
      every_third_step, mesh, evolution::dg::dg_patch::face_directions(mesh),
      {1}, 3);
  for (size_t step = 0; step < 10; ++step) {
    CHECK(third_step_filter.filters_volume(true, step) ==
          every_third_step.apply_volume_filter_on_this_step(step));
    CHECK_FALSE(third_step_filter.filters_volume(false, step));
  }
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
  // Projections in both dimensions
  check(Mesh<2>{{{4, 7}}, Basis::Legendre, Quadrature::GaussLobatto},
        Mesh<2>{{{6, 8}}, Basis::Legendre, Quadrature::GaussLobatto});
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
  // The neighbors' data of each face, written into the device's buffer
  std::vector<DataVector> neighbor_data{};
  const auto host_neighbor_data = Kokkos::create_mirror_view(
      Kokkos::HostSpace{}, interpolated.device_neighbor_data());
  for (size_t f = 0; f < faces.size(); ++f) {
    REQUIRE(interpolated.data_size(f) ==
            faces[f].matrix.columns() * number_of_components);
    DataVector& data = neighbor_data.emplace_back(interpolated.data_size(f));
    for (size_t k = 0; k < data.size(); ++k) {
      data[k] = std::sin(static_cast<double>(k + 7 * f));
      host_neighbor_data(interpolated.data_offset(f) + k) = data[k];
    }
  }
  Kokkos::deep_copy(exec, interpolated.device_neighbor_data(),
                    host_neighbor_data);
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
          const DataVector& data = neighbor_data[f];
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
      [&](const Element<3>& element) -> PatchTable<3>::Kind {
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
  const Kokkos::DefaultExecutionSpace exec{};
  std::vector<DgPatchElements> elements{};
  // For each patch: the non-conforming faces (slot and face direction index),
  // their setup, and the packaged data on them (on the host, by face, indexed
  // by point and then component) and on all faces (on the device)
  std::vector<std::vector<std::pair<size_t, size_t>>> faces(number_of_patches);
  std::vector<NonconformingAndFdFaces> nonconforming_and_fd_faces{};
  std::vector<std::vector<DataVector>> packaged(number_of_patches);
  std::vector<std::vector<Kokkos::View<double***, Kokkos::LayoutLeft>>> batches(
      number_of_patches);
  // The patch and index of each face, by direction and element
  std::unordered_map<DirectionalId<3>, std::pair<size_t, size_t>> face_of{};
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
    for (const auto& [slot, face] :
         patch_elements.nonconforming_and_fd_faces()) {
      const Direction<3>& direction = face_directions[face];
      const Element<3>& element = patch_elements.elements()[slot];
      const auto& neighbors = element.neighbors().at(direction);
      if (neighbors.are_conforming()) {
        continue;
      }
      face_of.emplace(DirectionalId<3>{direction, element.id()},
                      std::pair{patch, faces[patch].size()});
      faces[patch].emplace_back(slot, face);
      face_list.emplace_back(slot, direction);
      const auto on_face = face_values(element_values[slot], mesh, direction);
      const size_t number_of_face_points = get<0>(on_face).size();
      DataVector& data =
          packaged[patch].emplace_back(3 * number_of_face_points);
      for (size_t c = 0; c < 3; ++c) {
        for (size_t i = 0; i < number_of_face_points; ++i) {
          data[i + c * number_of_face_points] = on_face.get(c)[i];
        }
      }
      number_of_averaging_faces += neighbors.size() > 1 ? 1 : 0;
    }
    CHECK_FALSE(faces[patch].empty());
    nonconforming_and_fd_faces.emplace_back(
        domain, patch_table, patch_elements.elements(),
        std::vector<Mesh<3>>(patch_elements.elements().size(), mesh), face_list,
        initial_refinement_levels, initial_extents,
        Spectral::Quadrature::GaussLobatto);
  }
  CHECK(number_of_averaging_faces == 1);

  // The exterior data of each face, by patch and face, as an element gets it:
  // the data of a single neighbor interpolated to the face's points, or the
  // average of the data of several neighbors interpolated to some of them
  const auto times_matrix = [](const Matrix& matrix, const DataVector& data,
                               const size_t row, const size_t component) {
    double result = 0.0;
    for (size_t j = 0; j < matrix.columns(); ++j) {
      result += matrix(row, j) * data[j + component * matrix.columns()];
    }
    return result;
  };
  std::vector<std::vector<DataVector>> expected(number_of_patches);
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    CAPTURE(patch);
    const auto& patch_faces = nonconforming_and_fd_faces[patch];
    for (size_t f = 0; f < patch_faces.size(); ++f) {
      const auto [slot, face] = faces[patch][f];
      const Element<3>& element = elements[patch].elements()[slot];
      const Direction<3>& direction = elements[patch].face_directions()[face];
      const auto& neighbors = element.neighbors().at(direction);
      CHECK_FALSE(patch_faces.neighbor_is_fd(f));
      CHECK(patch_faces.averages_neighbors(f) !=
            patch_faces.interpolates_neighbor(f));
      const auto neighbor_face = [&](const ElementId<3>& neighbor) {
        return face_of.at(DirectionalId<3>{
            neighbors.orientation(neighbor)(direction.opposite()), neighbor});
      };
      const size_t number_of_points = packaged[patch][f].size() / 3;
      DataVector& face_expected =
          expected[patch].emplace_back(3 * number_of_points, 0.0);
      if (patch_faces.interpolates_neighbor(f)) {
        CHECK_FALSE(patch_faces.neighbor_interpolates(f));
        const auto [neighbor_patch, neighbor_index] =
            neighbor_face(*neighbors.begin());
        const Matrix& matrix = patch_faces.interpolation_matrix(f);
        REQUIRE(matrix.rows() == number_of_points);
        for (size_t c = 0; c < 3; ++c) {
          for (size_t i = 0; i < number_of_points; ++i) {
            face_expected[i + c * number_of_points] = times_matrix(
                matrix, packaged[neighbor_patch][neighbor_index], i, c);
          }
        }
        continue;
      }
      std::vector<size_t> contributors(number_of_points, 0);
      for (const auto& neighbor : neighbors) {
        const auto [neighbor_patch, neighbor_index] = neighbor_face(neighbor);
        const auto& neighbor_faces = nonconforming_and_fd_faces[neighbor_patch];
        const Matrix& matrix =
            neighbor_faces.matrix_to_neighbor(neighbor_index);
        const auto& points = neighbor_faces.neighbor_points(neighbor_index);
        for (size_t i = 0; i < points.size(); ++i) {
          ++contributors[points[i]];
          for (size_t c = 0; c < 3; ++c) {
            face_expected[points[i] + c * number_of_points] += times_matrix(
                matrix, packaged[neighbor_patch][neighbor_index], i, c);
          }
        }
      }
      for (size_t i = 0; i < number_of_points; ++i) {
        REQUIRE(contributors[i] > 0);
        for (size_t c = 0; c < 3; ++c) {
          face_expected[i + c * number_of_points] /=
              static_cast<double>(contributors[i]);
        }
      }
    }
  }

  // In device memory, in the second buffer (the first is garbage)
  std::vector<evolution::dg::dg_patch::DeviceInterpolatedFaces> interpolated(
      number_of_patches);
  std::vector<NonconformingFaces> nonconforming(number_of_patches);
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    const NonconformingAndFdFaces& patch_faces =
        nonconforming_and_fd_faces[patch];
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
        return std::pair{patch_table.location(neighbor).patch,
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
  test_gathered_faces();
  test_refined_neighbors();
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
