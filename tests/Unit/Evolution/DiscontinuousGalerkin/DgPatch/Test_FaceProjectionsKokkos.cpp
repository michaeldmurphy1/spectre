// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceProjectionsKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeArray.hpp"

namespace {
using HostView = Kokkos::View<double***, Kokkos::LayoutLeft, Kokkos::HostSpace>;
using DeviceView = Kokkos::View<double***, Kokkos::LayoutLeft>;

// A value of the data at each point, component and element
double value(const size_t point, const size_t component, const size_t element) {
  return std::sin(0.3 * static_cast<double>(point) +
                  1.7 * static_cast<double>(component) +
                  0.9 * static_cast<double>(element));
}

// The projections of each face alone with `device_mortar_projections`, which
// the batch must reproduce bit for bit
HostView project_alone(const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
                       const bool to_mortar, const HostView& source,
                       const size_t source_element,
                       const size_t number_of_components,
                       const std::array<Spectral::SegmentSize, 2>& mortar_size =
                           make_array<2>(Spectral::SegmentSize::Full)) {
  auto [to, from] = evolution::dg::dg_patch::device_mortar_projections(
      face_mesh, mortar_mesh, mortar_size);
  const size_t source_points = to_mortar ? face_mesh.number_of_grid_points()
                                         : mortar_mesh.number_of_grid_points();
  const size_t destination_points = to_mortar
                                        ? mortar_mesh.number_of_grid_points()
                                        : face_mesh.number_of_grid_points();
  const DeviceView device_source{"source", source_points, number_of_components,
                                 1};
  const DeviceView device_destination{"destination", destination_points,
                                      number_of_components, 1};
  const auto host_source = Kokkos::create_mirror_view(device_source);
  for (size_t c = 0; c < number_of_components; ++c) {
    for (size_t p = 0; p < source_points; ++p) {
      host_source(p, c, 0) = source(p, c, source_element);
    }
  }
  Kokkos::deep_copy(device_source, host_source);
  const Kokkos::DefaultExecutionSpace exec{};
  (to_mortar ? to : from).apply(exec, device_destination, device_source);
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                             device_destination);
}

// Faces with different meshes, projected in one batch onto their mortars and
// back: in one dimension or in both, onto more points and fewer, from padded
// faces in some of the slots of a batch of faces. The results are those of
// the projections of each face alone, bit for bit, and the other slots and
// points of the faces are unchanged.
void test_face_projections() {
  using Spectral::Basis;
  using Spectral::Quadrature;
  const auto mesh = [](const size_t n0, const size_t n1) {
    return Mesh<2>{{{n0, n1}}, Basis::Legendre, Quadrature::GaussLobatto};
  };
  const std::vector<Mesh<2>> face_meshes{mesh(4, 5), mesh(5, 5), mesh(3, 6),
                                         mesh(6, 4), mesh(4, 5)};
  const std::vector<Mesh<2>> mortar_meshes{mesh(6, 5), mesh(5, 7), mesh(6, 6),
                                           mesh(7, 5), mesh(6, 5)};
  const std::vector<size_t> slots{4, 0, 5, 2, 6};
  const size_t number_of_faces = face_meshes.size();
  const size_t number_of_elements = 7;
  const size_t number_of_components = 3;
  size_t face_points = 0;
  size_t mortar_points = 0;
  for (size_t j = 0; j < number_of_faces; ++j) {
    CHECK(evolution::dg::dg_patch::DeviceFaceProjections::supports(
        face_meshes[j], mortar_meshes[j]));
    face_points = std::max(face_points, face_meshes[j].number_of_grid_points());
    mortar_points =
        std::max(mortar_points, mortar_meshes[j].number_of_grid_points());
  }
  const Kokkos::DefaultExecutionSpace exec{};
  const evolution::dg::dg_patch::DeviceFaceProjections projections{
      exec, face_meshes, mortar_meshes};
  CHECK(projections.number_of_faces() == number_of_faces);
  const Kokkos::View<size_t*> device_slots{"slots", number_of_faces};
  const auto host_slots = Kokkos::create_mirror_view(device_slots);
  for (size_t j = 0; j < number_of_faces; ++j) {
    host_slots(j) = slots[j];
  }
  Kokkos::deep_copy(device_slots, host_slots);

  // Onto the mortars
  const DeviceView faces{"faces", face_points, number_of_components,
                         number_of_elements};
  const auto host_faces = Kokkos::create_mirror_view(faces);
  for (size_t e = 0; e < number_of_elements; ++e) {
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < face_points; ++p) {
        host_faces(p, c, e) = value(p, c, e);
      }
    }
  }
  Kokkos::deep_copy(faces, host_faces);
  const DeviceView mortars{"mortars", mortar_points, number_of_components,
                           number_of_faces};
  projections.to_mortars(exec, mortars, faces, device_slots);
  const auto host_mortars =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mortars);
  for (size_t j = 0; j < number_of_faces; ++j) {
    CAPTURE(j);
    const auto expected =
        project_alone(face_meshes[j], mortar_meshes[j], true, host_faces,
                      slots[j], number_of_components);
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < mortar_meshes[j].number_of_grid_points(); ++p) {
        CHECK(host_mortars(p, c, j) == expected(p, c, 0));
      }
    }
  }

  // Back onto the faces
  const auto host_on_mortars = Kokkos::create_mirror_view(mortars);
  for (size_t j = 0; j < number_of_faces; ++j) {
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < mortar_points; ++p) {
        host_on_mortars(p, c, j) = value(p, c + 5, j);
      }
    }
  }
  Kokkos::deep_copy(mortars, host_on_mortars);
  projections.from_mortars(exec, faces, device_slots, mortars);
  const auto host_result =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, faces);
  for (size_t e = 0; e < number_of_elements; ++e) {
    CAPTURE(e);
    const auto j = static_cast<size_t>(
        std::distance(slots.begin(), std::ranges::find(slots, e)));
    const size_t projected_points =
        j < number_of_faces ? face_meshes[j].number_of_grid_points() : 0;
    std::optional<HostView> expected{};
    if (j < number_of_faces) {
      expected = project_alone(face_meshes[j], mortar_meshes[j], false,
                               host_on_mortars, j, number_of_components);
    }
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < face_points; ++p) {
        CHECK(host_result(p, c, e) ==
              (p < projected_points ? (*expected)(p, c, 0) : value(p, c, e)));
      }
    }
  }
}

// A face with two mortars (h refinement), each covering half of it in the
// first dimension, projected in two batches whose results are added to the
// face: the face's corrections are the sum of those of the mortars, as each
// projection alone gives them
void test_mortars_of_parts() {
  using Spectral::Basis;
  using Spectral::Quadrature;
  using Spectral::SegmentSize;
  const Mesh<2> face_mesh{{{4, 5}}, Basis::Legendre, Quadrature::GaussLobatto};
  const Mesh<2> mortar_mesh{
      {{5, 5}}, Basis::Legendre, Quadrature::GaussLobatto};
  const std::array<std::array<SegmentSize, 2>, 2> mortar_sizes{
      {{{SegmentSize::LowerHalf, SegmentSize::Full}},
       {{SegmentSize::UpperHalf, SegmentSize::Full}}}};
  const size_t number_of_components = 2;
  const size_t face_points = face_mesh.number_of_grid_points();
  const size_t mortar_points = mortar_mesh.number_of_grid_points();
  const Kokkos::DefaultExecutionSpace exec{};
  const Kokkos::View<size_t*> slots{"slots", 1};
  Kokkos::deep_copy(slots, 1);
  // The face in the slot 1 of two, zero (as the patch zeroes the faces with
  // several mortars)
  const DeviceView faces{"faces", face_points, number_of_components, 2};
  Kokkos::deep_copy(faces, 0.0);
  const HostView expected_sum{"expected", face_points, number_of_components, 1};
  Kokkos::deep_copy(expected_sum, 0.0);
  for (size_t m = 0; m < 2; ++m) {
    CAPTURE(m);
    const evolution::dg::dg_patch::DeviceFaceProjections projections{
        exec, {face_mesh}, {mortar_mesh}, {gsl::at(mortar_sizes, m)}, {true}};
    const DeviceView mortars{"mortars", mortar_points, number_of_components, 1};
    const auto host_mortars = Kokkos::create_mirror_view(mortars);
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < mortar_points; ++p) {
        host_mortars(p, c, 0) = value(p, c, m);
      }
    }
    Kokkos::deep_copy(mortars, host_mortars);
    projections.from_mortars(exec, faces, slots, mortars);
    const auto expected =
        project_alone(face_mesh, mortar_mesh, false, host_mortars, 0,
                      number_of_components, gsl::at(mortar_sizes, m));
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < face_points; ++p) {
        expected_sum(p, c, 0) += expected(p, c, 0);
      }
    }
    // Onto the mortar, as the projection alone
    const DeviceView on_mortar{"on mortar", mortar_points, number_of_components,
                               1};
    const DeviceView face_data{"face data", face_points, number_of_components,
                               2};
    const auto host_face_data = Kokkos::create_mirror_view(face_data);
    for (size_t e = 0; e < 2; ++e) {
      for (size_t c = 0; c < number_of_components; ++c) {
        for (size_t p = 0; p < face_points; ++p) {
          host_face_data(p, c, e) = value(p, c + 3, e);
        }
      }
    }
    Kokkos::deep_copy(face_data, host_face_data);
    projections.to_mortars(exec, on_mortar, face_data, slots);
    const auto host_on_mortar =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, on_mortar);
    const auto expected_on_mortar =
        project_alone(face_mesh, mortar_mesh, true, host_face_data, 1,
                      number_of_components, gsl::at(mortar_sizes, m));
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < mortar_points; ++p) {
        CHECK(host_on_mortar(p, c, 0) == expected_on_mortar(p, c, 0));
      }
    }
  }
  const auto host_faces =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, faces);
  for (size_t c = 0; c < number_of_components; ++c) {
    for (size_t p = 0; p < face_points; ++p) {
      CHECK(host_faces(p, c, 1) == expected_sum(p, c, 0));
      // The other slot is unchanged
      CHECK(host_faces(p, c, 0) == 0.0);
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.DgPatch.FaceProjections",
                  "[Unit][Evolution][Kokkos]") {
  test_face_projections();
  test_mortars_of_parts();
}
