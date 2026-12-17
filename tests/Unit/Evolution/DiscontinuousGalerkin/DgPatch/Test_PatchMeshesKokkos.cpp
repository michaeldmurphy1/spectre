// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

namespace {
struct ScalarTag : db::SimpleTag {
  using type = Scalar<DataVector>;
};
struct VectorTag : db::SimpleTag {
  using type = tnsr::I<DataVector, 3>;
};
using tags = tmpl::list<ScalarTag, VectorTag>;

Mesh<3> mesh(const size_t a, const size_t b, const size_t c) {
  return {{{a, b, c}},
          Spectral::Basis::Legendre,
          Spectral::Quadrature::GaussLobatto};
}

void test_one_mesh() {
  const evolution::dg::dg_patch::PatchMeshes meshes{
      std::vector<Mesh<3>>(3, mesh(2, 3, 4))};
  CHECK_FALSE(meshes.has_several_meshes());
  CHECK(meshes.number_of_meshes() == 1);
  CHECK(meshes.number_of_elements() == 3);
  CHECK(meshes.buffer_points() == 24);
  CHECK(meshes.buffer_elements() == 3);
  CHECK(meshes.number_of_points() == 72);
  CHECK(meshes.offset(2) == 48);
  CHECK(meshes.face_points(0) == 12);
  CHECK(meshes.face_points(2) == 6);
  // The segment of the only mesh is the buffer
  const PatchVariables<tags> buffer{24, 3};
  CHECK(meshes.segment(buffer, 0).view().data() == buffer.view().data());
  CHECK(meshes.segment(buffer, 0).number_of_elements() == 3);
  CHECK(meshes.slot_of_point(30) == 1);
}

void test_several_meshes() {
  // Two elements of 2x3x4, one of 3x3x3, two of 4x2x3
  const std::vector<Mesh<3>> slot_meshes{mesh(2, 3, 4), mesh(2, 3, 4),
                                         mesh(3, 3, 3), mesh(4, 2, 3),
                                         mesh(4, 2, 3)};
  const evolution::dg::dg_patch::PatchMeshes meshes{slot_meshes};
  CHECK(meshes.has_several_meshes());
  REQUIRE(meshes.number_of_meshes() == 3);
  CHECK(meshes.mesh(1) == mesh(3, 3, 3));
  CHECK(meshes.first_slot(2) == 3);
  CHECK(meshes.number_of_slots(0) == 2);
  CHECK(meshes.number_of_slots(2) == 2);
  CHECK(meshes.mesh_of_slot(4) == 2);
  CHECK(meshes.slot_mesh(2) == mesh(3, 3, 3));
  CHECK(meshes.number_of_points() == 24 * 2 + 27 + 24 * 2);
  CHECK(meshes.buffer_points() == meshes.number_of_points());
  CHECK(meshes.buffer_elements() == 1);
  CHECK(meshes.offset(0) == 0);
  CHECK(meshes.offset(2) == 48);
  CHECK(meshes.offset(3) == 75);
  CHECK(meshes.offset(5) == 123);
  CHECK(meshes.slot_of_point(47) == 1);
  CHECK(meshes.slot_of_point(48) == 2);
  CHECK(meshes.slot_of_point(122) == 4);
  // The faces in each dimension, padded to the largest
  CHECK(meshes.face_points(0) == 12);
  CHECK(meshes.face_points(1) == 12);
  CHECK(meshes.face_points(2) == 9);
  CHECK(meshes.face_points(0, 3) == 6);
  CHECK(meshes.face_points(1, 2) == 9);

  // The segments see the data of their elements
  const PatchVariables<tags> buffer{meshes.buffer_points(),
                                    meshes.buffer_elements()};
  const auto host = Kokkos::create_mirror_view(buffer.view());
  for (size_t c = 0; c < 4; ++c) {
    for (size_t i = 0; i < meshes.number_of_points(); ++i) {
      host(i, c, 0) = static_cast<double>(1000 * c + i);
    }
  }
  Kokkos::deep_copy(buffer.view(), host);
  for (size_t m = 0; m < 3; ++m) {
    CAPTURE(m);
    const auto segment = meshes.segment(buffer, m);
    const size_t points = meshes.mesh(m).number_of_grid_points();
    CHECK(segment.number_of_grid_points() == points);
    CHECK(segment.number_of_elements() == meshes.number_of_slots(m));
    CHECK_FALSE(segment.is_block());
    const auto host_segment = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, segment.view());
    for (size_t e = 0; e < meshes.number_of_slots(m); ++e) {
      const size_t slot = meshes.first_slot(m) + e;
      for (size_t c = 0; c < 4; ++c) {
        for (size_t i = 0; i < points; ++i) {
          CHECK(host_segment(i, c, e) ==
                static_cast<double>(1000 * c + meshes.offset(slot) + i));
        }
      }
    }
  }
  // The faces in dimension 0 of the last mesh: its first 6 points
  const PatchVariables<tags> faces{meshes.face_points(0),
                                   meshes.number_of_elements()};
  const auto segment = meshes.face_segment(faces, 0, 2);
  CHECK(segment.number_of_grid_points() == 6);
  CHECK(segment.number_of_elements() == 2);
  CHECK(segment.view().data() == Kokkos::subview(faces.view(), 0, 0, 3).data());
  CHECK(segment.strides().element == 12);
#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(
      (evolution::dg::dg_patch::PatchMeshes{
          std::vector<Mesh<3>>{mesh(2, 2, 2), mesh(3, 3, 3), mesh(2, 2, 2)}}),
      Catch::Matchers::ContainsSubstring("aren't consecutive slots"));
#endif  // SPECTRE_DEBUG
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.DiscontinuousGalerkin.DgPatch.PatchMeshes",
                  "[Unit][Evolution][Kokkos]") {
  test_one_mesh();
  test_several_meshes();
}
