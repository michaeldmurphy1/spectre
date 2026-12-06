// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/Index.hpp"
#include "Domain/Domain.hpp"
#include "Domain/DomainHelpers.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/GetOutput.hpp"

namespace {
// The membership rule decides which elements go into patches and with which
// mesh, and the table groups them by mesh
void test_patch_mesh() {
  const auto domain = rectilinear_domain<2>(
      Index<2>{2, 1},
      std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0}, {0.0, 1.0}}});
  const std::vector<std::array<size_t, 2>> refinement(2, {{1, 1}});
  const Mesh<2> mesh_a{4, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
  const Mesh<2> mesh_b{6, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
  using Kind = evolution::patches::PatchTable<2>::Kind;
  using evolution::patches::Method;
  // Block 0 in FD patches with one mesh, the lower half of block 1 with
  // another, and the upper half of block 1 in DG patches with the first mesh,
  // which is a different kind
  const evolution::patches::PatchTable<2> table{
      domain.blocks(), refinement,
      [&](const Element<2>& element) -> std::optional<Kind> {
        if (element.id().block_id() == 0) {
          return Kind{Method::FiniteDifference, mesh_a};
        }
        if (element.id().segment_id(1).index() == 0) {
          return Kind{Method::FiniteDifference, mesh_b};
        }
        return Kind{Method::DiscontinuousGalerkin, mesh_a};
      },
      std::nullopt, true};
  REQUIRE(table.number_of_patches() == 3);
  CHECK(table.dg_mesh(0) == mesh_a);
  CHECK(table.dg_mesh(1) == mesh_b);
  CHECK(table.dg_mesh(2) == mesh_a);
  CHECK(table.method(0) == Method::FiniteDifference);
  CHECK(table.method(1) == Method::FiniteDifference);
  CHECK(table.method(2) == Method::DiscontinuousGalerkin);
  CHECK(get_output(Method::DiscontinuousGalerkin) == "DiscontinuousGalerkin");
  CHECK(table.element_ids(0).size() == 4);
  CHECK(table.element_ids(1).size() == 2);
  CHECK(table.element_ids(2).size() == 2);
  CHECK(table.number_of_elements() == 8);
  CHECK(table.number_of_elements_outside_patches() == 0);
  CHECK(table.dedicated_procs());
  // One partition by default
  CHECK(table.number_of_partitions() == 1);
  for (size_t patch = 0; patch < 3; ++patch) {
    CHECK(table.partition(patch) == 0);
  }
  // 4 elements with 7^2 cells, 2 with 11^2 cells and 2 with 4^2 DG points
  CHECK(table.partition_costs() ==
        std::vector<double>{4.0 * 49.0 + 2.0 * 121.0 + 2.0 * 2.6 * 16.0});
  CHECK(table.neighbor_pairs() == std::array<size_t, 2>{20, 0});
  CHECK(partition_summary(table) == "Patches: 3 in 1 partition");
  CHECK(evolution::patches::PatchTable<2>::cost(
            Kind{Method::FiniteDifference, mesh_b}) == 121.0);
  CHECK(evolution::patches::PatchTable<2>::cost(
            Kind{Method::DiscontinuousGalerkin, mesh_b}) == approx(2.6 * 36.0));
  CHECK(evolution::patches::PatchTable<2>::cost(Kind{
            Method::DiscontinuousGalerkin,
            Mesh<2>{{{4, 6}},
                    {{Spectral::Basis::Legendre, Spectral::Basis::Fourier}},
                    {{Spectral::Quadrature::GaussLobatto,
                      Spectral::Quadrature::Equiangular}}}}) ==
        approx(4.5 * 24.0));
  CHECK(evolution::patches::PatchTable<2>::cost(Kind{
            Method::DiscontinuousGalerkin,
            Mesh<2>{{{4, 6}},
                    {{Spectral::Basis::ZernikeB2, Spectral::Basis::Fourier}},
                    {{Spectral::Quadrature::GaussRadauUpper,
                      Spectral::Quadrature::Equiangular}}}}) ==
        approx(9.0 * 24.0));
  // With the patches of `table` as the layout: the elements that had mesh_b
  // become DG, so their patch is empty and the others keep their numbers
  const evolution::patches::PatchTable<2> relaid{
      domain.blocks(),
      refinement,
      [&](const Element<2>& element) -> std::optional<Kind> {
        if (element.id().block_id() == 0) {
          return Kind{Method::FiniteDifference, mesh_a};
        }
        return Kind{Method::DiscontinuousGalerkin, mesh_a};
      },
      std::nullopt,
      true,
      std::nullopt,
      1,
      &table};
  REQUIRE(relaid.number_of_patches() == 3);
  CHECK(relaid.element_ids(0) == table.element_ids(0));
  CHECK(relaid.element_ids(1).empty());
  CHECK(relaid.dg_mesh(1) == mesh_b);
  CHECK(relaid.method(1) == Method::FiniteDifference);
  CHECK(relaid.element_ids(2).size() == 4);
  CHECK(relaid.method(2) == Method::DiscontinuousGalerkin);
  CHECK_THROWS_WITH(
      (evolution::patches::PatchTable<2>{
          domain.blocks(), refinement,
          [&](const Element<2>& /*element*/) -> std::optional<Kind> {
            return Kind{Method::DiscontinuousGalerkin, mesh_b};
          },
          std::nullopt, true, std::nullopt, 1, &table}),
      Catch::Matchers::ContainsSubstring("without a patch in the layout"));
  const ElementId<2> dg_element{1, {{SegmentId{1, 0}, SegmentId{1, 1}}}};
  CHECK(table.location(dg_element)->patch == 2);
  for (size_t patch = 0; patch < 3; ++patch) {
    for (size_t slot = 0; slot < table.element_ids(patch).size(); ++slot) {
      CHECK(table.location(table.element_ids(patch)[slot]) ==
            evolution::patches::PatchTable<2>::Location{patch, slot});
    }
  }
  test_serialization(table);
  test_copy_semantics(table);
}

void test_patch_procs() {
  using evolution::patches::patch_procs;
  CHECK(patch_procs({}, {}).empty());
  // One node: round-robin over its processors
  CHECK(patch_procs({0, 0, 0, 0, 0}, {{0, 1, 2}}) ==
        std::vector<size_t>{0, 1, 2, 0, 1});
  // Two nodes (e.g. one per GPU): each partition on its node
  CHECK(patch_procs({0, 0, 1, 1, 0}, {{0, 1, 2}, {3, 4, 5}}) ==
        std::vector<size_t>{0, 1, 3, 4, 2});
  // More partitions than nodes: partition p on node p % 2
  CHECK(patch_procs({0, 1, 2, 3}, {{0, 1, 2}, {3, 4, 5}}) ==
        std::vector<size_t>{0, 3, 1, 4});
  // Nodes without usable processors are skipped
  CHECK(patch_procs({0, 1, 0, 1}, {{}, {3, 5}, {7}}) ==
        std::vector<size_t>{3, 7, 5, 7});
  CHECK_THROWS_WITH(patch_procs({0}, {{}, {}}),
                    Catch::Matchers::ContainsSubstring(
                        "No processor may hold the 1 patches"));
}

}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.PatchTable", "[Evolution][Unit]") {
  test_patch_mesh();
  test_patch_procs();
}
