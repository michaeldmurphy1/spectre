// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <unordered_set>
#include <vector>

#include "DataStructures/Index.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Block.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Domain.hpp"
#include "Domain/DomainHelpers.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Structure/ZCurve.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using evolution::patches::Method;
template <size_t Dim>
using Kind = typename evolution::patches::PatchTable<Dim>::Kind;
template <size_t Dim>
using Location = typename evolution::patches::PatchTable<Dim>::Location;

template <size_t Dim>
Mesh<Dim> mesh(const size_t extent) {
  return {extent, Spectral::Basis::Legendre,
          Spectral::Quadrature::GaussLobatto};
}

Domain<2> two_blocks() {
  return rectilinear_domain<2>(
      Index<2>{2, 1},
      std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0}, {0.0, 1.0}}});
}

// Every element in a patch is at its slot, and every slot holds an element
// whose location is that slot
template <size_t Dim>
void check_locations(const evolution::patches::PatchTable<Dim>& table) {
  size_t number_of_elements = 0;
  for (size_t patch = 0; patch < table.number_of_patches(); ++patch) {
    CHECK_FALSE(table.element_ids(patch).empty());
    for (size_t slot = 0; slot < table.element_ids(patch).size(); ++slot) {
      CHECK(table.location(table.element_ids(patch)[slot]) ==
            Location<Dim>{patch, slot});
      ++number_of_elements;
    }
  }
  CHECK(table.number_of_elements() == number_of_elements);
}

// The patch kind decides the method and mesh of each element, and the table
// groups the elements by kind
void test_kinds() {
  const auto domain = two_blocks();
  const std::vector<std::array<size_t, 2>> refinement(2, {{1, 1}});
  const auto mesh_a = mesh<2>(4);
  const auto mesh_b = mesh<2>(6);
  // The upper right element of block 1, in DG patches with mesh b
  const auto upper_right = [](const Element<2>& element) {
    return element.id().block_id() == 1 and
           element.id().segment_id(0).index() == 1 and
           element.id().segment_id(1).index() == 1;
  };
  // Block 0 in FD patches with mesh a
  // The lower half of block 1 with mesh b
  // The upper left element of block 1 in DG patches with mesh a
  const evolution::patches::PatchTable<2> table{
      domain.blocks(), refinement, [&](const Element<2>& element) {
        if (element.id().block_id() == 0) {
          return Kind<2>{Method::FiniteDifference, mesh_a};
        }
        if (element.id().segment_id(1).index() == 0) {
          return Kind<2>{Method::FiniteDifference, mesh_b};
        }
        if (upper_right(element)) {
          return Kind<2>{Method::DiscontinuousGalerkin, mesh_b};
        }
        return Kind<2>{Method::DiscontinuousGalerkin, mesh_a};
      }};
  REQUIRE(table.number_of_patches() == 4);
  CHECK(table.dg_mesh(0) == mesh_a);
  CHECK(table.dg_mesh(1) == mesh_b);
  CHECK(table.dg_mesh(2) == mesh_a);
  CHECK(table.dg_mesh(3) == mesh_b);
  CHECK(table.method(0) == Method::FiniteDifference);
  CHECK(table.method(1) == Method::FiniteDifference);
  CHECK(table.method(2) == Method::DiscontinuousGalerkin);
  CHECK(table.method(3) == Method::DiscontinuousGalerkin);
  CHECK(Kind<2>{}.method == Method::Uninitialized);
  CHECK(get_output(Method::Uninitialized) == "Uninitialized");
  CHECK(get_output(Method::FiniteDifference) == "FiniteDifference");
  CHECK(get_output(Method::DiscontinuousGalerkin) == "DiscontinuousGalerkin");
  CHECK(table.element_ids(0) == initial_element_ids(0, refinement[0]));
  CHECK(table.element_ids(1) ==
        std::vector<ElementId<2>>{
            ElementId<2>{1, {{SegmentId{1, 0}, SegmentId{1, 0}}}},
            ElementId<2>{1, {{SegmentId{1, 1}, SegmentId{1, 0}}}}});
  CHECK(table.element_ids(2) == std::vector<ElementId<2>>{ElementId<2>{
                                    1, {{SegmentId{1, 0}, SegmentId{1, 1}}}}});
  CHECK(table.element_ids(3) == std::vector<ElementId<2>>{ElementId<2>{
                                    1, {{SegmentId{1, 1}, SegmentId{1, 1}}}}});
  CHECK(table.number_of_elements() == 8);
  check_locations(table);
  // Every element is in the table
  CHECK_THROWS_WITH(
      table.location(ElementId<2>{1, {{SegmentId{2, 1}, SegmentId{1, 1}}}}),
      Catch::Matchers::ContainsSubstring("isn't in the patch table"));
  // One partition by default
  CHECK(table.number_of_partitions() == 1);
  for (size_t patch = 0; patch < 4; ++patch) {
    CHECK(table.partition(patch) == 0);
  }
  // 4 elements with 7^2 cells, 2 with 11^2 cells, 1 with 4^2 DG points and 1
  // with 6^2 DG points
  REQUIRE(table.partition_costs().size() == 1);
  CHECK(table.partition_costs()[0] ==
        approx(4.0 * 49.0 + 2.0 * 121.0 + 2.6 * 16.0 + 2.6 * 36.0));
  // The 4 x 2 elements have 10 faces between them
  CHECK(table.neighbor_pairs() == std::array<size_t, 2>{20, 0});
  CHECK(partition_summary(table) == "Patches: 4 in 1 partition");
  CHECK(evolution::patches::PatchTable<2>::cost(
            Kind<2>{Method::FiniteDifference, mesh_b}) == 121.0);
  CHECK(evolution::patches::PatchTable<2>::cost(Kind<2>{
            Method::DiscontinuousGalerkin, mesh_b}) == approx(2.6 * 36.0));
  CHECK(evolution::patches::PatchTable<2>::cost(Kind<2>{
            Method::DiscontinuousGalerkin,
            Mesh<2>{{{4, 6}},
                    {{Spectral::Basis::Legendre, Spectral::Basis::Fourier}},
                    {{Spectral::Quadrature::GaussLobatto,
                      Spectral::Quadrature::Equiangular}}}}) ==
        approx(4.5 * 24.0));
  CHECK(evolution::patches::PatchTable<2>::cost(Kind<2>{
            Method::DiscontinuousGalerkin,
            Mesh<2>{{{4, 6}},
                    {{Spectral::Basis::ZernikeB2, Spectral::Basis::Fourier}},
                    {{Spectral::Quadrature::GaussRadauUpper,
                      Spectral::Quadrature::Equiangular}}}}) ==
        approx(9.0 * 24.0));
  // With the patches of `table` as the layout: the elements that had mesh_b
  // in FD patches become DG with mesh a, so their patch is empty and the
  // others keep their numbers
  const evolution::patches::PatchTable<2> relaid{
      domain.blocks(),
      refinement,
      [&](const Element<2>& element) {
        if (element.id().block_id() == 0) {
          return Kind<2>{Method::FiniteDifference, mesh_a};
        }
        if (upper_right(element)) {
          return Kind<2>{Method::DiscontinuousGalerkin, mesh_b};
        }
        return Kind<2>{Method::DiscontinuousGalerkin, mesh_a};
      },
      std::nullopt,
      std::nullopt,
      1,
      &table};
  REQUIRE(relaid.number_of_patches() == 4);
  CHECK(relaid.element_ids(0) == table.element_ids(0));
  CHECK(relaid.element_ids(1).empty());
  CHECK(relaid.dg_mesh(1) == mesh_b);
  CHECK(relaid.method(1) == Method::FiniteDifference);
  CHECK(relaid.element_ids(2).size() == 3);
  CHECK(relaid.method(2) == Method::DiscontinuousGalerkin);
  CHECK(relaid.element_ids(3) == table.element_ids(3));
  // Every element must have a kind and partition of the layout...
  CHECK_THROWS_WITH(
      (evolution::patches::PatchTable<2>{
          domain.blocks(), refinement,
          [&](const Element<2>& /*element*/) {
            return Kind<2>{Method::DiscontinuousGalerkin, mesh<2>(5)};
          },
          std::nullopt, std::nullopt, 1, &table}),
      Catch::Matchers::ContainsSubstring("without a patch in the layout"));
  // ...and be in the layout
  CHECK_THROWS_WITH(
      (evolution::patches::PatchTable<2>{
          domain.blocks(), std::vector<std::array<size_t, 2>>(2, {{2, 1}}),
          [&](const Element<2>& /*element*/) {
            return Kind<2>{Method::DiscontinuousGalerkin, mesh_a};
          },
          std::nullopt, std::nullopt, 1, &table}),
      Catch::Matchers::ContainsSubstring("isn't in the patch table"));
  test_serialization(table);
  test_copy_semantics(table);
  CHECK(table != evolution::patches::PatchTable<2>{});

#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(table.element_ids(4),
                    Catch::Matchers::ContainsSubstring(
                        "Patch 4 is out of range; there are 4 patches."));
  CHECK_THROWS_WITH(table.dg_mesh(4), Catch::Matchers::ContainsSubstring(
                                          "Patch 4 is out of range"));
  CHECK_THROWS_WITH(table.method(4), Catch::Matchers::ContainsSubstring(
                                         "Patch 4 is out of range"));
  // Patch kinds must be initialized
  for (const auto& kind : {Kind<2>{Method::Uninitialized, mesh_a},
                           Kind<2>{Method::FiniteDifference, Mesh<2>{}}}) {
    CHECK_THROWS_WITH(
        (evolution::patches::PatchTable<2>{
            domain.blocks(), refinement,
            [&kind](const Element<2>& /*element*/) { return kind; }}),
        Catch::Matchers::ContainsSubstring("has an uninitialized method"));
  }
#endif  // SPECTRE_DEBUG
}

// The elements of several blocks split into several patches: each patch is a
// consecutive piece of the order of the blocks and their Z-curves, the pieces
// differ in size by at most one, and the elements of a patch are sorted.
void test_split() {
  const auto domain = two_blocks();
  const auto all_fd = [](const Element<2>& /*element*/) {
    return Kind<2>{Method::FiniteDifference, mesh<2>(4)};
  };
  // 16 elements in block 0, 8 in block 1
  const std::vector<std::array<size_t, 2>> refinement{{{2, 2}}, {{1, 2}}};
  // The order of the elements along the Z-curves of the blocks
  std::vector<ElementId<2>> z_curve_order{};
  for (const size_t block : {0_st, 1_st}) {
    auto block_ids = initial_element_ids(block, refinement[block]);
    std::ranges::sort(
        block_ids, [](const ElementId<2>& lhs, const ElementId<2>& rhs) {
          return domain::z_curve_index(lhs) < domain::z_curve_index(rhs);
        });
    z_curve_order.insert(z_curve_order.end(), block_ids.begin(),
                         block_ids.end());
  }
  const size_t number_of_elements = z_curve_order.size();
  for (const size_t max_elements :
       {1_st, 3_st, 4_st, 5_st, 7_st, 16_st, 24_st, 100_st}) {
    CAPTURE(max_elements);
    const evolution::patches::PatchTable<2> table{domain.blocks(), refinement,
                                                  all_fd, max_elements};
    check_locations(table);
    CHECK(table.number_of_elements() == number_of_elements);
    const size_t expected_number_of_patches =
        (number_of_elements + max_elements - 1) / max_elements;
    REQUIRE(table.number_of_patches() == expected_number_of_patches);
    size_t first = 0;
    for (size_t patch = 0; patch < table.number_of_patches(); ++patch) {
      CAPTURE(patch);
      const auto& element_ids = table.element_ids(patch);
      CHECK(element_ids.size() <= max_elements);
      CHECK(element_ids.size() >=
            number_of_elements / expected_number_of_patches);
      CHECK(element_ids.size() <=
            (number_of_elements + expected_number_of_patches - 1) /
                expected_number_of_patches);
      CHECK(std::ranges::is_sorted(element_ids));
      // The next consecutive piece of the Z-curve order
      std::vector<ElementId<2>> expected_piece(
          std::next(z_curve_order.begin(), static_cast<std::ptrdiff_t>(first)),
          std::next(z_curve_order.begin(),
                    static_cast<std::ptrdiff_t>(first + element_ids.size())));
      std::ranges::sort(expected_piece);
      CHECK(element_ids == expected_piece);
      first += element_ids.size();
    }
    CHECK(first == number_of_elements);
  }
  // Block 0 in 2 x 2 quadrants of 4 elements each, and block 1 (a column of 4
  // elements) in one patch
  const std::vector<std::array<size_t, 2>> column_refinement{{{2, 2}},
                                                             {{0, 2}}};
  const evolution::patches::PatchTable<2> quadrants{
      domain.blocks(), column_refinement, all_fd, 4};
  REQUIRE(quadrants.number_of_patches() == 5);
  CHECK(quadrants.element_ids(0) ==
        std::vector<ElementId<2>>{
            ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 0}}}},
            ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 1}}}},
            ElementId<2>{0, {{SegmentId{2, 1}, SegmentId{2, 0}}}},
            ElementId<2>{0, {{SegmentId{2, 1}, SegmentId{2, 1}}}}});
  CHECK(quadrants.element_ids(4) == initial_element_ids<2>(1, {{0, 2}}));
  // A patch across the blocks: the last 6 elements of block 0 along its
  // Z-curve and the 4 of block 1
  const evolution::patches::PatchTable<2> across{domain.blocks(),
                                                 column_refinement, all_fd, 10};
  REQUIRE(across.number_of_patches() == 2);
  CHECK(across.element_ids(1).size() == 10);
  CHECK(across.element_ids(1).front().block_id() == 0);
  CHECK(across.element_ids(1).back().block_id() == 1);

  // Each kind is split on its own: blocks 0 and 2 have one kind and are split
  // into 2 patches of 2 elements, and block 1 has another kind
  const auto three_blocks = rectilinear_domain<1>(
      Index<1>{3}, std::array<std::vector<double>, 1>{{{0.0, 1.0, 2.0, 3.0}}});
  const auto mesh_5 = mesh<1>(5);
  const auto mesh_6 = mesh<1>(6);
  const evolution::patches::PatchTable<1> by_kind{
      three_blocks.blocks(), std::vector<std::array<size_t, 1>>(3, {{1}}),
      [&](const Element<1>& element) {
        return Kind<1>{Method::FiniteDifference,
                       element.id().block_id() == 1 ? mesh_6 : mesh_5};
      },
      3};
  check_locations(by_kind);
  REQUIRE(by_kind.number_of_patches() == 3);
  CHECK(by_kind.dg_mesh(0) == mesh_5);
  CHECK(by_kind.dg_mesh(1) == mesh_5);
  CHECK(by_kind.dg_mesh(2) == mesh_6);
  CHECK(by_kind.element_ids(0) == initial_element_ids<1>(0, {{1}}));
  CHECK(by_kind.element_ids(1) == initial_element_ids<1>(2, {{1}}));
  CHECK(by_kind.element_ids(2) == initial_element_ids<1>(1, {{1}}));

  CHECK_THROWS_WITH(
      (evolution::patches::PatchTable<2>{domain.blocks(), refinement, all_fd,
                                         0}),
      Catch::Matchers::ContainsSubstring(
          "The maximum number of elements per patch must be positive"));
}

// Without a maximum number of elements, each kind in a partition forms about
// its share of the cost times the patches per partition, at least one, of
// about equal cost, each a consecutive piece of the Z-curve order
void test_automatic_split() {
  const auto domain = two_blocks();
  // 16 elements in block 0 (FD, cost 7^2 = 49 cells each) and 8 in block 1
  // (DG, cost 2.6 * 2^2 = 10.4 each)
  const std::vector<std::array<size_t, 2>> refinement{{{2, 2}}, {{1, 2}}};
  const auto kind_of = [](const Element<2>& element) {
    return element.id().block_id() == 0
               ? Kind<2>{Method::FiniteDifference, mesh<2>(4)}
               : Kind<2>{Method::DiscontinuousGalerkin, mesh<2>(2)};
  };
  // One patch per kind with one patch per partition
  const evolution::patches::PatchTable<2> one{
      domain.blocks(), refinement, kind_of, std::nullopt, std::nullopt, 1,
      nullptr,         false,      1};
  CHECK(one.number_of_patches() == 2);
  CHECK(one.patches_per_partition() == 1);
  // With 4: the FD elements (784 of 867.2) form round(3.6) = 4 patches and
  // the DG elements (83.2) round(0.38), at least 1
  const evolution::patches::PatchTable<2> four{
      domain.blocks(), refinement, kind_of, std::nullopt, std::nullopt, 1,
      nullptr,         false,      4};
  check_locations(four);
  CHECK(four.patches_per_partition() == 4);
  REQUIRE(four.number_of_patches() == 5);
  // Equal costs per element of a kind, so equal pieces
  for (size_t patch = 0; patch < 4; ++patch) {
    CHECK(four.element_ids(patch).size() == 4);
    CHECK(four.method(patch) == Method::FiniteDifference);
  }
  CHECK(four.element_ids(4).size() == 8);
  CHECK(four.method(4) == Method::DiscontinuousGalerkin);
  // With 100, as many patches as elements at most
  const evolution::patches::PatchTable<2> many{
      domain.blocks(), refinement, kind_of, std::nullopt, std::nullopt, 1,
      nullptr,         false,      100};
  check_locations(many);
  CHECK(many.number_of_patches() == 24);
  // An explicit maximum takes precedence
  const evolution::patches::PatchTable<2> explicit_maximum{
      domain.blocks(), refinement, kind_of, 100, std::nullopt, 1,
      nullptr,         false,      4};
  CHECK(explicit_maximum.number_of_patches() == 2);
  test_serialization(four);

  // Elements of different costs in one patch kind (DG patches with several
  // meshes) are cut by cost: 4 elements of cost 2.6 * 2 and 4 of 2.6 * 6 in
  // one 1D block, in 2 patches of about half the cost each
  const auto line = rectilinear_domain<1>(
      Index<1>{1}, std::array<std::vector<double>, 1>{{{0.0, 1.0}}});
  const evolution::patches::PatchTable<1> by_cost{
      line.blocks(),
      std::vector<std::array<size_t, 1>>{{{3}}},
      [&](const Element<1>& element) {
        return Kind<1>{
            Method::DiscontinuousGalerkin,
            element.id().segment_id(0).index() < 4 ? mesh<1>(2) : mesh<1>(6)};
      },
      std::nullopt,
      std::nullopt,
      1,
      nullptr,
      true,
      2};
  check_locations(by_cost);
  REQUIRE(by_cost.number_of_patches() == 2);
  // The cheap elements and the first expensive one (20.8 + 15.6 of 83.2, the
  // middle of the next one is past half the cost), then the rest
  CHECK(by_cost.element_ids(0).size() == 5);
  CHECK(by_cost.element_ids(1).size() == 3);
}

// In 3D, the 8 elements of a block split into 2 patches along the Z-curve
void test_3d() {
  const auto domain = rectilinear_domain<3>(
      Index<3>{1, 1, 1},
      std::array<std::vector<double>, 3>{{{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}}});
  const std::vector<std::array<size_t, 3>> refinement{{{1, 1, 1}}};
  const evolution::patches::PatchTable<3> table{
      domain.blocks(), refinement,
      [](const Element<3>& /*element*/) {
        return Kind<3>{Method::DiscontinuousGalerkin, mesh<3>(4)};
      },
      4};
  check_locations(table);
  REQUIRE(table.number_of_patches() == 2);
  for (size_t patch = 0; patch < 2; ++patch) {
    CAPTURE(patch);
    const auto& element_ids = table.element_ids(patch);
    REQUIRE(element_ids.size() == 4);
    CHECK(std::ranges::is_sorted(element_ids));
    CHECK(std::ranges::any_of(
        std::array{0_st, 1_st, 2_st}, [&](const size_t dim) {
          return std::ranges::all_of(element_ids, [&](const ElementId<3>& id) {
            return id.segment_id(dim) == element_ids.front().segment_id(dim);
          });
        }));
  }
  test_serialization(table);
}

struct Metavariables {
  using component_list = tmpl::list<>;
};

// The patches of each partition run on one node, round-robin over its
// processors
void test_procs() {
  using evolution::patches::patch_procs;
  CHECK(patch_procs({}, 1, {}).empty());
  // Without patches, fewer partitions than nodes are fine
  CHECK(patch_procs({}, 1, {{}, {}}).empty());
  CHECK(patch_procs({}, 1, {{0}, {1}}).empty());
  // One node: round-robin over its processors
  CHECK(patch_procs({0, 0, 0, 0, 0}, 1, {{0, 1, 2}}) ==
        std::vector<size_t>{0, 1, 2, 0, 1});
  // Two nodes (e.g. one per GPU): each partition on its node
  CHECK(patch_procs({0, 0, 1, 1, 0}, 2, {{0, 1, 2}, {3, 4, 5}}) ==
        std::vector<size_t>{0, 1, 3, 4, 2});
  // More partitions than nodes: partition p on node p % 2
  CHECK(patch_procs({0, 1, 2, 3}, 4, {{0, 1, 2}, {3, 4, 5}}) ==
        std::vector<size_t>{0, 3, 1, 4});
  // A partition without patches (e.g. fewer elements than partitions)
  CHECK(patch_procs({0, 0}, 2, {{0, 1, 2}, {3, 4, 5}}) ==
        std::vector<size_t>{0, 1});
  // Nodes without usable processors are skipped
  CHECK(patch_procs({0, 1, 0, 1}, 2, {{}, {3, 5}, {7}}) ==
        std::vector<size_t>{3, 7, 5, 7});
  CHECK(patch_procs({0, 0}, 1, {{}, {3, 5}}) == std::vector<size_t>{3, 5});
  CHECK_THROWS_WITH(
      patch_procs({0}, 1, {{}, {}}),
      Catch::Matchers::ContainsSubstring(
          "All processors of the 2 nodes are ignored, so none can hold the 1 "
          "patches."));
  // Fewer partitions than nodes would leave nodes without patches
  CHECK_THROWS_WITH(
      patch_procs({0, 0}, 1, {{0, 1}, {2, 3}}),
      Catch::Matchers::ContainsSubstring(
          "The patches are in 1 partitions, fewer than the 2 nodes with "
          "processors that may hold patches, so some nodes (GPUs) would hold "
          "no patches. Set Patches.Partitions to Auto or to at least 2."));
  CHECK_THROWS_WITH(patch_procs({0, 1, 0}, 2, {{0}, {1}, {2}}),
                    Catch::Matchers::ContainsSubstring(
                        "The patches are in 2 partitions, fewer than the 3 "
                        "nodes"));

  // The processors of the nodes of a cache, without the ignored ones
  const auto domain = rectilinear_domain<2>(
      Index<2>{1, 1},
      std::array<std::vector<double>, 2>{{{0.0, 1.0}, {0.0, 1.0}}});
  const std::vector<std::array<size_t, 2>> refinement(1, {{1, 1}});
  const auto all_fd = [](const Element<2>& /*element*/) {
    return Kind<2>{Method::FiniteDifference, mesh<2>(4)};
  };
  const evolution::patches::PatchTable<2> table{domain.blocks(), refinement,
                                                all_fd, 1};
  REQUIRE(table.number_of_patches() == 4);
  CHECK(table != evolution::patches::PatchTable<2>{domain.blocks(), refinement,
                                                   all_fd, 2});
  test_serialization(table);
  // Two nodes with two processors each
  // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDelete)
  const Parallel::GlobalCache<Metavariables> cache{
      tuples::TaggedTuple<>{}, tuples::TaggedTuple<>{},
      std::vector<size_t>{2, 2}, 0, 0};
  // One partition: an error with two nodes that may hold patches...
  CHECK_THROWS_WITH(table.procs(cache, {}),
                    Catch::Matchers::ContainsSubstring(
                        "The patches are in 1 partitions, fewer than the 2 "
                        "nodes"));
  CHECK_THROWS_WITH(table.procs(cache, {1}),
                    Catch::Matchers::ContainsSubstring(
                        "The patches are in 1 partitions, fewer than the 2 "
                        "nodes"));
  // ...but fine if only one node may hold them
  CHECK(table.procs(cache, {0, 1}) == std::vector<size_t>{2, 3, 2, 3});
  // Two partitions (left and right column), one per node
  const evolution::patches::PatchTable<2> two_partitions{
      domain.blocks(), refinement, all_fd, 1, std::nullopt, 2};
  CHECK(two_partitions.number_of_partitions() == 2);
  CHECK(two_partitions.partition_costs() == std::vector<double>{98.0, 98.0});
  // The 4 elements have 4 faces between them, 2 between the partitions
  CHECK(two_partitions.neighbor_pairs() == std::array<size_t, 2>{8, 4});
  CHECK(partition_summary(two_partitions) ==
        "Patches: 4 in 2 partitions, costs relative to their mean: 1.000 "
        "1.000, 50.0% of the neighbor pairs between partitions");
  CHECK(two_partitions.procs(cache, {}) == std::vector<size_t>{0, 1, 2, 3});
  CHECK(two_partitions.procs(cache, {1}) == std::vector<size_t>{0, 0, 2, 3});
}

// With `multi_mesh_dg_patches`, DG elements whose meshes differ only in their
// extents share patches, with their slots sorted by mesh
void test_multi_mesh() {
  const auto domain = two_blocks();
  const std::vector<std::array<size_t, 2>> refinement(2, {{1, 1}});
  const auto mesh_a = mesh<2>(4);
  const Mesh<2> mesh_b{
      {{4, 5}}, Spectral::Basis::Legendre, Spectral::Quadrature::GaussLobatto};
  const auto mesh_c = mesh<2>(6);
  const Mesh<2> chebyshev{4, Spectral::Basis::Chebyshev,
                          Spectral::Quadrature::GaussLobatto};
  // Block 0 in FD patches; in block 1 (DG) the lower left element has mesh c,
  // the lower right mesh a, the upper left mesh b and the upper right a
  // Chebyshev basis
  const auto patch_kind = [&](const Element<2>& element) {
    if (element.id().block_id() == 0) {
      return Kind<2>{Method::FiniteDifference, mesh_c};
    }
    const size_t x = element.id().segment_id(0).index();
    const size_t y = element.id().segment_id(1).index();
    if (y == 0) {
      return Kind<2>{Method::DiscontinuousGalerkin, x == 0 ? mesh_c : mesh_a};
    }
    return Kind<2>{Method::DiscontinuousGalerkin, x == 0 ? mesh_b : chebyshev};
  };
  const evolution::patches::PatchTable<2> single{domain.blocks(), refinement,
                                                 patch_kind};
  CHECK(single.number_of_patches() == 5);
  for (size_t patch = 0; patch < 5; ++patch) {
    CHECK_FALSE(single.has_several_meshes(patch));
  }
  const evolution::patches::PatchTable<2> table{
      domain.blocks(), refinement, patch_kind, std::nullopt,
      std::nullopt,    1,          nullptr,    true};
  // FD (block 0), the Legendre DG elements, the Chebyshev element
  REQUIRE(table.number_of_patches() == 3);
  check_locations(table);
  CHECK_FALSE(table.has_several_meshes(0));
  CHECK(table.dg_mesh(0) == mesh_c);
  CHECK(table.has_several_meshes(1));
  CHECK_FALSE(table.has_several_meshes(2));
  CHECK(table.dg_mesh(2) == chebyshev);
  CHECK(table.method(1) == Method::DiscontinuousGalerkin);
  // Sorted by points: a (16), b (20), c (36)
  CHECK(table.element_ids(1) ==
        std::vector<ElementId<2>>{
            ElementId<2>{1, {{SegmentId{1, 1}, SegmentId{1, 0}}}},
            ElementId<2>{1, {{SegmentId{1, 0}, SegmentId{1, 1}}}},
            ElementId<2>{1, {{SegmentId{1, 0}, SegmentId{1, 0}}}}});
  CHECK(table.dg_mesh(1, 0) == mesh_a);
  CHECK(table.dg_mesh(1, 1) == mesh_b);
  CHECK(table.dg_mesh(1, 2) == mesh_c);
  CHECK(table.dg_mesh(2, 0) == chebyshev);
  CHECK(table.dg_mesh(0, 3) == mesh_c);
  CHECK_THROWS_WITH(table.dg_mesh(1),
                    Catch::Matchers::ContainsSubstring(
                        "have different DG meshes, so the patch has no DG "
                        "mesh"));
  CHECK(serialize_and_deserialize(table) == table);
  CHECK(table != single);
  // Split into one element per DG patch, each patch has the mesh of its
  // element
  const evolution::patches::PatchTable<2> split{
      domain.blocks(), refinement, patch_kind, std::nullopt, 1, 1,
      nullptr,         true};
  check_locations(split);
  for (size_t patch = 0; patch < split.number_of_patches(); ++patch) {
    if (split.method(patch) == Method::DiscontinuousGalerkin) {
      REQUIRE(split.element_ids(patch).size() == 1);
      CHECK_FALSE(split.has_several_meshes(patch));
      CHECK(split.dg_mesh(patch) == patch_kind(domain::create_initial_element(
                                                   split.element_ids(patch)[0],
                                                   domain.blocks(), refinement))
                                        .dg_mesh);
    }
  }
  // Pieces of several meshes keep the step ratio of their kind
  const auto halved_step_kind = [&](const Element<2>& element) {
    Kind<2> kind = patch_kind(element);
    kind.step_ratio = 2;
    return kind;
  };
  const evolution::patches::PatchTable<2> halved_steps{
      domain.blocks(), refinement, halved_step_kind, std::nullopt, 2, 1,
      nullptr,         true};
  for (size_t patch = 0; patch < halved_steps.number_of_patches(); ++patch) {
    CHECK(halved_steps.step_ratio(patch) == 2);
  }
  // A layout isn't supported yet
  CHECK_THROWS_WITH(
      (evolution::patches::PatchTable<2>{domain.blocks(), refinement,
                                         patch_kind, std::nullopt, std::nullopt,
                                         1, &table, true}),
      Catch::Matchers::ContainsSubstring("don't support a layout"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.PatchTable", "[Evolution][Unit]") {
  test_kinds();
  test_multi_mesh();
  test_split();
  test_automatic_split();
  test_3d();
  test_procs();
}
