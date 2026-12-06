// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "DataStructures/Index.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Domain.hpp"
#include "Domain/DomainHelpers.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Structure/ZCurve.hpp"
#include "Evolution/DgSubcell/FdPatch/PatchTable.hpp"
#include "Evolution/DgSubcell/StartsOnSubcellGrid.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/DataBox/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/Literals.hpp"

namespace {
using evolution::dg::subcell::fd_patch::patch_table;

// Every element of the domain is in a patch exactly when it starts on the
// subcell grid, and its location matches its position in the patch.
template <size_t Dim>
void check_consistency(
    const evolution::patches::PatchTable<Dim>& patches,
    const Domain<Dim>& domain,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    const std::vector<size_t>& only_dg_block_ids,
    const bool subcell_enabled_at_external_boundary) {
  size_t number_of_fd_elements = 0;
  for (const auto& element_id :
       initial_element_ids(initial_refinement_levels)) {
    const auto element = domain::create_initial_element(
        element_id, domain.blocks(), initial_refinement_levels);
    const auto dg_mesh = domain::create_initial_mesh(
        initial_extents, element, Spectral::Basis::Legendre,
        Spectral::Quadrature::GaussLobatto);
    const bool is_fd = evolution::dg::subcell::starts_on_subcell_grid(
        element, dg_mesh, only_dg_block_ids,
        subcell_enabled_at_external_boundary);
    const auto location = patches.location(element_id);
    CHECK(location.has_value() == is_fd);
    if (location.has_value()) {
      ++number_of_fd_elements;
      CHECK(patches.element_ids(location->patch).at(location->slot) ==
            element_id);
      CHECK(patches.dg_mesh(location->patch) == dg_mesh);
    }
  }
  CHECK(patches.number_of_elements() == number_of_fd_elements);
  CHECK(patches.number_of_elements_outside_patches() ==
        initial_element_ids(initial_refinement_levels).size() -
            number_of_fd_elements);
  for (size_t patch = 0; patch < patches.number_of_patches(); ++patch) {
    const auto& element_ids = patches.element_ids(patch);
    CHECK_FALSE(element_ids.empty());
    // In the order of the blocks
    CHECK(std::is_sorted(
        element_ids.begin(), element_ids.end(),
        [](const ElementId<Dim>& lhs, const ElementId<Dim>& rhs) {
          return lhs.block_id() < rhs.block_id();
        }));
  }
  test_serialization(patches);
  test_copy_semantics(patches);
}

// 3x3 blocks with DG-only outer blocks, mimicking the BNS cubes surrounded by
// DG-only wedges: only the interior elements of the central block are FD.
void test_dg_only_surrounding_blocks() {
  const auto domain = rectilinear_domain<2>(
      Index<2>{3, 3}, std::array<std::vector<double>, 2>{
                          {{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 2.0, 3.0}}});
  const std::vector<std::array<size_t, 2>> refinement(9, {{2, 2}});
  const std::vector<std::array<size_t, 2>> extents(9, {{5, 5}});
  const std::vector<size_t> only_dg_block_ids{0, 1, 2, 3, 5, 6, 7, 8};
  const auto patches = patch_table<2>(domain.blocks(), refinement, extents,
                                      Spectral::Quadrature::GaussLobatto,
                                      only_dg_block_ids, true);
  REQUIRE(patches.number_of_patches() == 1);
  CHECK(patches.dg_mesh(0) == Mesh<2>{5, Spectral::Basis::Legendre,
                                      Spectral::Quadrature::GaussLobatto});
  const std::vector<ElementId<2>> expected_element_ids{
      ElementId<2>{4, {{SegmentId{2, 1}, SegmentId{2, 1}}}},
      ElementId<2>{4, {{SegmentId{2, 1}, SegmentId{2, 2}}}},
      ElementId<2>{4, {{SegmentId{2, 2}, SegmentId{2, 1}}}},
      ElementId<2>{4, {{SegmentId{2, 2}, SegmentId{2, 2}}}}};
  CHECK(patches.element_ids(0) == expected_element_ids);
  for (size_t slot = 0; slot < expected_element_ids.size(); ++slot) {
    CHECK(patches.location(expected_element_ids[slot]) ==
          evolution::patches::PatchTable<2>::Location{0, slot});
  }
  CHECK_FALSE(
      patches.location(ElementId<2>{4, {{SegmentId{2, 0}, SegmentId{2, 1}}}})
          .has_value());
  CHECK_FALSE(
      patches.location(ElementId<2>{0, {{SegmentId{2, 1}, SegmentId{2, 1}}}})
          .has_value());
  check_consistency(patches, domain, refinement, extents, only_dg_block_ids,
                    true);
}

// Without DG-only blocks, elements on the external boundary are FD only if
// subcell is enabled there.
void test_external_boundary() {
  const auto domain = rectilinear_domain<2>(
      Index<2>{3, 3}, std::array<std::vector<double>, 2>{
                          {{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 2.0, 3.0}}});
  const std::vector<std::array<size_t, 2>> refinement(9, {{1, 1}});
  const std::vector<std::array<size_t, 2>> extents(9, {{4, 4}});
  for (const bool enabled_at_external_boundary : {true, false}) {
    CAPTURE(enabled_at_external_boundary);
    const auto patches = patch_table<2>(domain.blocks(), refinement, extents,
                                        Spectral::Quadrature::GaussLobatto, {},
                                        enabled_at_external_boundary);
    // All FD elements in one patch, across the blocks
    CHECK(patches.number_of_patches() == 1);
    // 4 elements per block. Without subcell at the external boundary, corner
    // blocks keep 1 element, edge blocks 2 and the central block 4.
    CHECK(patches.number_of_elements() ==
          (enabled_at_external_boundary ? 36 : 16));
    check_consistency(patches, domain, refinement, extents, {},
                      enabled_at_external_boundary);
  }
}

// A block that isn't DG-only but whose elements all border DG-only blocks gets
// no patch.
void test_block_without_fd_elements() {
  const auto domain = rectilinear_domain<1>(
      Index<1>{3}, std::array<std::vector<double>, 1>{{{0.0, 1.0, 2.0, 3.0}}});
  const std::vector<std::array<size_t, 1>> refinement(3, {{0}});
  const std::vector<std::array<size_t, 1>> extents(3, {{5}});
  const std::vector<size_t> only_dg_block_ids{0, 2};
  const auto patches = patch_table<1>(domain.blocks(), refinement, extents,
                                      Spectral::Quadrature::GaussLobatto,
                                      only_dg_block_ids, true);
  CHECK(patches.number_of_patches() == 0);
  CHECK(patches.number_of_elements() == 0);
  check_consistency(patches, domain, refinement, extents, only_dg_block_ids,
                    true);
}

// The FD elements of several blocks split into several patches: each patch is
// a consecutive piece of the order of the blocks and their Z-curves, the pieces
// differ in size by at most one, and a patch keeps the order of the blocks and
// of `initial_element_ids()`.
void test_split_blocks() {
  const auto domain = rectilinear_domain<2>(
      Index<2>{2, 1},
      std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0}, {0.0, 1.0}}});
  // 16 elements in block 0, 8 in block 1
  const std::vector<std::array<size_t, 2>> refinement{{{2, 2}}, {{1, 2}}};
  const std::vector<std::array<size_t, 2>> extents(2, {{4, 4}});
  // The order of the FD elements along the Z-curves of the blocks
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
    const auto patches = patch_table<2>(domain.blocks(), refinement, extents,
                                        Spectral::Quadrature::GaussLobatto, {},
                                        true, max_elements);
    check_consistency(patches, domain, refinement, extents, {}, true);
    const size_t expected_number_of_patches =
        (number_of_elements + max_elements - 1) / max_elements;
    REQUIRE(patches.number_of_patches() == expected_number_of_patches);
    size_t first = 0;
    for (size_t patch = 0; patch < patches.number_of_patches(); ++patch) {
      CAPTURE(patch);
      const auto& element_ids = patches.element_ids(patch);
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
  // elements, conforming to block 0) in one patch
  const auto quadrants =
      patch_table<2>(domain.blocks(), {{{2, 2}}, {{0, 2}}}, extents,
                     Spectral::Quadrature::GaussLobatto, {}, true, 4);
  REQUIRE(quadrants.number_of_patches() == 5);
  CHECK(quadrants.element_ids(0) ==
        std::vector<ElementId<2>>{
            ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 0}}}},
            ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 1}}}},
            ElementId<2>{0, {{SegmentId{2, 1}, SegmentId{2, 0}}}},
            ElementId<2>{0, {{SegmentId{2, 1}, SegmentId{2, 1}}}}});
  CHECK(quadrants.element_ids(4) ==
        std::vector<ElementId<2>>{
            ElementId<2>{1, {{SegmentId{0, 0}, SegmentId{2, 0}}}},
            ElementId<2>{1, {{SegmentId{0, 0}, SegmentId{2, 1}}}},
            ElementId<2>{1, {{SegmentId{0, 0}, SegmentId{2, 2}}}},
            ElementId<2>{1, {{SegmentId{0, 0}, SegmentId{2, 3}}}}});
  // A patch across the blocks: the last quadrant of block 0 and block 1
  const auto across =
      patch_table<2>(domain.blocks(), {{{2, 2}}, {{0, 2}}}, extents,
                     Spectral::Quadrature::GaussLobatto, {}, true, 10);
  REQUIRE(across.number_of_patches() == 2);
  CHECK(across.element_ids(1).size() == 10);
  CHECK(across.element_ids(1).front().block_id() == 0);
  CHECK(across.element_ids(1).back().block_id() == 1);
  CHECK_THROWS_WITH(
      (patch_table<2>(domain.blocks(), refinement, extents,
                      Spectral::Quadrature::GaussLobatto, {}, true, 0)),
      Catch::Matchers::ContainsSubstring(
          "The maximum number of elements per patch must be positive"));
}

// The elements are divided into partitions of about equal cost by recursive
// coordinate bisection before they form patches
void test_partitions() {
  // Two blocks [0, 1] x [0, 1] and [1, 2] x [0, 1] of 4 x 4 FD elements each
  const auto domain = rectilinear_domain<2>(
      Index<2>{2, 1},
      std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0}, {0.0, 1.0}}});
  const std::vector<std::array<size_t, 2>> refinement(2, {{2, 2}});
  const std::vector<std::array<size_t, 2>> extents(2, {{4, 4}});
  const auto make_table = [&](const std::optional<size_t>& max_elements,
                              const size_t number_of_partitions) {
    return patch_table<2>(domain.blocks(), refinement, extents,
                          Spectral::Quadrature::GaussLobatto, {}, true,
                          max_elements, false, false, {}, std::nullopt,
                          number_of_partitions);
  };
  // One partition is the table without partitions
  const auto one = make_table(std::nullopt, 1);
  CHECK(one == patch_table<2>(domain.blocks(), refinement, extents,
                              Spectral::Quadrature::GaussLobatto, {}, true));
  CHECK(one.number_of_patches() == 1);
  CHECK(one.partition_costs() == std::vector<double>{32.0 * 49.0});
  // 4 x 3 pairs of neighbors in each direction in each block, and 4 between
  // the blocks, each counted from both sides
  CHECK(one.neighbor_pairs() == std::array<size_t, 2>{104, 0});

  // Two partitions: cut in x (in which the centers spread the most) between
  // the blocks
  const auto two = make_table(std::nullopt, 2);
  check_consistency(two, domain, refinement, extents, {}, true);
  REQUIRE(two.number_of_patches() == 2);
  for (size_t patch = 0; patch < 2; ++patch) {
    CHECK(two.partition(patch) == patch);
    CHECK(two.element_ids(patch).size() == 16);
    for (const auto& element_id : two.element_ids(patch)) {
      CHECK(element_id.block_id() == patch);
    }
  }
  CHECK(two.partition_costs() == std::vector<double>{16.0 * 49.0, 16.0 * 49.0});
  CHECK(two.neighbor_pairs() == std::array<size_t, 2>{104, 8});
  CHECK(partition_summary(two) ==
        "Patches: 2 in 2 partitions, costs relative to their mean: 1.000 "
        "1.000, 7.7% of the neighbor pairs between partitions");
  CHECK(two != one);

  // Four partitions: strips of 2 columns of elements
  const auto four = make_table(std::nullopt, 4);
  check_consistency(four, domain, refinement, extents, {}, true);
  REQUIRE(four.number_of_patches() == 4);
  for (size_t patch = 0; patch < 4; ++patch) {
    CHECK(four.partition(patch) == patch);
    REQUIRE(four.element_ids(patch).size() == 8);
    for (const auto& element_id : four.element_ids(patch)) {
      CHECK(2 * element_id.block_id() + element_id.segment_id(0).index() / 2 ==
            patch);
    }
  }
  // Three partitions of 10 or 11 elements, as equal as possible
  const auto three = make_table(std::nullopt, 3);
  check_consistency(three, domain, refinement, extents, {}, true);
  REQUIRE(three.number_of_patches() == 3);
  for (size_t patch = 0; patch < 3; ++patch) {
    CHECK(three.element_ids(patch).size() >= 10);
    CHECK(three.element_ids(patch).size() <= 11);
  }

  // Patches don't cross partitions: each partition of 16 elements is split
  // into 4 patches of at most 5 elements
  const auto split = make_table(5, 2);
  check_consistency(split, domain, refinement, extents, {}, true);
  REQUIRE(split.number_of_patches() == 8);
  for (size_t patch = 0; patch < 8; ++patch) {
    CHECK(split.partition(patch) == patch / 4);
    CHECK(split.element_ids(patch).size() == 4);
    for (const auto& element_id : split.element_ids(patch)) {
      CHECK(element_id.block_id() == patch / 4);
    }
  }
  CHECK_THROWS_WITH(make_table(std::nullopt, 0),
                    Catch::Matchers::ContainsSubstring(
                        "The number of partitions must be positive"));

  // Cuts between columns of elements: a block of 32 columns of 2 elements in
  // 3 partitions. The first cut of equal cost would be after 21 elements, in
  // the middle of a column, so it moves to the column's lower side (a change
  // of 1/64 of the cost, less than 2%), and the rest is cut in half.
  const auto strip = rectilinear_domain<2>(
      Index<2>{1, 1},
      std::array<std::vector<double>, 2>{{{0.0, 2.0}, {0.0, 1.0}}});
  const std::vector<std::array<size_t, 2>> strip_refinement{{{5, 1}}};
  const std::vector<std::array<size_t, 2>> strip_extents{{{4, 4}}};
  const auto columns =
      patch_table<2>(strip.blocks(), strip_refinement, strip_extents,
                     Spectral::Quadrature::GaussLobatto, {}, true, std::nullopt,
                     false, false, {}, std::nullopt, 3);
  REQUIRE(columns.number_of_patches() == 3);
  CHECK(columns.element_ids(0).size() == 20);
  CHECK(columns.element_ids(1).size() == 22);
  CHECK(columns.element_ids(2).size() == 22);
  for (size_t patch = 0; patch < 3; ++patch) {
    for (const auto& element_id : columns.element_ids(patch)) {
      const size_t column = element_id.segment_id(0).index();
      CHECK((column < 10 ? 0_st : (column < 21 ? 1_st : 2_st)) == patch);
    }
  }
}

// Elements that may use subcell held on DG where the DG patches support them
void test_reassign() {
  using evolution::dg::subcell::fd_patch::reassign;
  using evolution::patches::Method;
  // Three blocks [0, 1], [1, 2] and [2, 3] (x) times [0, 1] (y) of 4 x 4
  // elements each. The last block is DG-only, so the elements of the middle
  // block next to it never use subcell either: they are in a DG patch with
  // the same mesh as the FD patch of the others.
  const auto domain = rectilinear_domain<2>(
      Index<2>{3, 1},
      std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0}}});
  const std::vector<std::array<size_t, 2>> refinement(3, {{2, 2}});
  const std::vector<std::array<size_t, 2>> extents(3, {{4, 4}});
  const std::vector<std::unordered_set<Direction<2>>> all_boundaries(
      3, std::unordered_set<Direction<2>>{
             Direction<2>::lower_xi(), Direction<2>::upper_xi(),
             Direction<2>::lower_eta(), Direction<2>::upper_eta()});
  const auto make_initial = [&](const bool subcell_at_external_boundary) {
    return patch_table<2>(domain.blocks(), refinement, extents,
                          Spectral::Quadrature::GaussLobatto, {2},
                          subcell_at_external_boundary, std::nullopt, false,
                          true, all_boundaries);
  };
  const auto initial = make_initial(true);
  REQUIRE(initial.number_of_patches() == 2);
  CHECK(initial.method(0) == Method::FiniteDifference);
  CHECK(initial.method(1) == Method::DiscontinuousGalerkin);
  CHECK(initial.element_ids(0).size() == 28);
  CHECK(initial.element_ids(1).size() == 20);
  const auto id = [](const size_t block, const size_t x, const size_t y) {
    return ElementId<2>{block, {{SegmentId{2, x}, SegmentId{2, y}}}};
  };
  const auto method_of = [](const auto& table, const ElementId<2>& element) {
    return table.method(table.location(element)->patch);
  };
  CHECK(reassign(initial, domain.blocks(), refinement, {}) == initial);
  // An interior element, an element at the external boundary, and one whose
  // FD neighbor is in the other block
  const auto reassigned = reassign(initial, domain.blocks(), refinement,
                                   {id(0, 1, 1), id(0, 2, 0), id(0, 3, 2)});
  REQUIRE(reassigned.number_of_patches() == 2);
  CHECK(method_of(reassigned, id(0, 1, 1)) == Method::DiscontinuousGalerkin);
  CHECK(method_of(reassigned, id(0, 2, 0)) == Method::FiniteDifference);
  CHECK(method_of(reassigned, id(0, 3, 2)) == Method::FiniteDifference);
  CHECK(method_of(reassigned, id(0, 2, 1)) == Method::FiniteDifference);
  CHECK(reassigned.element_ids(0).size() == 27);
  CHECK(reassigned.element_ids(1).size() == 21);
  CHECK(reassigned.number_of_elements() == 48);
  // Two neighbors across the blocks support each other
  const auto pair = reassign(initial, domain.blocks(), refinement,
                             {id(0, 3, 2), id(1, 0, 2)});
  CHECK(method_of(pair, id(0, 3, 2)) == Method::DiscontinuousGalerkin);
  CHECK(method_of(pair, id(1, 0, 2)) == Method::DiscontinuousGalerkin);
  // All elements that may use subcell: all but those at the external
  // boundaries and next to the FD ones there
  const auto all =
      reassign(initial, domain.blocks(), refinement,
               {initial.element_ids(0).begin(), initial.element_ids(0).end()});
  CHECK(all.number_of_patches() == 2);
  CHECK(all.element_ids(0).size() + all.element_ids(1).size() == 48);

  // The elements at the external boundaries are outside patches, so every
  // element that may use subcell has a neighbor outside patches and stays FD
  const auto with_outside = make_initial(false);
  CHECK(with_outside.number_of_elements_outside_patches() > 0);
  CHECK(reassign(with_outside, domain.blocks(), refinement, {id(0, 2, 1)}) ==
        with_outside);
  // Without a DG patch of their mesh the elements stay FD
  const auto only_fd =
      patch_table<2>(domain.blocks(), refinement, extents,
                     Spectral::Quadrature::GaussLobatto, {}, true);
  REQUIRE(only_fd.number_of_patches() == 1);
  CHECK(reassign(only_fd, domain.blocks(), refinement, {id(0, 1, 1)}) ==
        only_fd);
}

// Elements with different DG meshes are in different patches, numbered by
// the first element with each mesh
void test_different_meshes() {
  const auto domain = rectilinear_domain<1>(
      Index<1>{3}, std::array<std::vector<double>, 1>{{{0.0, 1.0, 2.0, 3.0}}});
  const std::vector<std::array<size_t, 1>> refinement(3, {{1}});
  const std::vector<std::array<size_t, 1>> extents{{{5}}, {{6}}, {{5}}};
  for (const std::optional<size_t> max_elements :
       {std::optional<size_t>{}, std::optional<size_t>{3}}) {
    const auto patches = patch_table<1>(domain.blocks(), refinement, extents,
                                        Spectral::Quadrature::GaussLobatto, {},
                                        true, max_elements);
    check_consistency(patches, domain, refinement, extents, {}, true);
    const Mesh<1> mesh_5{5, Spectral::Basis::Legendre,
                         Spectral::Quadrature::GaussLobatto};
    const Mesh<1> mesh_6{6, Spectral::Basis::Legendre,
                         Spectral::Quadrature::GaussLobatto};
    if (max_elements.has_value()) {
      // Blocks 0 and 2 in 2 patches of 2, block 1 in one
      REQUIRE(patches.number_of_patches() == 3);
      CHECK(patches.dg_mesh(0) == mesh_5);
      CHECK(patches.dg_mesh(1) == mesh_5);
      CHECK(patches.dg_mesh(2) == mesh_6);
      CHECK(patches.element_ids(0).front().block_id() == 0);
      CHECK(patches.element_ids(1).front().block_id() == 2);
    } else {
      REQUIRE(patches.number_of_patches() == 2);
      CHECK(patches.dg_mesh(0) == mesh_5);
      CHECK(patches.dg_mesh(1) == mesh_6);
      CHECK(patches.element_ids(0).size() == 4);
      CHECK(patches.element_ids(1).size() == 2);
    }
  }
}

// With `dg_patches`, the elements that never use subcell (in or bordering a
// DG-only block) without external boundaries whose neighbors never use
// subcell either or are FD elements in the same block go into DG patches. In
// the 3x3 blocks of `test_dg_only_surrounding_blocks` (12x12 elements), these
// are the elements of the outer blocks except the 44 on the external boundary,
// and the 12 border elements of the central block, 8 of which border its 4 FD
// elements.
void test_dg_patches() {
  const auto domain = rectilinear_domain<2>(
      Index<2>{3, 3}, std::array<std::vector<double>, 2>{
                          {{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 2.0, 3.0}}});
  const std::vector<std::array<size_t, 2>> refinement(9, {{2, 2}});
  const std::vector<std::array<size_t, 2>> extents(9, {{5, 5}});
  const std::vector<size_t> only_dg_block_ids{0, 1, 2, 3, 5, 6, 7, 8};
  const Mesh<2> mesh{5, Spectral::Basis::Legendre,
                     Spectral::Quadrature::GaussLobatto};
  const auto patches = patch_table<2>(
      domain.blocks(), refinement, extents, Spectral::Quadrature::GaussLobatto,
      only_dg_block_ids, true, std::nullopt, false, true);
  // The FD patch is unchanged, numbered by its first element (in block 4),
  // after the DG patch (from block 0)
  REQUIRE(patches.number_of_patches() == 2);
  CHECK(patches.method(0) == evolution::patches::Method::DiscontinuousGalerkin);
  CHECK(patches.method(1) == evolution::patches::Method::FiniteDifference);
  CHECK(patches.dg_mesh(0) == mesh);
  CHECK(patches.dg_mesh(1) == mesh);
  CHECK(patches.element_ids(0).size() == 128 - 44 + 12);
  CHECK(patches.element_ids(1).size() == 4);
  CHECK(patches.number_of_elements_outside_patches() == 44);
  const auto never_fd = [&](const Element<2>& element) {
    return not evolution::dg::subcell::subcell_allowed_in_element(
        element, mesh, only_dg_block_ids);
  };
  for (const auto& element_id : patches.element_ids(0)) {
    const auto element =
        domain::create_initial_element(element_id, domain.blocks(), refinement);
    CHECK(never_fd(element));
    CHECK(element.external_boundaries().empty());
    for (const auto& [direction, neighbors] : element.neighbors()) {
      for (const auto& neighbor : neighbors) {
        const auto location = patches.location(neighbor);
        CHECK((never_fd(domain::create_initial_element(
                   neighbor, domain.blocks(), refinement)) or
               (location.has_value() and location->patch == 1)));
      }
    }
  }
  // In a DG patch
  CHECK(patches.location(ElementId<2>{1, {{SegmentId{2, 0}, SegmentId{2, 1}}}})
            .has_value());
  // Borders the central block, whose elements next to it never use subcell
  CHECK(patches.location(ElementId<2>{1, {{SegmentId{2, 1}, SegmentId{2, 3}}}})
            .has_value());
  // A corner of the central block, next to DG-only blocks and its border
  // elements
  CHECK(patches.location(ElementId<2>{4, {{SegmentId{2, 0}, SegmentId{2, 0}}}})
            .has_value());
  // Borders an FD element of the central block
  CHECK(patches.location(ElementId<2>{4, {{SegmentId{2, 1}, SegmentId{2, 0}}}})
            .has_value());
  // On the external boundary
  CHECK_FALSE(
      patches.location(ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 1}}}})
          .has_value());
  test_serialization(patches);

  // With boundary conditions that DG patches support on all external
  // boundaries, the 44 elements on them go into the DG patch too
  const std::unordered_set<Direction<2>> all_directions{
      Direction<2>::lower_xi(), Direction<2>::upper_xi(),
      Direction<2>::lower_eta(), Direction<2>::upper_eta()};
  const auto all_supported = patch_table<2>(
      domain.blocks(), refinement, extents, Spectral::Quadrature::GaussLobatto,
      only_dg_block_ids, true, std::nullopt, false, true,
      std::vector<std::unordered_set<Direction<2>>>(9, all_directions));
  REQUIRE(all_supported.number_of_patches() == 2);
  CHECK(all_supported.element_ids(0).size() == 128 + 12);
  CHECK(all_supported.number_of_elements_outside_patches() == 0);
  CHECK(all_supported
            .location(ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 1}}}})
            .has_value());
  // Only on the lower xi boundary of block 0: the elements there without
  // other external boundaries
  std::vector<std::unordered_set<Direction<2>>> lower_xi_of_block_0(9);
  lower_xi_of_block_0[0].insert(Direction<2>::lower_xi());
  const auto some_supported = patch_table<2>(
      domain.blocks(), refinement, extents, Spectral::Quadrature::GaussLobatto,
      only_dg_block_ids, true, std::nullopt, false, true, lower_xi_of_block_0);
  CHECK(some_supported.element_ids(0).size() == 96 + 3);
  CHECK(some_supported
            .location(ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 1}}}})
            .has_value());
  // Also on the lower eta boundary
  CHECK_FALSE(
      some_supported
          .location(ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 0}}}})
          .has_value());

  // FD neighbors in other blocks aren't supported: in three blocks of one
  // element each, the first DG-only, the element of the second never uses
  // subcell and borders the FD element of the third
  {
    const auto three_blocks = rectilinear_domain<2>(
        Index<2>{3, 1},
        std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0}}});
    const auto in_three_blocks = patch_table<2>(
        three_blocks.blocks(), std::vector<std::array<size_t, 2>>(3, {{0, 0}}),
        std::vector<std::array<size_t, 2>>(3, {{5, 5}}),
        Spectral::Quadrature::GaussLobatto, {0}, true, std::nullopt, false,
        true, std::vector<std::unordered_set<Direction<2>>>(3, all_directions));
    REQUIRE(in_three_blocks.number_of_patches() == 2);
    CHECK(in_three_blocks.location(ElementId<2>{0})->patch == 0);
    CHECK(in_three_blocks.method(0) ==
          evolution::patches::Method::DiscontinuousGalerkin);
    CHECK_FALSE(in_three_blocks.location(ElementId<2>{1}).has_value());
    CHECK(in_three_blocks.location(ElementId<2>{2})->patch == 1);
    CHECK(in_three_blocks.method(1) ==
          evolution::patches::Method::FiniteDifference);
  }
}

template <bool EnabledAtExternalBoundary>
struct Metavariables {
  struct SubcellOptions {
    static constexpr bool subcell_enabled_at_external_boundary =
        EnabledAtExternalBoundary;
  };
};

void test_tag() {
  TestHelpers::db::test_simple_tag<
      evolution::dg::subcell::fd_patch::Tags::PatchTable<1>>("PatchTable");
  const auto make_interval = [](const bool periodic) {
    return std::make_unique<domain::creators::Interval>(
        std::array{0.0}, std::array{1.0}, std::array{size_t{2}},
        std::array{size_t{5}}, std::array{periodic});
  };
  using tag = evolution::dg::subcell::fd_patch::Tags::PatchTable<1>;
  // Periodic: no external boundaries, so all 4 elements are FD.
  CHECK(tag::create_from_options<Metavariables<false>>(
            make_interval(true), std::nullopt,
            Spectral::Quadrature::GaussLobatto, false, std::nullopt,
            std::nullopt, false, std::nullopt)
            .number_of_elements() == 4);
  // The 2 elements at the ends are on the external boundary.
  CHECK(tag::create_from_options<Metavariables<false>>(
            make_interval(false), std::nullopt,
            Spectral::Quadrature::GaussLobatto, false, std::nullopt,
            std::nullopt, false, std::nullopt)
            .number_of_elements() == 2);
  CHECK(tag::create_from_options<Metavariables<true>>(
            make_interval(false), std::nullopt,
            Spectral::Quadrature::GaussLobatto, false, std::nullopt,
            std::nullopt, false, std::nullopt)
            .number_of_elements() == 4);
  // Split into patches of at most 3 elements
  CHECK(tag::create_from_options<Metavariables<true>>(
            make_interval(false), std::nullopt,
            Spectral::Quadrature::GaussLobatto, false, 3, std::nullopt, false,
            std::nullopt)
            .number_of_patches() == 2);
  // The other elements may avoid the processors of the patches
  CHECK_FALSE(tag::create_from_options<Metavariables<true>>(
                  make_interval(false), std::nullopt,
                  Spectral::Quadrature::GaussLobatto, false, std::nullopt,
                  std::nullopt, false, std::nullopt)
                  .dedicated_procs());
  const auto dedicated = tag::create_from_options<Metavariables<true>>(
      make_interval(false), std::nullopt, Spectral::Quadrature::GaussLobatto,
      false, std::nullopt, std::nullopt, true, std::nullopt);
  CHECK(dedicated.dedicated_procs());
  test_serialization(dedicated);
  // DG patches of the DG-only interval without external boundaries
  const auto with_dg_patches = tag::create_from_options<Metavariables<true>>(
      make_interval(true), std::vector<std::string>{"Interval"},
      Spectral::Quadrature::GaussLobatto, true, std::nullopt, std::nullopt,
      false, std::nullopt);
  REQUIRE(with_dg_patches.number_of_patches() == 1);
  CHECK(with_dg_patches.method(0) ==
        evolution::patches::Method::DiscontinuousGalerkin);
  CHECK(with_dg_patches.number_of_elements() == 4);
  // The DG patches split on their own
  const auto split_dg_patches = tag::create_from_options<Metavariables<true>>(
      make_interval(true), std::vector<std::string>{"Interval"},
      Spectral::Quadrature::GaussLobatto, true, std::nullopt, 2, false,
      std::nullopt);
  CHECK(split_dg_patches.number_of_patches() == 2);
  // Partitions, one per node by default
  CHECK(tag::create_from_options<Metavariables<true>>(
            make_interval(false), std::nullopt,
            Spectral::Quadrature::GaussLobatto, false, std::nullopt,
            std::nullopt, false, std::nullopt)
            .number_of_partitions() == 1);
  const auto partitioned = tag::create_from_options<Metavariables<true>>(
      make_interval(false), std::nullopt, Spectral::Quadrature::GaussLobatto,
      false, std::nullopt, std::nullopt, false, 2);
  CHECK(partitioned.number_of_partitions() == 2);
  CHECK(partitioned.number_of_patches() == 2);
  CHECK(dedicated != tag::create_from_options<Metavariables<true>>(
                         make_interval(false), std::nullopt,
                         Spectral::Quadrature::GaussLobatto, false,
                         std::nullopt, std::nullopt, false, std::nullopt));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Subcell.FdPatch.PatchTable",
                  "[Evolution][Unit]") {
  test_dg_only_surrounding_blocks();
  test_external_boundary();
  test_block_without_fd_elements();
  test_split_blocks();
  test_partitions();
  test_reassign();
  test_different_meshes();
  test_dg_patches();
  test_tag();
}
