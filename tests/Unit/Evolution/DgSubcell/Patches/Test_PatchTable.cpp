// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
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
#include "Evolution/DgSubcell/Patches/PatchTable.hpp"
#include "Evolution/DgSubcell/StartsOnSubcellGrid.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/BlockEqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.tpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/DataBox/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Time/LtsMode.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/Literals.hpp"

namespace {
using evolution::dg::subcell::patches::patch_table;

// Every element of the domain is in a patch, in an FD patch exactly when it
// starts on the subcell grid, and its location matches its position in the
// patch.
template <size_t Dim>
void check_consistency(
    const evolution::patches::PatchTable<Dim>& patches,
    const Domain<Dim>& domain,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    const std::vector<size_t>& only_dg_block_ids,
    const bool subcell_enabled_at_external_boundary) {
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
    const auto& location = patches.location(element_id);
    CHECK((patches.method(location.patch) ==
           evolution::patches::Method::FiniteDifference) == is_fd);
    CHECK(patches.element_ids(location.patch).at(location.slot) == element_id);
    CHECK(patches.dg_mesh(location.patch) == dg_mesh);
  }
  CHECK(patches.number_of_elements() ==
        initial_element_ids(initial_refinement_levels).size());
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

// Without DG-only blocks, all elements are FD if subcell is enabled at the
// external boundary. Otherwise the elements on the external boundary may
// switch between DG and FD, which patches don't support.
void test_external_boundary() {
  const auto domain = rectilinear_domain<2>(
      Index<2>{3, 3}, std::array<std::vector<double>, 2>{
                          {{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 2.0, 3.0}}});
  const std::vector<std::array<size_t, 2>> refinement(9, {{1, 1}});
  const std::vector<std::array<size_t, 2>> extents(9, {{4, 4}});
  const auto patches =
      patch_table<2>(domain.blocks(), refinement, extents,
                     Spectral::Quadrature::GaussLobatto, {}, true, false);
  // All elements in one FD patch, across the blocks
  CHECK(patches.number_of_patches() == 1);
  CHECK(patches.number_of_elements() == 36);
  check_consistency(patches, domain, refinement, extents, {}, true);
  for (const bool dg_patches : {false, true}) {
    CHECK_THROWS_WITH(
        patch_table<2>(domain.blocks(), refinement, extents,
                       Spectral::Quadrature::GaussLobatto, {}, false,
                       dg_patches),
        Catch::Matchers::ContainsSubstring(
            "may switch between DG and FD (it doesn't start on the subcell "
            "grid but may use subcell), which patches don't support"));
  }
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
                                        true, false, max_elements);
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
                     Spectral::Quadrature::GaussLobatto, {}, true, false, 4);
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
                     Spectral::Quadrature::GaussLobatto, {}, true, false, 10);
  REQUIRE(across.number_of_patches() == 2);
  CHECK(across.element_ids(1).size() == 10);
  CHECK(across.element_ids(1).front().block_id() == 0);
  CHECK(across.element_ids(1).back().block_id() == 1);
  CHECK_THROWS_WITH(
      (patch_table<2>(domain.blocks(), refinement, extents,
                      Spectral::Quadrature::GaussLobatto, {}, true, false, 0)),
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
                          Spectral::Quadrature::GaussLobatto, {}, true, false,
                          max_elements, {}, std::nullopt, number_of_partitions);
  };
  // One partition is the table without partitions
  const auto one = make_table(std::nullopt, 1);
  CHECK(one == patch_table<2>(domain.blocks(), refinement, extents,
                              Spectral::Quadrature::GaussLobatto, {}, true,
                              false));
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
                     Spectral::Quadrature::GaussLobatto, {}, true, false,
                     std::nullopt, {}, std::nullopt, 3);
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
  using evolution::dg::subcell::patches::reassign;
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
  const auto initial = patch_table<2>(domain.blocks(), refinement, extents,
                                      Spectral::Quadrature::GaussLobatto, {2},
                                      true, true, std::nullopt, all_boundaries);
  REQUIRE(initial.number_of_patches() == 2);
  CHECK(initial.method(0) == Method::FiniteDifference);
  CHECK(initial.method(1) == Method::DiscontinuousGalerkin);
  CHECK(initial.element_ids(0).size() == 28);
  CHECK(initial.element_ids(1).size() == 20);
  const auto id = [](const size_t block, const size_t x, const size_t y) {
    return ElementId<2>{block, {{SegmentId{2, x}, SegmentId{2, y}}}};
  };
  const auto method_of = [](const auto& table, const ElementId<2>& element) {
    return table.method(table.location(element).patch);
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
  // Without a DG patch of their mesh the elements stay FD
  const auto only_fd =
      patch_table<2>(domain.blocks(), refinement, extents,
                     Spectral::Quadrature::GaussLobatto, {}, true, false);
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
                                        true, false, max_elements);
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

// 3x3 blocks with DG-only outer blocks, mimicking the BNS cubes surrounded by
// DG-only wedges (12x12 elements): the 4 interior elements of the central
// block are FD, and all others never use subcell (in or bordering a DG-only
// block) and are in DG patches. These need DG patches and boundary conditions
// that DG patches support on all external boundaries.
void test_dg_patches() {
  const auto domain = rectilinear_domain<2>(
      Index<2>{3, 3}, std::array<std::vector<double>, 2>{
                          {{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 2.0, 3.0}}});
  const std::vector<std::array<size_t, 2>> refinement(9, {{2, 2}});
  const std::vector<std::array<size_t, 2>> extents(9, {{5, 5}});
  const std::vector<size_t> only_dg_block_ids{0, 1, 2, 3, 5, 6, 7, 8};
  const Mesh<2> mesh{5, Spectral::Basis::Legendre,
                     Spectral::Quadrature::GaussLobatto};
  const std::unordered_set<Direction<2>> all_directions{
      Direction<2>::lower_xi(), Direction<2>::upper_xi(),
      Direction<2>::lower_eta(), Direction<2>::upper_eta()};
  const auto make_table =
      [&](const bool dg_patches,
          const std::vector<std::unordered_set<Direction<2>>>&
              supported_boundaries) {
        return patch_table<2>(domain.blocks(), refinement, extents,
                              Spectral::Quadrature::GaussLobatto,
                              only_dg_block_ids, true, dg_patches, std::nullopt,
                              supported_boundaries);
      };
  const auto patches = make_table(
      true, std::vector<std::unordered_set<Direction<2>>>(9, all_directions));
  // The DG patch (from block 0) is numbered before the FD patch (from block
  // 4)
  REQUIRE(patches.number_of_patches() == 2);
  CHECK(patches.method(0) == evolution::patches::Method::DiscontinuousGalerkin);
  CHECK(patches.method(1) == evolution::patches::Method::FiniteDifference);
  CHECK(patches.dg_mesh(0) == mesh);
  CHECK(patches.dg_mesh(1) == mesh);
  CHECK(patches.element_ids(0).size() == 128 + 12);
  const std::vector<ElementId<2>> fd_element_ids{
      ElementId<2>{4, {{SegmentId{2, 1}, SegmentId{2, 1}}}},
      ElementId<2>{4, {{SegmentId{2, 1}, SegmentId{2, 2}}}},
      ElementId<2>{4, {{SegmentId{2, 2}, SegmentId{2, 1}}}},
      ElementId<2>{4, {{SegmentId{2, 2}, SegmentId{2, 2}}}}};
  CHECK(patches.element_ids(1) == fd_element_ids);
  for (size_t slot = 0; slot < fd_element_ids.size(); ++slot) {
    CHECK(patches.location(fd_element_ids[slot]) ==
          evolution::patches::PatchTable<2>::Location{1, slot});
  }
  // On the external boundary, and a border element of the central block next
  // to an FD element
  CHECK(patches.location(ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 1}}}})
            .patch == 0);
  CHECK(patches.location(ElementId<2>{4, {{SegmentId{2, 1}, SegmentId{2, 0}}}})
            .patch == 0);
  check_consistency(patches, domain, refinement, extents, only_dg_block_ids,
                    true);

  // Without DG patches, the DG elements can't be evolved
  CHECK_THROWS_WITH(
      make_table(false, std::vector<std::unordered_set<Direction<2>>>(
                            9, all_directions)),
      Catch::Matchers::ContainsSubstring(
          "never uses subcell (it is in or borders a DG-only block, or its "
          "mesh doesn't support subcell), but this executable has only FD "
          "patches"));
  // External boundaries need boundary conditions that DG patches support:
  // here only on the lower xi boundary of block 0
  std::vector<std::unordered_set<Direction<2>>> lower_xi_of_block_0(9);
  lower_xi_of_block_0[0].insert(Direction<2>::lower_xi());
  CHECK_THROWS_WITH(make_table(true, lower_xi_of_block_0),
                    Catch::Matchers::ContainsSubstring(
                        "of a DG patch has an external boundary in direction "
                        "-1 whose boundary condition DG patches don't "
                        "support"));

  // A block that isn't DG-only but whose elements all border DG-only blocks
  // has no FD patch
  {
    const auto three_intervals = rectilinear_domain<1>(
        Index<1>{3},
        std::array<std::vector<double>, 1>{{{0.0, 1.0, 2.0, 3.0}}});
    const std::vector<std::array<size_t, 1>> interval_refinement(3, {{0}});
    const std::vector<std::array<size_t, 1>> interval_extents(3, {{5}});
    const auto only_dg = patch_table<1>(
        three_intervals.blocks(), interval_refinement, interval_extents,
        Spectral::Quadrature::GaussLobatto, {0, 2}, true, true, std::nullopt,
        std::vector<std::unordered_set<Direction<1>>>(
            3, std::unordered_set<Direction<1>>{Direction<1>::lower_xi(),
                                                Direction<1>::upper_xi()}));
    REQUIRE(only_dg.number_of_patches() == 1);
    CHECK(only_dg.method(0) ==
          evolution::patches::Method::DiscontinuousGalerkin);
    CHECK(only_dg.number_of_elements() == 3);
    check_consistency(only_dg, three_intervals, interval_refinement,
                      interval_extents, {0, 2}, true);
  }

  // FD neighbors in other blocks aren't supported: in three blocks of one
  // element each, the first DG-only, the element of the second never uses
  // subcell and borders the FD element of the third
  {
    const auto three_blocks = rectilinear_domain<2>(
        Index<2>{3, 1},
        std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0, 3.0}, {0.0, 1.0}}});
    CHECK_THROWS_WITH(
        patch_table<2>(
            three_blocks.blocks(),
            std::vector<std::array<size_t, 2>>(3, {{0, 0}}),
            std::vector<std::array<size_t, 2>>(3, {{5, 5}}),
            Spectral::Quadrature::GaussLobatto, {0}, true, true, std::nullopt,
            std::vector<std::unordered_set<Direction<2>>>(3, all_directions)),
        Catch::Matchers::ContainsSubstring(
            "DG patches support FD neighbors only if each is the only "
            "neighbor in its direction, in the same block and with the same "
            "mesh"));
  }
}

template <bool EnabledAtExternalBoundary, bool DgPatches = false,
          bool BlockRegions = false>
struct Metavariables {
  struct SubcellOptions {
    static constexpr bool subcell_enabled_at_external_boundary =
        EnabledAtExternalBoundary;
  };
};

template <bool EnabledAtExternalBoundary, bool BlockRegions>
struct Metavariables<EnabledAtExternalBoundary, true, BlockRegions> {
  struct SubcellOptions {
    static constexpr bool subcell_enabled_at_external_boundary =
        EnabledAtExternalBoundary;
  };
  // DG patches without external boundaries
  using dg_patch_boundary_conditions = tmpl::list<>;
  using equal_rate_regions =
      tmpl::conditional_t<BlockRegions,
                          tmpl::list<evolution::dg::BlockEqualRateRegions<1>>,
                          tmpl::list<>>;
};

using RegionsOption = evolution::dg::OptionTags::EqualRateRegions::type;

void test_tag() {
  TestHelpers::db::test_simple_tag<
      evolution::dg::subcell::patches::Tags::PatchTable<1>>("PatchTable");
  const auto make_interval =
      [](const bool periodic) -> std::unique_ptr<DomainCreator<1>> {
    return std::make_unique<domain::creators::Interval>(
        std::array{0.0}, std::array{1.0}, std::array{size_t{2}},
        std::array{size_t{5}}, std::array{periodic});
  };
  using tag = evolution::dg::subcell::patches::Tags::PatchTable<1>;
  // Periodic: no external boundaries, so all 4 elements are FD.
  CHECK(tag::create_from_options<Metavariables<false>>(
            make_interval(true), std::nullopt,
            Spectral::Quadrature::GaussLobatto, std::nullopt, std::nullopt,
            std::nullopt, LtsMode::Off)
            .number_of_elements() == 4);
  // The 2 elements at the ends are on the external boundary, so they may
  // switch between DG and FD unless subcell is enabled there.
  CHECK_THROWS_WITH(
      tag::create_from_options<Metavariables<false>>(
          make_interval(false), std::nullopt,
          Spectral::Quadrature::GaussLobatto, std::nullopt, std::nullopt,
          std::nullopt, LtsMode::Off),
      Catch::Matchers::ContainsSubstring("may switch between DG and FD"));
  const auto all_fd = tag::create_from_options<Metavariables<true>>(
      make_interval(false), std::nullopt, Spectral::Quadrature::GaussLobatto,
      std::nullopt, std::nullopt, std::nullopt, LtsMode::Off);
  CHECK(all_fd.number_of_elements() == 4);
  test_serialization(all_fd);
  // Split into patches of at most 3 elements
  CHECK(tag::create_from_options<Metavariables<true>>(
            make_interval(false), std::nullopt,
            Spectral::Quadrature::GaussLobatto, 3, std::nullopt, std::nullopt,
            LtsMode::Off)
            .number_of_patches() == 2);
  // DG patches of the DG-only interval without external boundaries, which
  // need an executable with DG patches
  CHECK_THROWS_WITH(
      tag::create_from_options<Metavariables<true>>(
          make_interval(true), std::vector<std::string>{"Interval"},
          Spectral::Quadrature::GaussLobatto, std::nullopt, std::nullopt,
          std::nullopt, LtsMode::Off),
      Catch::Matchers::ContainsSubstring("has only FD patches"));
  const auto with_dg_patches =
      tag::create_from_options<Metavariables<true, true>>(
          make_interval(true), std::vector<std::string>{"Interval"},
          Spectral::Quadrature::GaussLobatto, std::nullopt, std::nullopt,
          std::nullopt, LtsMode::Off);
  // Automatically about four patches per partition, of one element each here
  CHECK(with_dg_patches.patches_per_partition() == 4);
  REQUIRE(with_dg_patches.number_of_patches() == 4);
  CHECK(with_dg_patches.method(0) ==
        evolution::patches::Method::DiscontinuousGalerkin);
  CHECK(with_dg_patches.number_of_elements() == 4);
  // The DG patches split on their own
  const auto split_dg_patches =
      tag::create_from_options<Metavariables<true, true>>(
          make_interval(true), std::vector<std::string>{"Interval"},
          Spectral::Quadrature::GaussLobatto, std::nullopt, 2, std::nullopt,
          LtsMode::Off);
  CHECK(split_dg_patches.number_of_patches() == 2);
  // Partitions, one per node by default
  CHECK(all_fd.number_of_partitions() == 1);
  const auto partitioned = tag::create_from_options<Metavariables<true>>(
      make_interval(false), std::nullopt, Spectral::Quadrature::GaussLobatto,
      std::nullopt, std::nullopt, 2, LtsMode::Off);
  CHECK(partitioned.number_of_partitions() == 2);
  // A patch for each of the 2 elements of each partition
  CHECK(partitioned.number_of_patches() == 4);
  CHECK(partitioned != all_fd);
  // Local time stepping: the patches hold the elements of one equal-rate
  // region (of the blocks of the input file) each
  const auto lts = tag::create_from_options<Metavariables<true, true, true>>(
      make_interval(true), std::vector<std::string>{"Interval"},
      Spectral::Quadrature::GaussLobatto, std::nullopt, std::nullopt,
      std::nullopt, LtsMode::Conservative, make_interval(true),
      RegionsOption{std::map<std::string, std::vector<std::string>>{
          {"Fine", {"Interval"}}}});
  REQUIRE(lts.number_of_patches() == 4);
  CHECK(lts.region(0) == 1);
  CHECK(with_dg_patches.region(0) == 0);
  CHECK(lts != with_dg_patches);
  // Without local time stepping, the elements are in no region
  CHECK(tag::create_from_options<Metavariables<true, true, true>>(
            make_interval(true), std::vector<std::string>{"Interval"},
            Spectral::Quadrature::GaussLobatto, std::nullopt, std::nullopt,
            std::nullopt, LtsMode::Off, make_interval(true),
            RegionsOption{std::map<std::string, std::vector<std::string>>{
                {"Fine", {"Interval"}}}})
            .region(0) == 0);
  test_serialization(lts);
}

void test_region_of_element() {
  using Regions = evolution::dg::EqualRateRegions<
      1, tmpl::list<evolution::dg::BlockEqualRateRegions<1>>>;
  const std::unique_ptr<DomainCreator<1>> interval =
      std::make_unique<domain::creators::Interval>(
          std::array{0.0}, std::array{1.0}, std::array{size_t{0}},
          std::array{size_t{5}}, std::array{false});
  const ElementId<1> element{0};
  // The regions are numbered from 1 in the order of their ids (here of their
  // names)
  const auto region_of = evolution::dg::subcell::patches::region_of_element<1>(
      std::make_shared<const Regions>(
          interval,
          RegionsOption{std::map<std::string, std::vector<std::string>>{
              {"B", {"Interval"}}, {"A", {}}}}));
  CHECK(region_of(element) == 2);
  CHECK(evolution::dg::subcell::patches::region_of_element<1>(
            std::make_shared<const Regions>(interval, RegionsOption{}))(
            element) == 0);
  // Elements in regions of two generators
  using TwoGenerators = evolution::dg::EqualRateRegions<
      1, tmpl::list<evolution::dg::BlockEqualRateRegions<1>,
                    evolution::dg::BlockEqualRateRegions<1>>>;
  CHECK_THROWS_WITH(
      evolution::dg::subcell::patches::region_of_element<1>(
          std::make_shared<const TwoGenerators>(
              interval,
              RegionsOption{std::map<std::string, std::vector<std::string>>{
                  {"A", {"Interval"}}}},
              interval,
              RegionsOption{std::map<std::string, std::vector<std::string>>{
                  {"B", {"Interval"}}}}))(element),
      Catch::Matchers::ContainsSubstring("in more than one equal-rate"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Subcell.Patches.PatchTable",
                  "[Evolution][Unit]") {
  test_external_boundary();
  test_split_blocks();
  test_partitions();
  test_reassign();
  test_different_meshes();
  test_dg_patches();
  test_tag();
  test_region_of_element();
}
