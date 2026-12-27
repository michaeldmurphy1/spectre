// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/BlockEqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegionGenerator.hpp"
#include "Framework/TestCreation.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Serialization/Serialize.hpp"

namespace {
static_assert(evolution::dg::equal_rate_region_generator<
              evolution::dg::BlockEqualRateRegions<1>, 1>);
static_assert(evolution::dg::equal_rate_region_generator<
              evolution::dg::BlockEqualRateRegions<3>, 3>);

// The generator only reads the names and groups of the blocks
class NamedBlocks : public DomainCreator<1> {
 public:
  Domain<1> create_domain() const override { ERROR("Not used"); }
  std::vector<DirectionMap<
      1, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
  external_boundary_conditions() const override {
    ERROR("Not used");
  }
  std::vector<std::string> block_names() const override {
    return {"A", "B", "C"};
  }
  std::unordered_map<std::string, std::unordered_set<std::string>>
  block_groups() const override {
    return {{"BC", {"B", "C"}}};
  }
  std::vector<std::array<size_t, 1>> initial_extents() const override {
    ERROR("Not used");
  }
  std::vector<std::array<size_t, 1>> initial_refinement_levels()
      const override {
    return {{{1}}, {{2}}, {{2}}};
  }
};

using Blocks = std::vector<std::string>;
using Regions = evolution::dg::BlockRegions;

void test_regions() {
  const std::unique_ptr<DomainCreator<1>> domain_creator =
      std::make_unique<NamedBlocks>();
  const ElementId<1> in_a{0};
  const ElementId<1> in_b{1};
  const ElementId<1> in_c{2};

  const evolution::dg::BlockEqualRateRegions<1> none(domain_creator,
                                                     std::nullopt);
  CHECK(none.regions().empty());

  const evolution::dg::BlockEqualRateRegions<1> regions(
      domain_creator, Regions{{"Outer", Blocks{"BC"}}, {"Inner", Blocks{"A"}}});
  // Numbered in the order of the names
  CHECK(regions.regions() ==
        std::unordered_map<std::string, size_t>{{"Inner", 0}, {"Outer", 1}});
  CHECK(regions.is_in_region(0, in_a));
  CHECK_FALSE(regions.is_in_region(0, in_b));
  CHECK_FALSE(regions.is_in_region(1, in_a));
  CHECK(regions.is_in_region(1, in_b));
  CHECK(regions.is_in_region(1, in_c));

  const auto deserialized = serialize_and_deserialize(regions);
  CHECK(deserialized.regions() == regions.regions());
  CHECK(deserialized.is_in_region(1, in_c));

  // A block in no region
  const evolution::dg::BlockEqualRateRegions<1> partial(
      domain_creator, Regions{{"Middle", Blocks{"B"}}});
  CHECK_FALSE(partial.is_in_region(0, in_a));
  CHECK(partial.is_in_region(0, in_b));

  CHECK_THROWS_WITH(
      (evolution::dg::BlockEqualRateRegions<1>(
          domain_creator,
          Regions{{"First", Blocks{"B"}}, {"Second", Blocks{"BC"}}})),
      Catch::Matchers::ContainsSubstring(
          "The block B is in the equal-rate regions First and Second"));

  CHECK(
      TestHelpers::test_option_tag<evolution::dg::OptionTags::EqualRateRegions>(
          "None") == std::nullopt);
  CHECK(
      TestHelpers::test_option_tag<evolution::dg::OptionTags::EqualRateRegions>(
          "Inner: [A]") == Regions{{"Inner", Blocks{"A"}}});
}

void test_segmented_regions() {
  const std::unique_ptr<DomainCreator<1>> domain_creator =
      std::make_unique<NamedBlocks>();
  // One region per segment of the initial refinement (level 2) of B and C,
  // numbered after the regions of names before theirs
  const evolution::dg::BlockEqualRateRegions<1> regions(
      domain_creator,
      Regions{{"A", Blocks{"A"}},
              {"Layers", evolution::dg::SegmentedBlocks{.blocks = {"BC"},
                                                        .split_along = 0}}});
  CHECK(regions.regions() ==
        std::unordered_map<std::string, size_t>{{"A", 0},
                                                {"Layers/0", 1},
                                                {"Layers/1", 2},
                                                {"Layers/2", 3},
                                                {"Layers/3", 4}});
  const ElementId<1> in_a{0, {{{1, 1}}}};
  const ElementId<1> in_b{1, {{{2, 1}}}};
  const ElementId<1> in_c{2, {{{2, 3}}}};
  // Refined beyond the initial refinement: in the segment of its parent
  const ElementId<1> refined_in_c{2, {{{4, 9}}}};
  CHECK(regions.is_in_region(0, in_a));
  CHECK_FALSE(regions.is_in_region(1, in_a));
  CHECK_FALSE(regions.is_in_region(1, in_b));
  CHECK(regions.is_in_region(2, in_b));
  CHECK_FALSE(regions.is_in_region(3, in_b));
  CHECK(regions.is_in_region(4, in_c));
  CHECK_FALSE(regions.is_in_region(2, in_c));
  CHECK(regions.is_in_region(3, refined_in_c));
  CHECK_FALSE(regions.is_in_region(4, refined_in_c));

  const auto deserialized = serialize_and_deserialize(regions);
  CHECK(deserialized.regions() == regions.regions());
  CHECK(deserialized.is_in_region(3, refined_in_c));
  CHECK_FALSE(deserialized.is_in_region(2, refined_in_c));

  CHECK_THROWS_WITH(
      (evolution::dg::BlockEqualRateRegions<1>(
          domain_creator,
          Regions{
              {"Layers", evolution::dg::SegmentedBlocks{.blocks = {"A", "B"},
                                                        .split_along = 0}}})),
      Catch::Matchers::ContainsSubstring(
          "have different initial refinement levels (1 and 2)"));
  CHECK_THROWS_WITH(
      (evolution::dg::BlockEqualRateRegions<1>(
          domain_creator, Regions{{"Layers",
                                   evolution::dg::SegmentedBlocks{
                                       .blocks = {"A"}, .split_along = 1}}})),
      Catch::Matchers::ContainsSubstring(
          "split along the logical dimension 1, but the domain has only 1"));
  CHECK_THROWS_WITH(regions.is_in_region(1, ElementId<1>{1, {{{1, 0}}}}),
                    Catch::Matchers::ContainsSubstring(
                        "is coarser than the initial refinement level 2"));

  CHECK(
      TestHelpers::test_option_tag<evolution::dg::OptionTags::EqualRateRegions>(
          "Inner: [A]\n"
          "Layers:\n"
          "  Blocks: [BC]\n"
          "  SplitAlong: 0") ==
      Regions{{"Inner", Blocks{"A"}},
              {"Layers", evolution::dg::SegmentedBlocks{.blocks = {"BC"},
                                                        .split_along = 0}}});
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.DG.EqualRateLts.BlockEqualRateRegions",
                  "[Unit][Evolution]") {
  test_regions();
  test_segmented_regions();
}
