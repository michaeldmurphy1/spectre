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
    ERROR("Not used");
  }
};

using Regions = std::map<std::string, std::vector<std::string>>;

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
      domain_creator, Regions{{"Outer", {"BC"}}, {"Inner", {"A"}}});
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
      domain_creator, Regions{{"Middle", {"B"}}});
  CHECK_FALSE(partial.is_in_region(0, in_a));
  CHECK(partial.is_in_region(0, in_b));

  CHECK_THROWS_WITH(
      (evolution::dg::BlockEqualRateRegions<1>(
          domain_creator, Regions{{"First", {"B"}}, {"Second", {"BC"}}})),
      Catch::Matchers::ContainsSubstring(
          "The block B is in the equal-rate regions First and Second"));

  CHECK(
      TestHelpers::test_option_tag<evolution::dg::OptionTags::EqualRateRegions>(
          "None") == std::nullopt);
  CHECK(
      TestHelpers::test_option_tag<evolution::dg::OptionTags::EqualRateRegions>(
          "Inner: [A]") == Regions{{"Inner", {"A"}}});
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.DG.EqualRateLts.BlockEqualRateRegions",
                  "[Unit][Evolution]") {
  test_regions();
}
