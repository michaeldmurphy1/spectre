// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>

#include "DataStructures/DataBox/DataBox.hpp"
#include "Evolution/DgSubcell/FdPatch/CheckOptions.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DgSubcell/SubcellOptions.hpp"
#include "Evolution/DgSubcell/Tags/SubcellOptions.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Framework/ActionTesting.hpp"
#include "NumericalAlgorithms/FiniteDifference/DerivativeOrder.hpp"
#include "Time/LtsMode.hpp"
#include "Time/Tags/LtsMode.hpp"
#include "Utilities/TMPL.hpp"

namespace {
template <typename Metavariables>
struct Component {
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockArrayChare;
  using array_index = int;
  using const_global_cache_tags =
      tmpl::list<evolution::dg::Tags::NumberOfSubcellPointsCoefficients>;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Testing, tmpl::list<>>>;
};

struct Metavariables {
  using component_list = tmpl::list<Component<Metavariables>>;
};

evolution::dg::subcell::SubcellOptions subcell_options(
    const bool always_use_subcells,
    const ::fd::DerivativeOrder derivative_order) {
  return {4.0,
          1,
          1.0e-7,
          1.0e-3,
          always_use_subcells,
          false,
          evolution::dg::subcell::fd::ReconstructionMethod::DimByDim,
          false,
          derivative_order,
          1,
          1,
          1};
}

// Checks the options with the `subcell_points_coefficients` in the cache
void check(const evolution::dg::subcell::SubcellOptions& options,
           const LtsMode lts_mode,
           const std::array<int, 3>& subcell_points_coefficients =
               evolution::dg::auto_number_of_subcell_points_coefficients) {
  using component = Component<Metavariables>;
  ActionTesting::MockRuntimeSystem<Metavariables> runner{
      {subcell_points_coefficients}};
  ActionTesting::emplace_array_component<component>(
      make_not_null(&runner), ActionTesting::NodeId{0},
      ActionTesting::LocalCoreId{0}, 0);
  const auto box = db::create<db::AddSimpleTags<
      evolution::dg::subcell::Tags::SubcellOptions<3>, ::Tags::LtsMode>>(
      options, lts_mode);
  evolution::dg::subcell::fd_patch::check_options(
      box, ActionTesting::cache<component>(runner, 0));
}

void test_check_options() {
  const auto valid = subcell_options(true, ::fd::DerivativeOrder::Two);
  check(valid, LtsMode::Off);

  CHECK_THROWS_WITH(
      check(subcell_options(false, ::fd::DerivativeOrder::Two), LtsMode::Off),
      Catch::Matchers::ContainsSubstring("FD patches need AlwaysUseSubcells."));
  CHECK_THROWS_WITH(
      check(subcell_options(true, ::fd::DerivativeOrder::Four), LtsMode::Off),
      Catch::Matchers::ContainsSubstring(
          "FD patches only support FiniteDifferenceDerivativeOrder: 2, but "
          "got 4"));
  CHECK_THROWS_WITH(
      check(valid, LtsMode::Off, std::array<int, 3>{{0, 3, -2}}),
      Catch::Matchers::ContainsSubstring(
          "Patches only support the default NumberOfSubcellPoints") and
          Catch::Matchers::ContainsSubstring("(0,3,-2)"));
  CHECK_THROWS_WITH(check(valid, LtsMode::Conservative),
                    Catch::Matchers::ContainsSubstring(
                        "FD patches don't support local time stepping"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Subcell.FdPatch.CheckOptions",
                  "[Evolution][Unit]") {
  test_check_options();
}
