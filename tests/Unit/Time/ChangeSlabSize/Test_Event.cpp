// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <pup.h>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/MetavariablesTag.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "Options/Context.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Options/String.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "Time/ChangeSlabSize/Event.hpp"
#include "Time/LtsMode.hpp"
#include "Time/Slab.hpp"
#include "Time/StepChoosers/Constant.hpp"
#include "Time/StepChoosers/StepChooser.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeStepRequest.hpp"
#include "Time/TimeStepRequestProcessor.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

namespace {
// The slab size an element requests, e.g. from its grid spacing
struct LocalStep : db::SimpleTag {
  using type = double;
};

// A step chooser that uses the data of each element, so that the requests
// are reduced over the elements
template <bool MustSetStepSize>
struct LocalChooser : StepChooser<StepChooserUse::Slab> {
  LocalChooser() = default;
  explicit LocalChooser(CkMigrateMessage* /*unused*/) {}
  using PUP::able::register_constructor;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
  WRAPPED_PUPable_decl_template(LocalChooser);  // NOLINT
#pragma GCC diagnostic pop
  static constexpr Options::String help = "";
  using options = tmpl::list<>;

  using argument_tags = tmpl::list<LocalStep>;
  TimeStepRequest operator()(const double local_step,
                             const double /*last_step*/) const {
    return {.size_goal = local_step};
  }
  bool uses_local_data() const override { return true; }
  bool can_be_delayed() const override { return true; }
  bool must_set_step_size() const override { return MustSetStepSize; }
};
template <bool MustSetStepSize>
PUP::able::PUP_ID LocalChooser<MustSetStepSize>::my_PUP_ID = 0;  // NOLINT

struct Metavariables {
  using component_list = tmpl::list<>;
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<StepChooser<StepChooserUse::Slab>,
                   tmpl::list<StepChoosers::Constant, LocalChooser<false>,
                              LocalChooser<true>>>>;
  };
};

template <typename... Choosers>
Events::ChangeSlabSize make_event(const uint64_t delay_change,
                                  Choosers... choosers) {
  std::vector<std::unique_ptr<StepChooser<StepChooserUse::Slab>>> list{};
  (list.push_back(std::make_unique<Choosers>(std::move(choosers))), ...);
  return {std::move(list), delay_change, Options::Context{}};
}

void test_slab_to_change() {
  const Slab slab(1.0, 2.0);
  const TimeStepId at_boundary(true, 3, slab.start());
  const TimeStepId inside(true, 3, slab.start() + slab.duration() / 2);
  const auto no_delay = make_event(0, StepChoosers::Constant{0.5});
  CHECK(no_delay.slab_to_change(at_boundary) == 3);
  CHECK(no_delay.slab_to_change(inside) == 4);
  const auto with_delay = make_event(2, StepChoosers::Constant{0.5});
  CHECK(with_delay.slab_to_change(at_boundary) == 5);
  CHECK(with_delay.slab_to_change(inside) == 6);

  CHECK_FALSE(no_delay.synchronization_required());
  CHECK(make_event(0, StepChoosers::Constant{0.5}, LocalChooser<false>{})
            .synchronization_required());
}

void test_request_step_sizes() {
  const auto box = db::create<db::AddSimpleTags<
      Parallel::Tags::MetavariablesImpl<Metavariables>, LocalStep>>(
      Metavariables{}, 0.25);
  const Slab slab(1.0, 2.0);
  const TimeStepId time_step_id(true, 3, slab.start());
  const auto event =
      make_event(0, StepChoosers::Constant{0.5}, LocalChooser<false>{});
  TimeStepRequestProcessor requests(true);
  event.request_step_sizes(make_not_null(&requests), time_step_id, LtsMode::Off,
                           box);
  TimeStepRequestProcessor expected(true);
  expected.process(TimeStepRequest{.size_goal = 0.5});
  expected.process(TimeStepRequest{.size_goal = 0.25});
  CHECK(requests == expected);
  CHECK(requests.new_step_size_goal() == std::optional{0.25});

  // Choosers that set the step size can't choose the slab size with local
  // time stepping
  const auto sets_step = make_event(0, LocalChooser<true>{});
  TimeStepRequestProcessor lts_requests(true);
  sets_step.request_step_sizes(make_not_null(&lts_requests), time_step_id,
                               LtsMode::Off, box);
  CHECK_THROWS_WITH(
      sets_step.request_step_sizes(make_not_null(&lts_requests), time_step_id,
                                   LtsMode::Conservative, box),
      Catch::Matchers::ContainsSubstring(
          "StepChooser cannot be used for the slab size in an LTS "
          "evolution."));
}

}  // namespace

SPECTRE_TEST_CASE("Unit.Time.ChangeSlabSize.Event", "[Unit][Time]") {
  test_slab_to_change();
  test_request_step_sizes();
}
