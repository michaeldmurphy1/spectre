// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Domain/Creators/Tags/FunctionsOfTime.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Evolution/DgSubcell/FdPatch/BoundaryMessagesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/BoundaryData.hpp"
#include "Evolution/Patches/ActionsKokkos.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Evolution/Patches/SelfStartKokkos.hpp"
#include "Framework/ActionTesting.hpp"
#include "Framework/TestingFramework.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "ParallelAlgorithms/Actions/Goto.hpp"
#include "Time/Actions/SelfStartActions.hpp"
#include "Time/Slab.hpp"
#include "Time/Tags/DeviceHistoryEvolvedVariablesKokkos.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/AdamsBashforth.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/TMPL.hpp"

namespace {
// The state of the elements of the patch
struct State : db::SimpleTag {
  using type = int;
};
struct Var : db::SimpleTag {
  using type = Scalar<DataVector>;
};
using HistoryTag =
    ::Tags::DeviceHistoryEvolvedVariables<::Tags::Variables<tmpl::list<Var>>>;

const ElementId<3> patch_element{0, {{{1, 0}, {0, 0}, {0, 0}}}};
// A neighbor in patch 1 that sends to the element of patch 0
const ElementId<3> other_neighbor{1};
const ElementId<3> neighbor_in_patch_1{0, {{{1, 1}, {0, 0}, {0, 0}}}};

// A patch that records what the actions ask of it
struct MockPatch {
  using state_tags = tmpl::list<State>;
  static size_t checks_of_last_step;

  std::vector<evolution::dg::subcell::fd_patch::OutgoingBoundaryData<3>>
  prepare_send(const Kokkos::DefaultExecutionSpace& /*exec*/,
               const int& /*state*/, const TimeStepId& time_step_id,
               const TimeStepId& next_time_step_id,
               const size_t integration_order,
               const domain::FunctionsOfTimeMap& /*functions_of_time*/) {
    sent_time_step_id = time_step_id;
    sent_next_time_step_id = next_time_step_id;
    sent_integration_order = integration_order;
    evolution::dg::BoundaryData<3> data{};
    data.integration_order = integration_order;
    return {{.receiver = neighbor_in_patch_1,
             .sender = {Direction<3>::lower_xi(), patch_element},
             .data = data}};
  }

  // Two messages and a notice of data in device memory from patch 1
  static bool received_all(
      const evolution::patches::Tags::BoundaryDataInbox<3>::messages_type&
          messages,
      const evolution::patches::Tags::DeviceDataInbox::messages_type&
          device_messages) {
    return messages.size() == 2 and device_messages.size() == 1;
  }

  void receive(
      const Kokkos::DefaultExecutionSpace& /*exec*/,
      const evolution::patches::Tags::BoundaryDataInbox<3>::messages_type&
          messages,
      const evolution::patches::Tags::DeviceDataInbox::messages_type&
          device_messages) {
    received += messages.size();
    received_device_messages = device_messages;
  }

  // Patch 1 reads data of faces with this patch from device memory
  static const std::vector<size_t>& device_neighbor_patches() {
    static const std::vector<size_t> neighbors{1};
    return neighbors;
  }
  static size_t device_data_buffer() { return 1; }

  // Patch 1 reads the data of the outboxes in messages if it is remote
  static std::vector<std::pair<size_t, evolution::patches::RemoteData>>
  remote_data() {
    if (not evolution::patches::is_remote(1, 0)) {
      return {};
    }
    return {{1, evolution::patches::RemoteData{
                    .writer = 0, .layout = std::nullopt, .data = {5.0}}}};
  }

  void compute_time_derivative(
      const Kokkos::DefaultExecutionSpace& /*exec*/,
      const gsl::not_null<int*> state,
      const gsl::not_null<TimeSteppers::DeviceHistory<>*> history,
      const TimeStepId& time_step_id,
      const domain::FunctionsOfTimeMap& /*functions_of_time*/) {
    derivative_time_step_ids.push_back(time_step_id);
    derivative_integration_orders.push_back(history->integration_order());
    *state += 10;
  }

  void update_variables(
      const Kokkos::DefaultExecutionSpace& /*exec*/,
      const gsl::not_null<int*> state,
      const gsl::not_null<TimeSteppers::DeviceHistory<>*> /*history*/,
      const TimeStepper& time_stepper, const TimeStepId& time_step_id,
      const TimeStepId& next_time_step_id, const TimeDelta& /*time_step*/) {
    update_orders.push_back(
        get<TimeSteppers::Tags::FixedOrder>(time_stepper.order()));
    update_time_step_ids.emplace_back(time_step_id, next_time_step_id);
    *state += 100;
  }

  static void check_last_step(const Kokkos::DefaultExecutionSpace& /*exec*/) {
    ++checks_of_last_step;
  }

  void save_initial_values(const Kokkos::DefaultExecutionSpace& /*exec*/,
                           const int& state) {
    saved = state;
  }
  void restore_initial_values(const Kokkos::DefaultExecutionSpace& /*exec*/,
                              const gsl::not_null<int*> state) const {
    *state = saved.value();
  }
  void discard_initial_values() { saved.reset(); }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& /*p*/) {}

  std::optional<TimeStepId> sent_time_step_id{};
  std::optional<TimeStepId> sent_next_time_step_id{};
  size_t sent_integration_order = 0;
  size_t received = 0;
  evolution::patches::Tags::DeviceDataInbox::messages_type
      received_device_messages{};
  std::vector<TimeStepId> derivative_time_step_ids{};
  std::vector<size_t> derivative_integration_orders{};
  std::vector<size_t> update_orders{};
  std::vector<std::pair<TimeStepId, TimeStepId>> update_time_step_ids{};
  std::optional<int> saved{};
};
size_t MockPatch::checks_of_last_step = 0;

struct PatchTag : db::SimpleTag {
  using type = MockPatch;
};

// The part of the patch table that the actions use
struct MockPatchTable {
  static evolution::patches::PatchTable<3>::Location location(
      const ElementId<3>& element_id) {
    if (element_id != neighbor_in_patch_1) {
      ERROR("Unexpected element " << element_id);
    }
    return {.patch = 1, .slot = 0};
  }
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& /*p*/) {}
};
struct MockPatchTableTag : db::SimpleTag {
  using type = MockPatchTable;
};

using PatchInbox = evolution::patches::Tags::BoundaryDataInbox<3>;
using DeviceInbox = evolution::patches::Tags::DeviceDataInbox;
using RemoteInbox = evolution::patches::Tags::RemoteDataInbox;

struct SelfStartExit;
struct InsideSelfStart;

using patch_simple_tags =
    tmpl::list<PatchTag, State, HistoryTag, ::Tags::TimeStepId,
               ::Tags::Next<::Tags::TimeStepId>, ::Tags::TimeStep,
               ::Tags::ConcreteTimeStepper<TimeStepper>>;

template <typename Metavariables>
struct MockPatchElementArray {
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockArrayChare;
  using array_index = int;
  using const_global_cache_tags = tmpl::list<MockPatchTableTag>;
  using mutable_global_cache_tags =
      tmpl::list<domain::Tags::FunctionsOfTimeInitialize>;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<
          Parallel::Phase::Initialization,
          tmpl::list<ActionTesting::InitializeDataBox<
              patch_simple_tags, ::time_stepper_ref_tags<TimeStepper>>>>,
      Parallel::PhaseActions<
          Parallel::Phase::Testing,
          tmpl::list<
              evolution::patches::Actions::SendBoundaryData<PatchTag>,
              evolution::patches::Actions::ReceiveBoundaryData<3, PatchTag>,
              evolution::patches::Actions::ComputeTimeDerivative<PatchTag>,
              evolution::patches::Actions::UpdateVariables<PatchTag>,
              evolution::patches::Actions::CheckLastStepAtSlabBoundaries<
                  PatchTag>>>,
      Parallel::PhaseActions<
          Parallel::Phase::Evolve,
          tmpl::list<evolution::patches::Actions::SelfStartInitialize<PatchTag>,
                     evolution::patches::Actions::CheckForSelfStartCompletion<
                         SelfStartExit, PatchTag>,
                     ::Actions::Label<InsideSelfStart>,
                     ::Actions::Label<SelfStartExit>>>>;
};

struct Metavariables {
  static constexpr size_t volume_dim = 3;
  using patch_table_tag = MockPatchTableTag;
  using patch_component = MockPatchElementArray<Metavariables>;
  using component_list = tmpl::list<MockPatchElementArray<Metavariables>>;
};

using patch_component = MockPatchElementArray<Metavariables>;
using Runner = ActionTesting::MockRuntimeSystem<Metavariables>;

void set_up(const gsl::not_null<Runner*> runner, const TimeStepId& time_step_id,
            const TimeStepId& next_time_step_id, const TimeDelta& time_step) {
  for (int patch = 0; patch < 2; ++patch) {
    ActionTesting::emplace_array_component_and_initialize<patch_component>(
        runner, ActionTesting::NodeId{0}, ActionTesting::LocalCoreId{0}, patch,
        tuples::tagged_tuple_from_typelist<patch_simple_tags>{
            MockPatch{}, 1, TimeSteppers::DeviceHistory<>{}, time_step_id,
            next_time_step_id, time_step,
            std::make_unique<TimeSteppers::AdamsBashforth>(3)});
  }
  db::mutate<HistoryTag>(
      [](const gsl::not_null<TimeSteppers::DeviceHistory<>*> history) {
        history->integration_order(2);
      },
      make_not_null(&ActionTesting::get_databox<patch_component>(runner, 0)));
}

const MockPatch& patch(const Runner& runner) {
  return ActionTesting::get_databox_tag<patch_component, PatchTag>(runner, 0);
}

// The actions of a substep pass the state, the history and the time step
// ids to the patch, and route the boundary data to the other patches
void test_step_actions() {
  const Slab slab{1.0, 2.0};
  const TimeStepId time_step_id{true, 3, slab.start()};
  const TimeStepId next_time_step_id{true, 3,
                                     slab.start() + slab.duration() / 2};
  Runner runner{{MockPatchTable{}}, {domain::FunctionsOfTimeMap{}}};
  set_up(make_not_null(&runner), time_step_id, next_time_step_id,
         slab.duration() / 2);
  ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Testing);

  // SendBoundaryData
  ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
  CHECK(patch(runner).sent_time_step_id == time_step_id);
  CHECK(patch(runner).sent_next_time_step_id == next_time_step_id);
  CHECK(patch(runner).sent_integration_order == 2);
  const auto& patch_1_inbox =
      ActionTesting::get_inbox_tag<patch_component, PatchInbox>(runner, 1);
  REQUIRE(patch_1_inbox.count(time_step_id) == 1);
  REQUIRE(patch_1_inbox.at(time_step_id).size() == 1);
  CHECK(std::get<0>(patch_1_inbox.at(time_step_id)[0]) == neighbor_in_patch_1);
  CHECK(std::get<1>(patch_1_inbox.at(time_step_id)[0]) ==
        DirectionalId<3>{Direction<3>::lower_xi(), patch_element});
  CHECK(std::get<2>(patch_1_inbox.at(time_step_id)[0]).integration_order == 2);
  // The notice of the data in device memory, with the patch and its buffer
  const auto& patch_1_device_inbox =
      ActionTesting::get_inbox_tag<patch_component, DeviceInbox>(runner, 1);
  REQUIRE(patch_1_device_inbox.count(time_step_id) == 1);
  CHECK(patch_1_device_inbox.at(time_step_id) ==
        DeviceInbox::messages_type{{0, 1}});

  // ReceiveBoundaryData retries until all data of the substep has arrived,
  // and keeps the data of later substeps
  const DirectionalId<3> from_other{Direction<3>::upper_xi(), other_neighbor};
  auto& patch_0_inbox =
      ActionTesting::get_inbox_tag<patch_component, PatchInbox>(
          make_not_null(&runner), 0);
  patch_0_inbox[time_step_id].emplace_back(patch_element, from_other,
                                           evolution::dg::BoundaryData<3>{});
  patch_0_inbox[next_time_step_id].emplace_back(
      patch_element, from_other, evolution::dg::BoundaryData<3>{});
  CHECK_FALSE(ActionTesting::next_action_if_ready<patch_component>(
      make_not_null(&runner), 0));
  CHECK(patch(runner).received == 0);
  patch_0_inbox[time_step_id].emplace_back(patch_element, from_other,
                                           evolution::dg::BoundaryData<3>{});
  CHECK_FALSE(ActionTesting::next_action_if_ready<patch_component>(
      make_not_null(&runner), 0));
  auto& patch_0_device_inbox =
      ActionTesting::get_inbox_tag<patch_component, DeviceInbox>(
          make_not_null(&runner), 0);
  patch_0_device_inbox[time_step_id].emplace_back(1, 0);
  CHECK(ActionTesting::next_action_if_ready<patch_component>(
      make_not_null(&runner), 0));
  CHECK(patch(runner).received == 2);
  CHECK(patch(runner).received_device_messages ==
        DeviceInbox::messages_type{{1, 0}});
  CHECK_FALSE(patch_0_inbox.contains(time_step_id));
  CHECK(patch_0_inbox.contains(next_time_step_id));
  CHECK_FALSE(patch_0_device_inbox.contains(time_step_id));

  // ComputeTimeDerivative and UpdateVariables
  ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
  CHECK(patch(runner).derivative_time_step_ids ==
        std::vector<TimeStepId>{time_step_id});
  CHECK(patch(runner).derivative_integration_orders == std::vector<size_t>{2});
  ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
  CHECK(patch(runner).update_orders == std::vector<size_t>{3});
  CHECK(patch(runner).update_time_step_ids ==
        std::vector<std::pair<TimeStepId, TimeStepId>>{
            {time_step_id, next_time_step_id}});
  CHECK(ActionTesting::get_databox_tag<patch_component, State>(runner, 0) ==
        111);

  // At a slab boundary the last substep is checked
  MockPatch::checks_of_last_step = 0;
  ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
  CHECK(MockPatch::checks_of_last_step == 1);
}

// With a remote patch, the data of the outboxes replaces the notices: it is
// sent to the remote patch, and the received data is copied to the copy of
// the remote patch's outboxes and passed to the patch as a notice
void test_remote_patches() {
  const Slab slab{1.0, 2.0};
  const TimeStepId time_step_id{true, 3, slab.start()};
  const TimeStepId next_time_step_id{true, 3,
                                     slab.start() + slab.duration() / 2};
  Runner runner{{MockPatchTable{}}, {domain::FunctionsOfTimeMap{}}};
  set_up(make_not_null(&runner), time_step_id, next_time_step_id,
         slab.duration() / 2);
  ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Testing);
  evolution::patches::set_remote_patches({false, true});

  // SendBoundaryData
  ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
  CHECK_FALSE(
      ActionTesting::get_inbox_tag<patch_component, DeviceInbox>(runner, 1)
          .contains(time_step_id));
  const auto& patch_1_remote_inbox =
      ActionTesting::get_inbox_tag<patch_component, RemoteInbox>(runner, 1);
  REQUIRE(patch_1_remote_inbox.count(time_step_id) == 1);
  REQUIRE(patch_1_remote_inbox.at(time_step_id).size() == 1);
  CHECK(patch_1_remote_inbox.at(time_step_id)[0].writer == 0);
  CHECK(patch_1_remote_inbox.at(time_step_id)[0].data ==
        std::vector<double>{5.0});

  // ReceiveBoundaryData: the data of patch 1 counts as its notice
  const DirectionalId<3> from_other{Direction<3>::upper_xi(), other_neighbor};
  auto& patch_0_inbox =
      ActionTesting::get_inbox_tag<patch_component, PatchInbox>(
          make_not_null(&runner), 0);
  for (size_t i = 0; i < 2; ++i) {
    patch_0_inbox[time_step_id].emplace_back(patch_element, from_other,
                                             evolution::dg::BoundaryData<3>{});
  }
  CHECK_FALSE(ActionTesting::next_action_if_ready<patch_component>(
      make_not_null(&runner), 0));
  const DirectionalId<3> face{Direction<3>::upper_xi(), neighbor_in_patch_1};
  evolution::patches::RemoteLayout layout{};
  layout.outboxes.push_back(
      {.name = "test_outbox",
       .faces = {{face, 1, 2, std::vector<size_t>{4, 7}}}});
  layout.size = 3;
  ActionTesting::get_inbox_tag<patch_component, RemoteInbox>(
      make_not_null(&runner), 0)[time_step_id]
      .push_back(evolution::patches::RemoteData{
          .writer = 1, .layout = layout, .data = {1.0, 2.0, 3.0}});
  CHECK(ActionTesting::next_action_if_ready<patch_component>(
      make_not_null(&runner), 0));
  CHECK(patch(runner).received == 2);
  CHECK(patch(runner).received_device_messages ==
        DeviceInbox::messages_type{{1, 0}});
  CHECK_FALSE(
      ActionTesting::get_inbox_tag<patch_component, RemoteInbox>(runner, 0)
          .contains(time_step_id));
  const auto copy = evolution::patches::device_outbox(0, 1, "test_outbox");
  CHECK(copy.faces.at(face) == std::pair<size_t, size_t>{1, 2});
  CHECK(copy.points.at(face) == std::vector<size_t>{4, 7});
  const auto host_copy =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, copy.buffers[0]);
  REQUIRE(host_copy.extent(0) == 3);
  CHECK(host_copy(1) == 2.0);
  CHECK(host_copy(2) == 3.0);
  CHECK(copy.buffers[1].data() == copy.buffers[0].data());

  evolution::patches::set_remote_patches({});
  evolution::patches::withdraw_device_outboxes(0);
  evolution::patches::withdraw_remote_data(0);
}

// The self start saves the variables, takes smaller steps, restores the
// variables at the end of each order and leaves the loop at the end
void test_self_start() {
  const Slab slab{1.0, 2.0};
  const TimeDelta step = slab.duration();
  const TimeStepId self_start_id{true, -2, slab.start()};
  {
    INFO("Start");
    Runner runner{{MockPatchTable{}}, {domain::FunctionsOfTimeMap{}}};
    set_up(make_not_null(&runner), self_start_id,
           TimeStepId{true, -2, slab.start() + step / 3}, step);
    ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Evolve);
    ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
    CHECK(patch(runner).saved == std::optional{1});
    // As `SelfStart::Actions::Initialize`: a third of the step for the two
    // values that the third-order stepper needs
    CHECK(ActionTesting::get_databox_tag<patch_component, ::Tags::TimeStep>(
              runner, 0) == step / 3);
    CHECK(ActionTesting::get_databox_tag<
              patch_component, SelfStart::Tags::InitialValue<::Tags::TimeStep>>(
              runner, 0) == std::make_tuple(step));
    // Not at the end of an order: the self start continues
    ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
    CHECK(patch(runner).saved == std::optional{1});
    CHECK(ActionTesting::get_next_action_index<patch_component>(runner, 0) ==
          2);
  }
  {
    INFO("End of an order");
    Runner runner{{MockPatchTable{}}, {domain::FunctionsOfTimeMap{}}};
    set_up(make_not_null(&runner), self_start_id,
           TimeStepId{true, -1, slab.start()}, step);
    ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Evolve);
    ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
    db::mutate<State>(
        [](const gsl::not_null<int*> state) { *state = 7; },
        make_not_null(&ActionTesting::get_databox<patch_component>(
            make_not_null(&runner), 0)));
    ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
    CHECK(ActionTesting::get_databox_tag<patch_component, State>(runner, 0) ==
          1);
    CHECK(patch(runner).saved == std::optional{1});
  }
  {
    INFO("End");
    Runner runner{{MockPatchTable{}}, {domain::FunctionsOfTimeMap{}}};
    set_up(make_not_null(&runner), self_start_id,
           TimeStepId{true, 0, slab.start()}, step);
    ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Evolve);
    ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
    db::mutate<State>(
        [](const gsl::not_null<int*> state) { *state = 7; },
        make_not_null(&ActionTesting::get_databox<patch_component>(
            make_not_null(&runner), 0)));
    ActionTesting::next_action<patch_component>(make_not_null(&runner), 0);
    CHECK(ActionTesting::get_databox_tag<patch_component, State>(runner, 0) ==
          1);
    CHECK_FALSE(patch(runner).saved.has_value());
    // At the label after the loop
    CHECK(ActionTesting::get_next_action_index<patch_component>(runner, 0) ==
          3);
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.ActionsKokkos",
                  "[Unit][Evolution][Kokkos]") {
  register_classes_with_charm<TimeSteppers::AdamsBashforth>();
  test_step_actions();
  test_remote_patches();
  test_self_start();
}
