// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "Evolution/Patches/PatchElementsKokkos.hpp"
#include "Evolution/Patches/PatchVariantKokkos.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace {
struct State : db::SimpleTag {
  using type = int;
};

// A patch that records the operations called on it, with the `Id` and the
// arguments, and whose elements have DataBoxes of type `ElementBox`
template <int Id, typename ElementBox>
struct MockPatch {
  using state_tags = tmpl::list<State>;
  using ElementVariables = double;
  using device_observable_sources = int;
  static constexpr int tci_status_sent = 0;

  MockPatch() = default;
  explicit MockPatch(std::vector<std::string>* const calls_in)
      : calls(calls_in) {}
  MockPatch(const MockPatch&) = delete;
  MockPatch& operator=(const MockPatch&) = delete;
  MockPatch(MockPatch&&) noexcept = default;
  MockPatch& operator=(MockPatch&&) noexcept = default;
  ~MockPatch() = default;

  const evolution::patches::PatchElements& patch_elements() const {
    return elements;
  }

  int record(const std::string& operation, const int argument) const {
    calls->push_back(operation + " " + std::to_string(Id) + " " +
                     std::to_string(argument));
    return Id;
  }

  std::vector<int> prepare_send(const int state, const int substep) {
    record("prepare_send", substep);
    return {Id, state};
  }
  bool received_all(const int messages) const {
    return record("received_all", messages) == messages;
  }
  void receive(const int messages) { record("receive", messages); }
  void compute_time_derivative(const gsl::not_null<int*> state) {
    *state += record("compute_time_derivative", *state);
  }
  void update_variables(const gsl::not_null<int*> state) {
    *state += record("update_variables", *state);
  }
  void fix_variables(const gsl::not_null<int*> state) {
    *state += record("fix_variables", *state);
  }
  void check_last_step(const int exec) const {
    record("check_last_step", exec);
  }
  int initial_history(const int order) const {
    return record("initial_history", order);
  }
  int initial_rdmp_data(const int state) const {
    return record("initial_rdmp_data", state);
  }
  size_t number_of_dg_faces() const { return static_cast<size_t>(10 * Id); }
  const std::vector<size_t>& device_neighbor_patches() const {
    return neighbor_patches;
  }
  size_t device_data_buffer() const { return static_cast<size_t>(20 * Id); }
  void save_initial_values(const int state) {
    record("save_initial_values", state);
  }
  void restore_initial_values(const gsl::not_null<int*> state) const {
    *state = record("restore_initial_values", *state);
  }
  void discard_initial_values() { record("discard_initial_values", 0); }
  std::vector<double> element_variables_without_values() const {
    record("element_variables_without_values", 0);
    return {static_cast<double>(Id)};
  }
  std::vector<double> element_variables(const int state) {
    record("element_variables", state);
    return {static_cast<double>(Id)};
  }
  bool dense_output(const int state, const double time) {
    return record("dense_output", state) == static_cast<int>(time);
  }
  std::vector<double> dense_element_variables(const int state) {
    record("dense_element_variables", state);
    return {static_cast<double>(Id)};
  }
  int observable_sources(const int state) {
    return record("observable_sources", state);
  }
  void prepare_element_boxes(const double time) const {
    record("prepare_element_boxes", static_cast<int>(time));
  }
  template <typename Function>
  void with_element_box(const size_t slot, double variables,
                        const Function& function) const {
    record("with_element_box", static_cast<int>(slot));
    const ElementBox element_box{static_cast<int>(variables)};
    function(element_box);
  }

  std::vector<std::string>* calls = nullptr;
  evolution::patches::PatchElements elements{};
  std::vector<size_t> neighbor_patches{static_cast<size_t>(Id)};
};

struct FdBox {
  int value;
};
struct DgBox {
  int value;
};
using FdPatch = MockPatch<1, FdBox>;
using DgPatch = MockPatch<2, DgBox>;
using Patch = evolution::patches::PatchVariant<FdPatch, DgPatch>;

static_assert(std::is_same_v<Patch::state_tags, tmpl::list<State>>);
static_assert(std::is_same_v<Patch::ElementVariables, double>);
static_assert(std::is_same_v<Patch::device_observable_sources, int>);
static_assert(Patch::tci_status_sent == 0);

// Each operation reaches the patch that the variant holds
template <typename HeldPatch, int Id>
void test_forwarding() {
  std::vector<std::string> calls{};
  Patch patch{HeldPatch{&calls}};
  CHECK(patch.variant().index() == static_cast<size_t>(Id - 1));
  CHECK(&patch.patch_elements() ==
        &std::get<HeldPatch>(patch.variant()).patch_elements());
  const auto expected = [](const std::string& operation, const int argument) {
    return operation + " " + std::to_string(Id) + " " +
           std::to_string(argument);
  };

  CHECK(patch.prepare_send(5, 3) == std::vector<int>{Id, 5});
  CHECK(calls.back() == expected("prepare_send", 3));
  CHECK(patch.received_all(Id));
  CHECK_FALSE(patch.received_all(Id + 1));
  CHECK(calls.back() == expected("received_all", Id + 1));
  patch.receive(4);
  CHECK(calls.back() == expected("receive", 4));
  int state = 1;
  patch.compute_time_derivative(make_not_null(&state));
  CHECK(calls.back() == expected("compute_time_derivative", 1));
  CHECK(state == 1 + Id);
  patch.update_variables(make_not_null(&state));
  CHECK(calls.back() == expected("update_variables", 1 + Id));
  patch.fix_variables(make_not_null(&state));
  CHECK(calls.back() == expected("fix_variables", 1 + 2 * Id));
  CHECK(state == 1 + 3 * Id);

  const Patch& const_patch = patch;
  const_patch.check_last_step(7);
  CHECK(calls.back() == expected("check_last_step", 7));
  CHECK(const_patch.initial_history(2) == Id);
  CHECK(calls.back() == expected("initial_history", 2));
  CHECK(const_patch.initial_rdmp_data(8) == Id);
  CHECK(calls.back() == expected("initial_rdmp_data", 8));
  CHECK(const_patch.number_of_dg_faces() == static_cast<size_t>(10 * Id));
  CHECK(&const_patch.device_neighbor_patches() ==
        &std::get<HeldPatch>(patch.variant()).neighbor_patches);
  CHECK(const_patch.device_data_buffer() == static_cast<size_t>(20 * Id));

  patch.save_initial_values(9);
  CHECK(calls.back() == expected("save_initial_values", 9));
  const_patch.restore_initial_values(make_not_null(&state));
  CHECK(calls.back() == expected("restore_initial_values", 1 + 3 * Id));
  CHECK(state == Id);
  patch.discard_initial_values();
  CHECK(calls.back() == expected("discard_initial_values", 0));

  CHECK(const_patch.element_variables_without_values() ==
        std::vector<double>{static_cast<double>(Id)});
  CHECK(calls.back() == expected("element_variables_without_values", 0));
  CHECK(patch.element_variables(11) ==
        std::vector<double>{static_cast<double>(Id)});
  CHECK(calls.back() == expected("element_variables", 11));
  CHECK(patch.dense_output(12, static_cast<double>(Id)));
  CHECK(calls.back() == expected("dense_output", 12));
  CHECK(patch.dense_element_variables(13) ==
        std::vector<double>{static_cast<double>(Id)});
  CHECK(calls.back() == expected("dense_element_variables", 13));
  CHECK(patch.observable_sources(14) == Id);
  CHECK(calls.back() == expected("observable_sources", 14));
  const_patch.prepare_element_boxes(15.0);
  CHECK(calls.back() == expected("prepare_element_boxes", 15));

  // The function gets the DataBox type of the held patch
  int box_value = 0;
  bool got_dg_box = false;
  const_patch.with_element_box(
      size_t{16}, 17.0, [&box_value, &got_dg_box](const auto& element_box) {
        box_value = element_box.value;
        got_dg_box = std::is_same_v<std::decay_t<decltype(element_box)>, DgBox>;
      });
  CHECK(calls.back() == expected("with_element_box", 16));
  CHECK(box_value == 17);
  CHECK(got_dg_box == (Id == 2));
  CHECK(calls.size() == 20);

  // Moving keeps the held patch
  const Patch moved_patch = std::move(patch);
  CHECK(moved_patch.variant().index() == static_cast<size_t>(Id - 1));
  CHECK(moved_patch.number_of_dg_faces() == static_cast<size_t>(10 * Id));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.PatchVariantKokkos",
                  "[Unit][Evolution][Kokkos]") {
  test_forwarding<FdPatch, 1>();
  test_forwarding<DgPatch, 2>();
}
