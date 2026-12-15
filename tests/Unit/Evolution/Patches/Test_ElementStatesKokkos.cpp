// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
#include "Framework/TestHelpers.hpp"
#include "Time/DeviceHistoryKokkos.hpp"
#include "Time/History.hpp"
#include "Time/Slab.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

namespace {
struct Var1 : db::SimpleTag {
  using type = Scalar<DataVector>;
};
struct Var2 : db::SimpleTag {
  using type = tnsr::I<DataVector, 3>;
};
using Batch = PatchVariables<tmpl::list<Var1, Var2>>;
using SmallBatch = PatchVariables<tmpl::list<Var1>>;
using evolution::patches::ElementStates;

constexpr size_t points = 5;
constexpr size_t elements = 3;

// A distinct value for each point, component (or history slot) and element
double value(const size_t kind, const size_t element, const size_t index) {
  return 10000.0 * static_cast<double>(kind) +
         1000.0 * static_cast<double>(element) + static_cast<double>(index);
}

template <typename B>
void fill(const gsl::not_null<B*> batch, const size_t kind) {
  const auto host_batch = create_host_copy(*batch);
  const auto& host = host_batch.view();
  for (size_t e = 0; e < host.extent(2); ++e) {
    for (size_t c = 0; c < host.extent(1); ++c) {
      for (size_t p = 0; p < host.extent(0); ++p) {
        host(p, c, e) = value(kind, e, p + host.extent(0) * c);
      }
    }
  }
  const Kokkos::DefaultExecutionSpace exec{};
  deep_copy(exec, batch, host_batch);
  exec.fence();
}

// The batch's element `slot` holds the data of the element `original` filled
// with `kind`
template <typename B>
void check_element(const B& batch, const size_t kind, const size_t slot,
                   const size_t original) {
  const auto host = create_host_copy(batch).view();
  for (size_t c = 0; c < host.extent(1); ++c) {
    for (size_t p = 0; p < host.extent(0); ++p) {
      CHECK(host(p, c, slot) == value(kind, original, p + host.extent(0) * c));
    }
  }
}

void test_element_states() {
  const Kokkos::DefaultExecutionSpace exec{};
  const std::vector<ElementId<3>> ids{
      ElementId<3>{0, {{SegmentId{1, 0}, SegmentId{0, 0}, SegmentId{0, 0}}}},
      ElementId<3>{0, {{SegmentId{1, 1}, SegmentId{0, 0}, SegmentId{0, 0}}}},
      ElementId<3>{1, {{SegmentId{0, 0}, SegmentId{0, 0}, SegmentId{0, 0}}}}};
  Batch batch{exec, points, elements};
  SmallBatch small_batch{exec, points, elements};
  fill(make_not_null(&batch), 1);
  fill(make_not_null(&small_batch), 2);

  // Two records, the first with a value. The history holds the data of the
  // whole batch, in its layout.
  constexpr size_t components = Batch::number_of_independent_components;
  const size_t values = points * components;
  const auto offset = [](const auto& strides, const size_t i, const size_t c,
                         const size_t e) {
    return i + c * strides.component + e * strides.element;
  };
  TimeSteppers::DeviceHistory<> history{2, batch.span(), 1};
  const Slab slab(0.0, 1.0);
  size_t kind = 3;
  for (const auto& [time, store_value] :
       {std::pair{slab.start(), true},
        std::pair{slab.start() + slab.duration() / 4, false}}) {
    const auto record =
        history.insert(exec, TimeStepId(true, 0, time), store_value);
    for (const auto& view : {record.value, record.derivative}) {
      if (view.data() == nullptr) {
        continue;
      }
      const auto host = Kokkos::create_mirror_view(view);
      for (size_t e = 0; e < elements; ++e) {
        for (size_t c = 0; c < components; ++c) {
          for (size_t i = 0; i < points; ++i) {
            host(offset(batch.strides(), i, c, e), 0) =
                value(kind, e, i + points * c);
          }
        }
      }
      Kokkos::deep_copy(view, host);
      ++kind;
    }
  }
  exec.fence();

  auto states = evolution::patches::export_element_states<3>(
      ids, history, batch, small_batch);
  REQUIRE(states.size() == elements);
  for (size_t e = 0; e < elements; ++e) {
    CHECK(states[e].id == ids[e]);
    REQUIRE(states[e].state.size() == 2);
    CHECK(states[e].state[0].size() == values);
    CHECK(states[e].state[1].size() == points);
    CHECK(states[e].history.size() == history.capacity());
  }
  // Elements 0 and 2 from one patch, 1 from another
  std::vector<ElementStates<3>> received(2);
  received[0].source_patch = 4;
  received[0].history_bookkeeping = history.bookkeeping();
  received[0].elements = {states[0], states[2]};
  received[1].source_patch = 7;
  received[1].history_bookkeeping = history.bookkeeping();
  received[1].elements = {states[1]};
  received[0].elements[1].state_on_other_grid = true;
  test_serialization(received[0].history_bookkeeping);
  const auto serialized = serialize_and_deserialize(received[0]);
  CHECK(serialized.elements.size() == 2);
  CHECK(serialized.elements[1].state == states[2].state);
  CHECK(serialized.elements[1].history == states[2].history);
  CHECK_FALSE(serialized.elements[0].state_on_other_grid);
  CHECK(serialized.elements[1].state_on_other_grid);

  // A patch with the elements in another order
  const std::vector<size_t> order{2, 0, 1};
  const std::vector<ElementId<3>> new_ids{ids[2], ids[0], ids[1]};
  Batch new_batch{};
  SmallBatch new_small_batch{};
  TimeSteppers::DeviceHistory<> new_history{};
  evolution::patches::import_element_states<3>(
      exec, new_ids, received, points, make_not_null(&new_history),
      make_not_null(&new_batch), make_not_null(&new_small_batch));
  exec.fence();
  REQUIRE(new_batch.number_of_elements() == elements);
  REQUIRE(new_batch.number_of_grid_points() == points);
  REQUIRE(new_small_batch.number_of_elements() == elements);
  for (size_t slot = 0; slot < elements; ++slot) {
    check_element(new_batch, 1, slot, order[slot]);
    check_element(new_small_batch, 2, slot, order[slot]);
  }
  CHECK(new_history.bookkeeping() == history.bookkeeping());
  CHECK(new_history.number_of_values() == new_batch.span());
  CHECK(new_history.number_of_elements() == 1);
  const auto old_slots = history.host_slots();
  const auto new_slots = new_history.host_slots();
  REQUIRE(new_slots.size() == old_slots.size());
  for (size_t h = 0; h < old_slots.size(); ++h) {
    for (size_t slot = 0; slot < elements; ++slot) {
      for (size_t c = 0; c < components; ++c) {
        for (size_t i = 0; i < points; ++i) {
          CHECK(new_slots[h][offset(new_batch.strides(), i, c, slot)] ==
                old_slots[h][offset(batch.strides(), i, c, order[slot])]);
        }
      }
    }
  }
  // The values of the history as the stepper reads them
  const auto record = new_history.device_view().steps.front();
  const auto host_value =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, record.value);
  for (size_t slot = 0; slot < elements; ++slot) {
    CHECK(host_value(offset(new_batch.strides(), 1, 0, slot), 0) ==
          value(3, order[slot], 1));
  }

  // A patch without elements keeps the bookkeeping of its history
  evolution::patches::import_element_states<3>(
      exec, std::vector<ElementId<3>>{}, std::vector<ElementStates<3>>{},
      points, make_not_null(&new_history), make_not_null(&new_batch),
      make_not_null(&new_small_batch));
  CHECK(new_batch.number_of_elements() == 0);
  CHECK(new_batch.number_of_grid_points() == points);
  CHECK(new_small_batch.number_of_elements() == 0);
  CHECK(new_history.number_of_elements() == 1);
  CHECK(new_history.number_of_values() == 0);
  CHECK(new_history.bookkeeping() == history.bookkeeping());
  CHECK(new_history.capacity() == history.capacity());

  // Errors
  CHECK_THROWS_WITH(
      (evolution::patches::import_element_states<3>(
          exec,
          std::vector<ElementId<3>>{ElementId<3>{
              2, {{SegmentId{0, 0}, SegmentId{0, 0}, SegmentId{0, 0}}}}},
          received, points, make_not_null(&new_history),
          make_not_null(&new_batch), make_not_null(&new_small_batch))),
      Catch::Matchers::ContainsSubstring("No state was received"));
  CHECK_THROWS_WITH(
      (evolution::patches::import_element_states<3>(
          exec, std::vector<ElementId<3>>{ids[0]}, received, points,
          make_not_null(&new_history), make_not_null(&new_batch),
          make_not_null(&new_small_batch))),
      Catch::Matchers::ContainsSubstring("Received the states of 3 elements"));
  auto inconsistent = received;
  inconsistent[1].history_bookkeeping.integration_order(3);
  CHECK_THROWS_WITH(
      (evolution::patches::import_element_states<3>(
          exec, new_ids, inconsistent, points, make_not_null(&new_history),
          make_not_null(&new_batch), make_not_null(&new_small_batch))),
      Catch::Matchers::ContainsSubstring(
          "different time stepper history bookkeeping"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.ElementStatesKokkos",
                  "[Evolution][Unit][Kokkos]") {
  test_element_states();
}
