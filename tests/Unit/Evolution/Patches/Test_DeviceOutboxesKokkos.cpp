// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Framework/TestHelpers.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::patches {
namespace {
Kokkos::View<double*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                                const std::vector<double>& values) {
  const Kokkos::View<double*> result{"DeviceOutboxes test", values.size()};
  const auto host = Kokkos::create_mirror_view(result);
  for (size_t i = 0; i < values.size(); ++i) {
    host(i) = values[i];
  }
  Kokkos::deep_copy(exec, result, host);
  exec.fence();
  return result;
}

std::vector<double> to_host(const Kokkos::DefaultExecutionSpace& exec,
                            const Kokkos::View<double*>& values) {
  const auto host = Kokkos::create_mirror_view(values);
  Kokkos::deep_copy(exec, host, values);
  exec.fence();
  std::vector<double> result(host.extent(0));
  for (size_t i = 0; i < result.size(); ++i) {
    result[i] = host(i);
  }
  return result;
}

void test_registry() {
  const Kokkos::DefaultExecutionSpace exec{};
  const DirectionalId<3> face{Direction<3>::upper_eta(), ElementId<3>{2}};
  DeviceOutbox outbox{
      .buffers = {{to_device(exec, {1.0, 2.0}), to_device(exec, {3.0})}},
      .faces = {{face, {1, 1}}}};
  publish_device_outbox(4, "test_outbox", outbox);
  const DeviceOutbox published = published_device_outbox(4, "test_outbox");
  CHECK(published.faces == outbox.faces);
  CHECK(published.buffers[0].data() == outbox.buffers[0].data());
  CHECK(published.buffers[1].data() == outbox.buffers[1].data());
  // Publishing again replaces the outbox
  outbox.faces.clear();
  publish_device_outbox(4, "test_outbox", outbox);
  CHECK(published_device_outbox(4, "test_outbox").faces.empty());
  CHECK_THROWS_WITH(published_device_outbox(4, "other_outbox"),
                    Catch::Matchers::ContainsSubstring(
                        "The patch 4 hasn't published the outbox "
                        "'other_outbox' in this process"));
  CHECK_THROWS_WITH(
      published_device_outbox(5, "test_outbox"),
      Catch::Matchers::ContainsSubstring("The patch 5 hasn't published"));
}

void test_block_copies() {
  const Kokkos::DefaultExecutionSpace exec{};
  std::vector<double> source_values(20);
  for (size_t i = 0; i < source_values.size(); ++i) {
    source_values[i] = static_cast<double>(i) + 0.5;
  }
  const auto source = to_device(exec, source_values);
  const auto destination = to_device(exec, std::vector<double>(12, -1.0));
  // Blocks of different sizes, in a different order than in the source
  const DeviceBlockCopies copies{exec,
                                 {{.source = 15, .destination = 0, .size = 3},
                                  {.source = 2, .destination = 4, .size = 5},
                                  {.source = 0, .destination = 10, .size = 1}}};
  CHECK_FALSE(copies.empty());
  copies.apply(exec, destination, source);
  const std::vector<double> expected{15.5, 16.5, 17.5, -1.0, 2.5, 3.5,
                                     4.5,  5.5,  6.5,  -1.0, 0.5, -1.0};
  CHECK(to_host(exec, destination) == expected);
  // No blocks
  const DeviceBlockCopies no_copies{exec, {}};
  CHECK(no_copies.empty());
  no_copies.apply(exec, destination, source);
  CHECK(to_host(exec, destination) == expected);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.DeviceOutboxes",
                  "[Unit][Evolution][Kokkos]") {
  test_registry();
  test_block_copies();
}
}  // namespace evolution::patches
