// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Domain/CreateInitialElement.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::patches {
namespace {
Kokkos::View<double*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                                const std::vector<double>& values) {
  const Kokkos::View<double*> result{"RemoteOutboxes test", values.size()};
  const auto host = Kokkos::create_mirror_view(result);
  for (size_t i = 0; i < values.size(); ++i) {
    host(i) = values[i];
  }
  Kokkos::deep_copy(exec, result, host);
  exec.fence();
  return result;
}

std::vector<double> to_host(const Kokkos::View<double*>& values) {
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
  const gsl::span<const double> host_values{host.data(), host.extent(0)};
  return {host_values.begin(), host_values.end()};
}

// Values `first` to `first + size - 1`
std::vector<double> range(const double first, const size_t size) {
  std::vector<double> result(size);
  for (size_t i = 0; i < size; ++i) {
    result[i] = first + static_cast<double>(i);
  }
  return result;
}

// Two elements in a row, periodic in x, each in a patch, so each element is
// the neighbor of the other on both faces in x. The writer's outboxes have
// faces of its element in both directions, two of them in the same block.
void test_remote_outboxes() {
  const Kokkos::DefaultExecutionSpace exec{};
  const domain::creators::Brick creator{{{0.0, 0.0, 0.0}},
                                        {{2.0, 1.0, 1.0}},
                                        {{1, 0, 0}},
                                        {{3, 3, 3}},
                                        {{true, false, false}}};
  const auto domain = creator.create_domain();
  const auto refinement = creator.initial_refinement_levels();
  const PatchTable<3> patch_table{
      domain.blocks(), refinement,
      [](const Element<3>& /*element*/) {
        return PatchTable<3>::Kind{
            .method = Method::DiscontinuousGalerkin,
            .dg_mesh = Mesh<3>{3, Spectral::Basis::Legendre,
                               Spectral::Quadrature::GaussLobatto}};
      },
      1};
  REQUIRE(patch_table.number_of_patches() == 2);
  const size_t writer = 0;
  const size_t reader = 1;
  const ElementId<3>& element_id = patch_table.element_ids(writer).front();
  const std::vector<Element<3>> elements{
      domain::create_initial_element(element_id, domain.blocks(), refinement)};
  const DirectionalId<3> upper{Direction<3>::upper_xi(), element_id};
  const DirectionalId<3> lower{Direction<3>::lower_xi(), element_id};
  // A face on an external boundary, which no patch reads
  const DirectionalId<3> other{Direction<3>::upper_eta(), element_id};
  publish_device_outbox(
      writer, "first",
      DeviceOutbox{.buffers = {{to_device(exec, range(0.0, 6)),
                                to_device(exec, range(10.0, 6))}},
                   .faces = {{upper, {0, 2}}, {lower, {2, 3}}, {other, {5, 1}}},
                   // A face with points, but none of them (e.g. a
                   // non-conforming face that shares no points with its
                   // neighbor's face)
                   .points = {{upper, {}}}});
  publish_device_outbox(
      writer, "second",
      DeviceOutbox{.buffers = {{to_device(exec, range(100.0, 6)),
                                to_device(exec, range(110.0, 6))}},
                   .faces = {{upper, {1, 4}}, {lower, {1, 4}}},
                   .points = {{lower, {3, 1}}}});

  // Without remote patches, no data is sent
  {
    RemoteOutboxes outboxes{exec, writer, elements, patch_table};
    CHECK(outboxes.readers().empty());
    outboxes.check_readers({reader});
    outboxes.enqueue(exec, 0);
    CHECK(outboxes.data().empty());
  }

  set_remote_patches({false, true});
  CHECK(has_remote_patches());
  CHECK(is_remote(reader, writer));
  CHECK(is_remote(writer, reader));
  CHECK_FALSE(is_remote(writer, writer));
  RemoteOutboxes outboxes{exec, writer, elements, patch_table};
  CHECK(outboxes.readers() == std::vector<size_t>{reader});
  outboxes.check_readers({reader});
  CHECK_THROWS_WITH(outboxes.check_readers({}),
                    Catch::Matchers::ContainsSubstring(
                        "exchanges data with the remote patches ()"));

  // The faces of both directions, each block of the outboxes once
  outboxes.enqueue(exec, 1);
  exec.fence();
  auto data = outboxes.data();
  REQUIRE(data.size() == 1);
  CHECK(data[0].first == reader);
  CHECK(data[0].second.writer == writer);
  CHECK(data[0].second.data == std::vector<double>{10.0, 11.0, 12.0, 13.0, 14.0,
                                                   111.0, 112.0, 113.0, 114.0});
  REQUIRE(data[0].second.layout.has_value());
  const RemoteLayout& layout = *data[0].second.layout;
  CHECK(layout.size == 9);
  REQUIRE(layout.outboxes.size() == 2);
  CHECK(layout.outboxes[0].name == "first");
  REQUIRE(layout.outboxes[0].faces.size() == 2);
  CHECK(layout.outboxes[0].faces[0].key == upper);
  CHECK(layout.outboxes[0].faces[0].offset == 0);
  CHECK(layout.outboxes[0].faces[0].size == 2);
  CHECK(layout.outboxes[0].faces[1].key == lower);
  CHECK(layout.outboxes[0].faces[1].offset == 2);
  CHECK(layout.outboxes[0].faces[1].size == 3);
  CHECK(layout.outboxes[0].faces[0].points == std::vector<size_t>{});
  CHECK_FALSE(layout.outboxes[0].faces[1].points.has_value());
  CHECK(layout.outboxes[1].name == "second");
  REQUIRE(layout.outboxes[1].faces.size() == 2);
  for (const auto& face : layout.outboxes[1].faces) {
    CHECK(face.offset == 5);
    CHECK(face.size == 4);
    CHECK(face.points == (face.key == lower
                              ? std::optional{std::vector<size_t>{3, 1}}
                              : std::nullopt));
  }
  const auto round_trip = serialize_and_deserialize(data[0].second);
  CHECK(round_trip.data == data[0].second.data);
  CHECK(round_trip.layout.value().outboxes[1].faces[0].key ==
        layout.outboxes[1].faces[0].key);
  CHECK(round_trip.layout.value().outboxes[0].faces[0].points ==
        std::vector<size_t>{});
  CHECK_FALSE(
      round_trip.layout.value().outboxes[0].faces[1].points.has_value());

  // The reader's copies of the outboxes, read as the writer's outboxes
  CHECK(receive_remote_data(exec, reader, std::move(data[0].second)) ==
        std::pair<size_t, size_t>{writer, 0});
  const DeviceOutbox first = device_outbox(reader, writer, "first");
  const DeviceOutbox second = device_outbox(reader, writer, "second");
  CHECK(first.faces.size() == 2);
  CHECK(first.faces.at(lower) == std::pair<size_t, size_t>{2, 3});
  CHECK(first.points.at(upper).empty());
  CHECK_FALSE(first.points.contains(lower));
  CHECK(second.faces.at(upper) == std::pair<size_t, size_t>{5, 4});
  CHECK(second.points.at(lower) == std::vector<size_t>{3, 1});
  CHECK_FALSE(second.points.contains(upper));
  CHECK(first.buffers[0].data() == second.buffers[1].data());
  CHECK(to_host(first.buffers[0]) == std::vector<double>{10.0, 11.0, 12.0, 13.0,
                                                         14.0, 111.0, 112.0,
                                                         113.0, 114.0});
  // The writer reads its own outboxes
  CHECK(device_outbox(writer, writer, "first").buffers[0].data() !=
        first.buffers[0].data());

  // Later data has no layout and overwrites the copy
  outboxes.enqueue(exec, 0);
  exec.fence();
  data = outboxes.data();
  REQUIRE(data.size() == 1);
  CHECK_FALSE(data[0].second.layout.has_value());
  receive_remote_data(exec, reader, std::move(data[0].second));
  exec.fence();
  CHECK(
      to_host(device_outbox(reader, writer, "second").buffers[0]) ==
      std::vector<double>{0.0, 1.0, 2.0, 3.0, 4.0, 101.0, 102.0, 103.0, 104.0});
  data = outboxes.data();
  data[0].second.data.pop_back();
  CHECK_THROWS_WITH(
      receive_remote_data(exec, reader, std::move(data[0].second)),
      Catch::Matchers::ContainsSubstring(
          "The patch 1 got 8 values from the remote patch 0 instead of 9"));

  // After the reader is rebuilt, it has no copies until new data arrives
  withdraw_device_outboxes(reader);
  withdraw_remote_data(reader);
  CHECK_THROWS_WITH(device_outbox(reader, writer, "first"),
                    Catch::Matchers::ContainsSubstring(
                        "The patch 1 has no copy of the outbox 'first' of "
                        "the remote patch 0"));
  data = outboxes.data();
  CHECK_THROWS_WITH(
      receive_remote_data(exec, reader, std::move(data[0].second)),
      Catch::Matchers::ContainsSubstring(
          "The patch 1 got data of the remote patch 0 without its layout"));

  set_remote_patches({});
  CHECK_FALSE(has_remote_patches());
  withdraw_device_outboxes(writer);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.RemoteOutboxes",
                  "[Unit][Evolution][Kokkos]") {
  test_remote_outboxes();
}
}  // namespace evolution::patches
