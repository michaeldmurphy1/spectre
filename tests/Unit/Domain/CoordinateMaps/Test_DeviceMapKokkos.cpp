// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/DeviceMap.hpp"
#include "Domain/CoordinateMaps/TimeDependent/DeviceRotScaleTrans.hpp"
#include "Domain/CoordinateMaps/TimeDependent/DeviceShape.hpp"
#include "Domain/CoordinateMaps/TimeDependent/DeviceSkew.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ShapeMapTransitionFunctions/DeviceTransition.hpp"
#include "Helpers/Utilities/Kokkos/CheckOnDevice.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace {
using DeviceRotScaleTrans =
    domain::CoordinateMaps::TimeDependent::DeviceRotScaleTrans<3>;

// A rotation by `angle` about z, and its time derivative for angular velocity
// `omega`
DeviceRotScaleTrans rotation(const double angle, const double omega) {
  DeviceRotScaleTrans map{};
  map.has_rotation = true;
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      map.rotation.get(i, j) = 0.0;
      map.rotation_derivative.get(i, j) = 0.0;
    }
  }
  map.rotation.get(0, 0) = cos(angle);
  map.rotation.get(0, 1) = -sin(angle);
  map.rotation.get(1, 0) = sin(angle);
  map.rotation.get(1, 1) = cos(angle);
  map.rotation.get(2, 2) = 1.0;
  map.rotation_derivative.get(0, 0) = -omega * sin(angle);
  map.rotation_derivative.get(0, 1) = -omega * cos(angle);
  map.rotation_derivative.get(1, 0) = omega * cos(angle);
  map.rotation_derivative.get(1, 1) = -omega * sin(angle);
  return map;
}

// Every kind of map evaluated in a kernel gives the same as on the host
void test_on_device() {
  domain::CoordinateMaps::DeviceMap<3> map{};
  DeviceRotScaleTrans transition = rotation(0.4, 0.2);
  transition.has_expansion = true;
  transition.has_translation = true;
  transition.expansion_a = 0.9;
  transition.expansion_b = 0.99;
  transition.expansion_a_derivative = -0.01;
  transition.expansion_b_derivative = -0.002;
  transition.translation = {{0.3, -0.2, 0.1}};
  transition.translation_derivative = {{-0.05, 0.02, 0.01}};
  transition.inner_radius = 2.0;
  transition.outer_radius = 20.0;
  transition.region = DeviceRotScaleTrans::Region::Transition;
  map.push_back(transition);
  map.push_back(rotation(-1.1, 0.5));
  for (const double radius : {3.0, 15.0}) {
    CAPTURE(radius);
    const tnsr::I<double, 3, Frame::NoFrame> point{
        {{0.6 * radius, -0.64 * radius, 0.48 * radius}}};
    TestHelpers::check_on_device(KOKKOS_LAMBDA() {
      const auto result = map(point);
      return TestHelpers::flatten(result.coords, result.inverse_jacobian,
                                  result.jacobian, result.frame_velocity);
    });
  }
}

// A shape map with each transition and a skew map. The coefficients are in
// memory that both the host and the device can read.
void test_shape_and_skew_on_device() {
  using DeviceShape = domain::CoordinateMaps::TimeDependent::DeviceShape;
  namespace Transitions = domain::CoordinateMaps::ShapeMapTransitionFunctions;
  const size_t l_max = 6;
  const Kokkos::View<double*, Kokkos::SharedSpace> coefficients{
      "coefficients", DeviceShape::number_of_values(l_max)};
  // Arbitrary values, with recurrence factors of order one
  for (size_t i = 0; i < coefficients.extent(0); ++i) {
    coefficients(i) = i % DeviceShape::values_per_coefficient < 4
                          ? 1.0e-3 * std::sin(static_cast<double>(i))
                          : 1.0 + 0.1 * std::cos(static_cast<double>(i));
  }
  DeviceShape shape{};
  shape.center = {{0.3, -0.2, 0.1}};
  shape.l_max = l_max;
  shape.coefficients = coefficients.data();
  domain::CoordinateMaps::TimeDependent::DeviceSkew skew{};
  skew.center = {{0.4, -0.2, 0.1}};
  skew.one_over_outer_radius_squared = 1.0 / 900.0;
  skew.tan_angles = {{0.05, -0.03}};
  skew.tan_angle_derivatives = {{0.01, 0.02}};

  for (const auto kind : {Transitions::DeviceTransitionKind::Sphere,
                          Transitions::DeviceTransitionKind::Wedge}) {
    for (const bool interior : {false, true}) {
      CAPTURE(static_cast<int>(kind));
      CAPTURE(interior);
      shape.transition.kind = kind;
      shape.transition.sphere = {.a = -0.25,
                                 .b = 1.25,
                                 .inverse_cube_r_min = 1.0,
                                 .interior = interior};
      shape.transition.wedge = {
          .inner_radius = 1.0,
          .inner_sphericity = 0.3,
          .outer_radius = 6.0,
          .outer_sphericity = 0.5,
          .outer_half_cube_length = 6.0 / std::numbers::sqrt3,
          .projection_center = {{0.0, 0.0, 0.0}},
          .interior = interior,
          .axis_index = 2,
          .axis_sign = 1.0,
          .reverse = false};
      domain::CoordinateMaps::DeviceMap<3> map{};
      map.push_back(shape);
      map.push_back(skew);
      const double radius = interior ? 0.6 : 2.0;
      const tnsr::I<double, 3, Frame::NoFrame> point{
          {{0.3 + 0.36 * radius, -0.2 - 0.48 * radius, 0.1 + 0.8 * radius}}};
      TestHelpers::check_on_device(KOKKOS_LAMBDA() {
        const auto result = map(point);
        return TestHelpers::flatten(result.coords, result.inverse_jacobian,
                                    result.jacobian, result.frame_velocity);
      });
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Domain.CoordinateMaps.DeviceMap.Kokkos",
                  "[Domain][Unit][Kokkos]") {
  test_on_device();
  test_shape_and_skew_on_device();
}
