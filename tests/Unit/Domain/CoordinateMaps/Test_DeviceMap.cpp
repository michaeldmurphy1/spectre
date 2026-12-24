// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/DeviceMap.hpp"
#include "Domain/CoordinateMaps/DeviceMapData.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/TimeDependent/CubicScale.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CoordinateMaps/TimeDependent/Shape.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ShapeMapTransitionFunctions/ShapeMapTransitionFunction.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ShapeMapTransitionFunctions/SphereTransition.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ShapeMapTransitionFunctions/Wedge.hpp"
#include "Domain/CoordinateMaps/TimeDependent/Skew.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackIterator.hpp"
#include "Utilities/Gsl.hpp"

namespace {
using RotScaleTrans3D = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
using FunctionsOfTimeMap = std::unordered_map<
    std::string, std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>;
constexpr double inner_radius = 2.0;
constexpr double outer_radius = 20.0;

template <size_t Dim>
FunctionsOfTimeMap make_functions_of_time() {
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<3>;
  const double initial_time = 0.0;
  const double expiration_time = 10.0;
  FunctionsOfTimeMap functions_of_time{};
  // Time-dependent expansion factors and translation, so the frame velocity
  // has all terms
  functions_of_time["ExpansionA"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 4>{{{0.9}, {-0.02}, {0.003}, {0.0}}},
      expiration_time);
  functions_of_time["ExpansionB"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 4>{{{1.0}, {-0.001}, {0.0}, {0.0}}},
      expiration_time);
  functions_of_time["Translation"] = std::make_unique<Polynomial>(
      initial_time,
      std::array<DataVector, 4>{
          {Dim == 3 ? DataVector{0.3, -0.4, 0.2} : DataVector{0.3, -0.4},
           Dim == 3 ? DataVector{-0.2, 0.1, 0.05} : DataVector{-0.2, 0.1},
           DataVector(Dim, 0.01), DataVector(Dim, 0.0)}},
      expiration_time);
  if constexpr (Dim == 2) {
    functions_of_time["Rotation"] = std::make_unique<Polynomial>(
        initial_time, std::array<DataVector, 4>{{{0.7}, {0.3}, {-0.05}, {0.0}}},
        expiration_time);
  } else {
    DataVector axis{{1.0, -2.0, 0.5}};
    axis /= sqrt(5.25);
    const double angle = 0.7;
    functions_of_time["Rotation"] =
        std::make_unique<domain::FunctionsOfTime::QuaternionFunctionOfTime<3>>(
            initial_time,
            std::array<DataVector, 1>{DataVector{
                {cos(0.5 * angle), axis[0] * sin(0.5 * angle),
                 axis[1] * sin(0.5 * angle), axis[2] * sin(0.5 * angle)}}},
            std::array<DataVector, 4>{axis * angle, axis * 0.3, axis * -0.05,
                                      axis * 0.0},
            expiration_time);
  }
  return functions_of_time;
}

// A point with a radius between `min_radius` and `max_radius`
template <size_t Dim>
tnsr::I<double, Dim, Frame::Grid> random_point(
    const gsl::not_null<std::mt19937*> generator, const double min_radius,
    const double max_radius) {
  std::uniform_real_distribution<double> component_distribution{-1.0, 1.0};
  std::uniform_real_distribution<double> radius_distribution{min_radius,
                                                             max_radius};
  tnsr::I<double, Dim, Frame::Grid> point{};
  double norm = 0.0;
  while (norm < 0.1) {
    norm = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
      point.get(i) = component_distribution(*generator);
      norm += square(point.get(i));
    }
    norm = sqrt(norm);
  }
  const double radius = radius_distribution(*generator);
  for (size_t i = 0; i < Dim; ++i) {
    point.get(i) *= radius / norm;
  }
  return point;
}

// Compares the device map of `map` at `time` with the host map at `points`
template <size_t Dim, typename... Maps>
void check_points_against_host(
    const domain::CoordinateMap<Frame::Grid, Frame::Inertial, Maps...>& map,
    const double time, const FunctionsOfTimeMap& functions_of_time,
    const std::vector<tnsr::I<double, Dim, Frame::Grid>>& points,
    const bool expected_affine, const Approx& custom_approx = approx) {
  domain::CoordinateMaps::DeviceMapData data{};
  const std::optional<domain::CoordinateMaps::DeviceMap<Dim>> device_map =
      map.device_map(time, functions_of_time, make_not_null(&data));
  REQUIRE(device_map.has_value());
  CHECK(device_map->is_affine() == expected_affine);
  CHECK(not device_map->is_identity());
  for (const auto& point : points) {
    CAPTURE(point);
    const auto [coords, inv_jacobian, jacobian, frame_velocity] =
        map.coords_frame_velocity_jacobians(point, time, functions_of_time);
    tnsr::I<double, Dim, Frame::NoFrame> source{};
    for (size_t i = 0; i < Dim; ++i) {
      source.get(i) = point.get(i);
    }
    const auto device_result = (*device_map)(source);
    for (size_t i = 0; i < Dim; ++i) {
      CHECK(device_result.coords.get(i) == custom_approx(coords.get(i)));
      CHECK(device_result.frame_velocity.get(i) ==
            custom_approx(frame_velocity.get(i)));
      for (size_t j = 0; j < Dim; ++j) {
        CHECK(device_result.jacobian.get(i, j) ==
              custom_approx(jacobian.get(i, j)));
        CHECK(device_result.inverse_jacobian.get(i, j) ==
              custom_approx(inv_jacobian.get(i, j)));
      }
    }
  }
}

// Compares the device map of `map` at `time` with the host map at random
// points with radii in [min_radius, max_radius]
template <size_t Dim, typename... Maps>
void check_against_host(
    const gsl::not_null<std::mt19937*> generator,
    const domain::CoordinateMap<Frame::Grid, Frame::Inertial, Maps...>& map,
    const double time, const FunctionsOfTimeMap& functions_of_time,
    const double min_radius, const double max_radius,
    const bool expected_affine) {
  std::vector<tnsr::I<double, Dim, Frame::Grid>> points{};
  points.reserve(20);
  for (size_t p = 0; p < 20; ++p) {
    points.push_back(random_point<Dim>(generator, min_radius, max_radius));
  }
  check_points_against_host<Dim>(map, time, functions_of_time, points,
                                 expected_affine);
}

template <size_t Dim>
void test_rot_scale_trans(const gsl::not_null<std::mt19937*> generator) {
  using RotScaleTrans =
      domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>;
  using Region = typename RotScaleTrans::BlockRegion;
  const auto functions_of_time = make_functions_of_time<Dim>();
  const double time = 1.3;
  const std::pair<std::string, std::string> expansion_names{"ExpansionA",
                                                            "ExpansionB"};
  for (const bool rotation : {false, true}) {
    for (const bool expansion : {false, true}) {
      for (const bool translation : {false, true}) {
        if (not(rotation or expansion or translation)) {
          continue;
        }
        for (const Region region :
             {Region::Inner, Region::Transition, Region::Outer}) {
          CAPTURE(Dim);
          CAPTURE(rotation);
          CAPTURE(expansion);
          CAPTURE(translation);
          CAPTURE(static_cast<int>(region));
          const domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                                      RotScaleTrans>
              map{RotScaleTrans{
                  expansion ? std::optional{expansion_names} : std::nullopt,
                  rotation ? std::optional<std::string>{"Rotation"}
                           : std::nullopt,
                  translation ? std::optional<std::string>{"Translation"}
                              : std::nullopt,
                  inner_radius, outer_radius, region}};
          const bool affine =
              region != Region::Transition or not(expansion or translation);
          if (region == Region::Inner) {
            check_against_host<Dim>(generator, map, time, functions_of_time,
                                    0.0, inner_radius, affine);
          } else if (region == Region::Outer) {
            check_against_host<Dim>(generator, map, time, functions_of_time,
                                    outer_radius, 3.0 * outer_radius, affine);
          } else {
            // Points on both sides of the midpoint, where the formulas change
            check_against_host<Dim>(generator, map, time, functions_of_time,
                                    inner_radius, outer_radius, affine);
          }
        }
      }
    }
  }
}

// Two maps in sequence, composed as `CoordinateMap` does
void test_chain(const gsl::not_null<std::mt19937*> generator) {
  using Region = RotScaleTrans3D::BlockRegion;
  const auto functions_of_time = make_functions_of_time<3>();
  const std::pair<std::string, std::string> expansion_names{"ExpansionA",
                                                            "ExpansionB"};
  const domain::CoordinateMap<Frame::Grid, Frame::Inertial, RotScaleTrans3D,
                              domain::CoordinateMaps::Identity<3>,
                              RotScaleTrans3D>
      map{RotScaleTrans3D{expansion_names, std::nullopt, "Translation",
                          inner_radius, outer_radius, Region::Transition},
          domain::CoordinateMaps::Identity<3>{},
          RotScaleTrans3D{std::nullopt, "Rotation", std::nullopt, inner_radius,
                          outer_radius, Region::Inner}};
  domain::CoordinateMaps::DeviceMapData data{};
  CHECK(map.device_map(0.4, functions_of_time, make_not_null(&data))
            ->number_of_stages == 2);
  check_against_host<3>(generator, map, 0.4, functions_of_time, inner_radius,
                        outer_radius, false);
}

// An affine map after a RotScaleTrans, checked against composing them by hand
void test_affine(const gsl::not_null<std::mt19937*> generator) {
  using Region = RotScaleTrans3D::BlockRegion;
  const auto functions_of_time = make_functions_of_time<3>();
  const double time = 0.4;
  const domain::CoordinateMap<Frame::Grid, Frame::Inertial, RotScaleTrans3D>
      first{RotScaleTrans3D{
          std::pair<std::string, std::string>{"ExpansionA", "ExpansionB"},
          "Rotation", "Translation", inner_radius, outer_radius,
          Region::Transition}};
  domain::CoordinateMaps::DeviceAffineMap<3> affine{};
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      affine.matrix.get(i, j) = (i == j ? 2.0 : 0.0) + distribution(*generator);
      affine.matrix_derivative.get(i, j) = distribution(*generator);
    }
    gsl::at(affine.offset, i) = distribution(*generator);
    gsl::at(affine.offset_derivative, i) = distribution(*generator);
  }
  domain::CoordinateMaps::DeviceMapData data{};
  auto device_map =
      first.device_map(time, functions_of_time, make_not_null(&data)).value();
  device_map.push_back(affine);
  CHECK(device_map.number_of_stages == 2);
  CHECK_FALSE(device_map.is_affine());
  domain::CoordinateMaps::DeviceMap<3> only_affine{};
  only_affine.push_back(affine);
  CHECK(only_affine.is_affine());
  for (size_t p = 0; p < 10; ++p) {
    const auto point = random_point<3>(generator, inner_radius, outer_radius);
    const auto [coords, inv_jacobian, jacobian, frame_velocity] =
        first.coords_frame_velocity_jacobians(point, time, functions_of_time);
    tnsr::I<double, 3, Frame::NoFrame> source{};
    for (size_t i = 0; i < 3; ++i) {
      source.get(i) = point.get(i);
    }
    const auto result = device_map(source);
    for (size_t i = 0; i < 3; ++i) {
      double expected_coords = gsl::at(affine.offset, i);
      double expected_velocity = gsl::at(affine.offset_derivative, i);
      for (size_t j = 0; j < 3; ++j) {
        expected_coords += affine.matrix.get(i, j) * coords.get(j);
        expected_velocity += affine.matrix.get(i, j) * frame_velocity.get(j) +
                             affine.matrix_derivative.get(i, j) * coords.get(j);
        double expected_jacobian = 0.0;
        for (size_t k = 0; k < 3; ++k) {
          expected_jacobian += affine.matrix.get(i, k) * jacobian.get(k, j);
        }
        CHECK(result.jacobian.get(i, j) == approx(expected_jacobian));
      }
      CHECK(result.coords.get(i) == approx(expected_coords));
      CHECK(result.frame_velocity.get(i) == approx(expected_velocity));
    }
    // The inverse Jacobian inverts the Jacobian
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        double product = 0.0;
        for (size_t k = 0; k < 3; ++k) {
          product +=
              result.jacobian.get(i, k) * result.inverse_jacobian.get(k, j);
        }
        CHECK(product == approx(i == j ? 1.0 : 0.0));
      }
    }
  }
}

void test_identity_and_unsupported() {
  const auto functions_of_time = make_functions_of_time<3>();
  const domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                              domain::CoordinateMaps::Identity<3>>
      identity{domain::CoordinateMaps::Identity<3>{}};
  domain::CoordinateMaps::DeviceMapData data{};
  const auto device_identity =
      identity.device_map(0.4, functions_of_time, make_not_null(&data));
  REQUIRE(device_identity.has_value());
  CHECK(device_identity->is_identity());
  CHECK(device_identity->is_affine());
  const tnsr::I<double, 3, Frame::NoFrame> point{{{1.0, -2.0, 3.0}}};
  const auto mapped = (*device_identity)(point);
  CHECK(mapped.coords == point);
  CHECK(mapped.frame_velocity == tnsr::I<double, 3, Frame::NoFrame>{0.0});
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      CHECK(mapped.jacobian.get(i, j) == (i == j ? 1.0 : 0.0));
      CHECK(mapped.inverse_jacobian.get(i, j) == (i == j ? 1.0 : 0.0));
    }
  }

  // Maps without a device version give no device map
  const domain::CoordinateMap<
      Frame::Grid, Frame::Inertial,
      domain::CoordinateMaps::TimeDependent::CubicScale<3>>
      cubic_scale{domain::CoordinateMaps::TimeDependent::CubicScale<3>{
          outer_radius, "ExpansionA", "ExpansionB"}};
  CHECK_FALSE(
      cubic_scale.device_map(0.4, functions_of_time, make_not_null(&data))
          .has_value());
  CHECK(data.size() == 0);

  const domain::CoordinateMaps::DeviceMap<3> empty{};
  CHECK(empty.is_identity());
  domain::CoordinateMaps::DeviceMap<3> full{};
  for (size_t i = 0;
       i < domain::CoordinateMaps::DeviceMap<3>::maximum_number_of_stages;
       ++i) {
    full.push_back(
        domain::CoordinateMaps::TimeDependent::DeviceRotScaleTrans<3>{});
  }
  CHECK_THROWS_WITH(
      full.push_back(
          domain::CoordinateMaps::TimeDependent::DeviceRotScaleTrans<3>{}),
      Catch::Matchers::ContainsSubstring("holds at most 4 maps"));
}

void test_device_map_data() {
  domain::CoordinateMaps::DeviceMapData owned{};
  const auto [owned_host, owned_device] = owned.allocate(3);
  CHECK(owned_host.size() == 3);
  CHECK(owned_host.data() == owned_device);
  const auto [owned_host_2, owned_device_2] = owned.allocate(5);
  CHECK(owned_host_2.size() == 5);
  CHECK(owned_host_2.data() == owned_device_2);
  CHECK(owned_device_2 != owned_device);
  CHECK(owned.size() == 8);
  CHECK(owned.fits());

  std::vector<double> host(6);
  const std::vector<double> device(6);
  domain::CoordinateMaps::DeviceMapData buffers{gsl::make_span(host),
                                                device.data()};
  const auto [host_1, device_1] = buffers.allocate(4);
  CHECK(host_1.data() == host.data());
  CHECK(host_1.size() == 4);
  CHECK(device_1 == device.data());
  const auto [host_2, device_2] = buffers.allocate(2);
  CHECK(host_2.data() == &host[4]);
  CHECK(device_2 == &device[4]);
  CHECK(buffers.fits());
  // Too much for the buffers: the values can still be written
  const auto [host_3, device_3] = buffers.allocate(1);
  CHECK(host_3.size() == 1);
  host_3[0] = 1.0;
  CHECK(device_3 == nullptr);
  CHECK_FALSE(buffers.fits());
  CHECK(buffers.size() == 7);
}

using Shape = domain::CoordinateMaps::TimeDependent::Shape;
using Skew = domain::CoordinateMaps::TimeDependent::Skew;
using TransitionFunction = domain::CoordinateMaps::ShapeMapTransitionFunctions::
    ShapeMapTransitionFunction;
using SphereTransition =
    domain::CoordinateMaps::ShapeMapTransitionFunctions::SphereTransition;
using WedgeTransition =
    domain::CoordinateMaps::ShapeMapTransitionFunctions::Wedge;

// Functions of time for the shape map, with the l = 0 coefficient in a size
// function of time if `with_size`, random coefficients up to `l_max` except
// that the largest `number_of_tiny_l` l are below the truncation limit 1e-16,
// and for the skew map
FunctionsOfTimeMap make_shape_and_skew_functions_of_time(
    const gsl::not_null<std::mt19937*> generator, const size_t l_max,
    const bool with_size, const size_t number_of_tiny_l) {
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<2>;
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  ylm::SpherepackIterator iterator{l_max, l_max};
  std::array<DataVector, 3> shape{};
  for (auto& derivative : shape) {
    derivative = DataVector(iterator.spherepack_array_size(), 0.0);
  }
  for (iterator.reset(); iterator; ++iterator) {
    const size_t l = iterator.l();
    const double scale = l + number_of_tiny_l > l_max
                             ? 1.0e-17
                             : 1.0e-2 / (1.0 + static_cast<double>(l));
    for (auto& derivative : shape) {
      derivative[iterator()] = scale * distribution(*generator);
    }
  }
  if (with_size) {
    for (auto& derivative : shape) {
      derivative[0] = 0.0;
    }
  }
  FunctionsOfTimeMap functions_of_time{};
  functions_of_time["Shape"] = std::make_unique<Polynomial>(0.0, shape, 10.0);
  functions_of_time["Size"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{0.03}, {-0.004}, {0.0005}}}, 10.0);
  functions_of_time["Skew"] = std::make_unique<Polynomial>(
      0.0,
      std::array<DataVector, 3>{{{0.05, -0.03}, {0.01, 0.02}, {0.0, 0.002}}},
      10.0);
  return functions_of_time;
}

// Points at `center` plus `radii` in random directions within the wedge of
// `axis_index` and `sign` (or in any direction if `axis_index` is 3), and on
// the axes through the center that are in the wedge
std::vector<tnsr::I<double, 3, Frame::Grid>> points_around(
    const gsl::not_null<std::mt19937*> generator,
    const std::array<double, 3>& center, const double min_radius,
    const double max_radius, const size_t axis_index, const double sign) {
  std::uniform_real_distribution<double> radius_distribution{min_radius,
                                                             max_radius};
  std::uniform_real_distribution<double> component_distribution{-0.9, 0.9};
  std::vector<std::array<double, 3>> directions{};
  for (size_t p = 0; p < 15; ++p) {
    std::array<double, 3> direction{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(direction, i) = component_distribution(*generator);
    }
    if (axis_index < 3) {
      gsl::at(direction, axis_index) = sign;
    }
    directions.push_back(direction);
  }
  // The poles of the spherical harmonics, and close to them
  for (const double z : {1.0, -1.0}) {
    if (axis_index == 3 or (axis_index == 2 and z == sign)) {
      directions.push_back({{0.0, 0.0, z}});
      directions.push_back({{1.0e-9, -2.0e-9, z}});
    }
  }
  std::vector<tnsr::I<double, 3, Frame::Grid>> points{};
  for (auto& direction : directions) {
    const double norm = sqrt(square(direction[0]) + square(direction[1]) +
                             square(direction[2]));
    const double radius = radius_distribution(*generator);
    tnsr::I<double, 3, Frame::Grid> point{};
    for (size_t i = 0; i < 3; ++i) {
      point.get(i) = gsl::at(center, i) + radius * gsl::at(direction, i) / norm;
    }
    points.push_back(point);
  }
  return points;
}

// Checks the shape map with `transition` at points with radii in
// [`min_radius`, `max_radius`] around `center` (see `points_around`), for
// expansions with and without a size function of time and truncation if
// `all_expansions`, else for one of them (chosen by `axis_index` and `sign`)
void check_shape(const gsl::not_null<std::mt19937*> generator,
                 const std::array<double, 3>& center,
                 const TransitionFunction& transition, const double min_radius,
                 const double max_radius, const size_t axis_index,
                 const double sign, const bool all_expansions) {
  const double time = 0.7;
  const std::array<std::pair<size_t, size_t>, 3> expansions{
      {{2, 0}, {8, 0}, {10, 3}}};
  for (size_t i = 0; i < 2 * expansions.size(); ++i) {
    const bool with_size = i % 2 == 1;
    const auto& [l_max, number_of_tiny_l] = gsl::at(expansions, i / 2);
    if (not all_expansions and i != (2 * axis_index + (sign > 0.0 ? 1 : 0)) %
                                        (2 * expansions.size())) {
      continue;
    }
    {
      CAPTURE(with_size);
      CAPTURE(l_max);
      CAPTURE(number_of_tiny_l);
      const auto functions_of_time = make_shape_and_skew_functions_of_time(
          generator, l_max, with_size, number_of_tiny_l);
      const domain::CoordinateMap<Frame::Grid, Frame::Inertial, Shape> map{
          Shape{center, 1.0e-16, transition.get_clone(), "Shape",
                with_size ? std::optional<std::string>{"Size"} : std::nullopt}};
      check_points_against_host<3>(
          map, time, functions_of_time,
          points_around(generator, center, min_radius, max_radius, axis_index,
                        sign),
          false, Approx::custom().epsilon(1.0e-13).scale(1.0));
      // The data has the size of the full expansion, regardless of truncation
      domain::CoordinateMaps::DeviceMapData data{};
      const auto device_map =
          map.device_map(time, functions_of_time, make_not_null(&data));
      CHECK(
          data.size() ==
          domain::CoordinateMaps::TimeDependent::DeviceShape::number_of_values(
              l_max));
      CHECK(device_map->stages[0].shape.l_max ==
            std::min(l_max, number_of_tiny_l == 0
                                ? l_max
                                : l_max - number_of_tiny_l + 1));
    }
  }
}

void test_shape(const gsl::not_null<std::mt19937*> generator) {
  const std::array<double, 3> center{{0.3, -0.2, 0.1}};
  {
    INFO("SphereTransition");
    check_shape(generator, center, SphereTransition{1.0, 5.0}, 1.05, 4.9, 3,
                1.0, true);
    check_shape(generator, center, SphereTransition{1.0, 5.0, false, true}, 0.1,
                0.95, 3, 1.0, true);
  }
  using Axis = WedgeTransition::Axis;
  for (const Axis axis : {Axis::PlusZ, Axis::MinusZ, Axis::PlusY, Axis::MinusY,
                          Axis::PlusX, Axis::MinusX}) {
    const auto axis_value = static_cast<int>(axis);
    const auto axis_index = static_cast<size_t>(std::abs(axis_value) - 1);
    const double sign = axis_value > 0 ? 1.0 : -1.0;
    CAPTURE(axis_value);
    const std::array<double, 3> offset_center{{0.5, -0.3, 0.25}};
    {
      INFO("Wedge transition ending at the cube");
      check_shape(generator, center,
                  WedgeTransition{center, 1.0, 1.0, center, 6.0, 0.0, axis},
                  1.05, 3.0, axis_index, sign, false);
    }
    {
      INFO("Wedge transition ending at a sphere");
      check_shape(generator, center,
                  WedgeTransition{center, 1.0, 1.0, center, 4.0, 1.0, axis},
                  1.05, 3.8, axis_index, sign, false);
    }
    {
      INFO("Wedge transition with an offset outer center");
      check_shape(
          generator, center,
          WedgeTransition{center, 1.0, 1.0, offset_center, 6.0, 0.0, axis},
          1.05, 2.6, axis_index, sign, false);
      check_shape(
          generator, center,
          WedgeTransition{center, 1.0, 1.0, offset_center, 6.0, 0.6, axis},
          1.05, 2.6, axis_index, sign, false);
    }
    {
      INFO("Wedge transition between partly spherical surfaces");
      check_shape(generator, center,
                  WedgeTransition{center, 1.0, 0.3, center, 6.0, 0.5, axis},
                  1.05, 3.0, axis_index, sign, false);
    }
    {
      INFO("Reversed wedge transition");
      check_shape(
          generator, center,
          WedgeTransition{center, 1.0, 0.0, center, 4.0, 1.0, axis, true}, 1.05,
          3.8, axis_index, sign, false);
    }
  }
  {
    INFO("Interior wedge transition");
    check_shape(
        generator, center,
        WedgeTransition{center, 1.0, 1.0, center, 6.0, 0.0, Axis::Interior},
        0.1, 0.95, 3, 1.0, true);
  }
}

void test_skew(const gsl::not_null<std::mt19937*> generator) {
  const auto functions_of_time =
      make_shape_and_skew_functions_of_time(generator, 2, false, 0);
  const domain::CoordinateMap<Frame::Grid, Frame::Inertial, Skew> map{
      Skew{"Skew", {{0.4, -0.2, 0.1}}, 30.0}};
  auto points = points_around(generator, {{0.0, 0.0, 0.0}}, 0.0, 29.9, 3, 1.0);
  // Where the width of the map is exactly 1 and 0
  points.emplace_back(0.0);
  points.emplace_back(std::array<double, 3>{{0.0, 18.0, 24.0}});
  check_points_against_host<3>(map, 0.7, functions_of_time, points, false);
}

// The maps of the blocks around the excisions of a binary black hole domain
void test_binary_chain(const gsl::not_null<std::mt19937*> generator) {
  using RotScaleTrans = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
  auto functions_of_time =
      make_shape_and_skew_functions_of_time(generator, 8, true, 0);
  for (auto& [name, function] : make_functions_of_time<3>()) {
    functions_of_time[name] = std::move(function);
  }
  const std::array<double, 3> center{{3.0, 0.2, -0.1}};
  const domain::CoordinateMap<Frame::Grid, Frame::Inertial, Shape, Skew,
                              RotScaleTrans>
      map{Shape{center, 1.0e-16,
                std::make_unique<WedgeTransition>(
                    center, 1.0, 1.0, center, 6.0, 0.0,
                    WedgeTransition::Axis::MinusY),
                "Shape", "Size"},
          Skew{"Skew", {{0.4, -0.2, 0.1}}, 30.0},
          RotScaleTrans{
              std::pair<std::string, std::string>{"ExpansionA", "ExpansionB"},
              "Rotation", "Translation", 30.0, 60.0,
              RotScaleTrans::BlockRegion::Inner}};
  domain::CoordinateMaps::DeviceMapData data{};
  CHECK(map.device_map(1.3, functions_of_time, make_not_null(&data))
            ->number_of_stages == 3);
  check_points_against_host<3>(
      map, 1.3, functions_of_time,
      points_around(generator, center, 1.05, 3.0, 1, -1.0), false,
      Approx::custom().epsilon(1.0e-13).scale(1.0));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Domain.CoordinateMaps.DeviceMap", "[Domain][Unit]") {
  MAKE_GENERATOR(generator);
  test_rot_scale_trans<2>(make_not_null(&generator));
  test_rot_scale_trans<3>(make_not_null(&generator));
  test_chain(make_not_null(&generator));
  test_affine(make_not_null(&generator));
  test_identity_and_unsupported();
  test_device_map_data();
  test_shape(make_not_null(&generator));
  test_skew(make_not_null(&generator));
  test_binary_chain(make_not_null(&generator));
}
