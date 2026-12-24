// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/Math.hpp"

namespace domain::CoordinateMaps::ShapeMapTransitionFunctions {
/// The data of a `SphereTransition` for `DeviceTransition`
struct DeviceSphereTransition {
  double a = 0.0;
  double b = 0.0;
  double inverse_cube_r_min = 0.0;
  bool interior = false;
};

/// The data of a `Wedge` transition for `DeviceTransition`
struct DeviceWedgeTransition {
  double inner_radius = 0.0;
  double inner_sphericity = 1.0;
  double outer_radius = 0.0;
  double outer_sphericity = 1.0;
  double outer_half_cube_length = 0.0;
  std::array<double, 3> projection_center{};
  /// Whether the axis is `Wedge::Axis::Interior`, in which case `axis_index`
  /// and `axis_sign` are unused
  bool interior = false;
  size_t axis_index = 0;
  double axis_sign = 1.0;
  bool reverse = false;
};

/// The kinds of transitions a `DeviceTransition` can hold
enum class DeviceTransitionKind { Sphere, Wedge };

/*!
 * \brief A `ShapeMapTransitionFunction` in a form that device kernels can
 * evaluate.
 *
 * \details The host fills this with
 * `ShapeMapTransitionFunction::device_transition`. `evaluate` computes the
 * transition function \f$G = f/r\f$, \f$G/r\f$ and the gradient of \f$G\f$ at
 * centered coordinates with the formulas of the host's `operator()` and
 * `gradient`, so the two agree to roundoff. Like the shape map on the device,
 * this doesn't check that the coordinates are in the region of the transition
 * function.
 */
struct DeviceTransition {
  DeviceTransitionKind kind = DeviceTransitionKind::Sphere;
  DeviceSphereTransition sphere{};
  DeviceWedgeTransition wedge{};

  KOKKOS_FUNCTION void evaluate(
      gsl::not_null<double*> transition, gsl::not_null<double*> over_radius,
      gsl::not_null<std::array<double, 3>*> gradient,
      const std::array<double, 3>& centered_coords) const;

 private:
  KOKKOS_FUNCTION void evaluate_sphere(
      gsl::not_null<double*> transition, gsl::not_null<double*> over_radius,
      gsl::not_null<std::array<double, 3>*> gradient,
      const std::array<double, 3>& centered_coords) const;
  KOKKOS_FUNCTION void evaluate_wedge(
      gsl::not_null<double*> transition, gsl::not_null<double*> over_radius,
      gsl::not_null<std::array<double, 3>*> gradient,
      const std::array<double, 3>& centered_coords) const;
  // As `Wedge::lambda_sphere`
  KOKKOS_FUNCTION double wedge_lambda_sphere(
      const std::array<double, 3>& centered_coords, double radius) const;
  // As `Wedge::lambda_cube` for the axis of the wedge
  KOKKOS_FUNCTION double wedge_lambda_cube(
      const std::array<double, 3>& centered_coords) const;
};

namespace DeviceTransition_detail {
KOKKOS_INLINE_FUNCTION double clamp_to_unit_interval(const double value) {
  return value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
}

KOKKOS_INLINE_FUNCTION double magnitude(const std::array<double, 3>& vector) {
  return std::sqrt(vector[0] * vector[0] + vector[1] * vector[1] +
                   vector[2] * vector[2]);
}

KOKKOS_INLINE_FUNCTION double dot(const std::array<double, 3>& first,
                                  const std::array<double, 3>& second) {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

// As `equal_within_roundoff` with its default tolerance
KOKKOS_INLINE_FUNCTION bool equal_within_roundoff(const double lhs,
                                                  const double rhs) {
  const double eps = 100.0 * 2.220446049250313e-16;
  const double abs_lhs = std::abs(lhs);
  const double abs_rhs = std::abs(rhs);
  return std::abs(lhs - rhs) <=
         ((abs_lhs > abs_rhs ? abs_lhs : abs_rhs) + 1.0) * eps;
}

// As `smallest_root_greater_than_value_within_roundoff`, with the roots of
// `gsl_poly_solve_quadratic`. Assumes there are two real roots and one of them
// is greater than `value` (the result is NaN if there are no real roots).
KOKKOS_INLINE_FUNCTION double smallest_root_greater_than_value_within_roundoff(
    const double a, const double b, const double c, const double value) {
  const double discriminant = b * b - 4.0 * a * c;
  double root_0 = 0.0;
  double root_1 = 0.0;
  if (discriminant == 0.0) {
    root_0 = -0.5 * b / a;
    root_1 = root_0;
  } else if (b == 0.0) {
    const double root = std::sqrt(-c / a);
    root_0 = -root;
    root_1 = root;
  } else {
    const double sign_b = b > 0.0 ? 1.0 : -1.0;
    const double temp = -0.5 * (b + sign_b * std::sqrt(discriminant));
    const double first = temp / a;
    const double second = c / temp;
    root_0 = first < second ? first : second;
    root_1 = first < second ? second : first;
  }
  return (root_0 < value and not equal_within_roundoff(root_0, value)) ? root_1
                                                                       : root_0;
}
}  // namespace DeviceTransition_detail

KOKKOS_INLINE_FUNCTION void DeviceTransition::evaluate(
    const gsl::not_null<double*> transition,
    const gsl::not_null<double*> over_radius,
    const gsl::not_null<std::array<double, 3>*> gradient,
    const std::array<double, 3>& centered_coords) const {
  if (kind == DeviceTransitionKind::Sphere) {
    evaluate_sphere(transition, over_radius, gradient, centered_coords);
  } else {
    evaluate_wedge(transition, over_radius, gradient, centered_coords);
  }
}

KOKKOS_INLINE_FUNCTION void DeviceTransition::evaluate_sphere(
    const gsl::not_null<double*> transition,
    const gsl::not_null<double*> over_radius,
    const gsl::not_null<std::array<double, 3>*> gradient,
    const std::array<double, 3>& centered_coords) const {
  const double radius = DeviceTransition_detail::magnitude(centered_coords);
  if (sphere.interior) {
    *transition = sphere.inverse_cube_r_min * integer_pow(radius, 2);
    *over_radius = sphere.inverse_cube_r_min * integer_pow(radius, 1);
    for (size_t i = 0; i < 3; ++i) {
      (*gradient)[i] = 2.0 * sphere.inverse_cube_r_min * centered_coords[i];
    }
    return;
  }
  const double f = DeviceTransition_detail::clamp_to_unit_interval(
      sphere.a * radius + sphere.b);
  *transition = f / integer_pow(radius, 1);
  *over_radius = f / integer_pow(radius, 2);
  const double factor = sphere.a / DeviceTransition_detail::dot(
                                       centered_coords, centered_coords) -
                        f / integer_pow(radius, 3);
  for (size_t i = 0; i < 3; ++i) {
    (*gradient)[i] = centered_coords[i] * factor;
  }
}

KOKKOS_INLINE_FUNCTION double DeviceTransition::wedge_lambda_sphere(
    const std::array<double, 3>& centered_coords, const double radius) const {
  const double a = radius * radius;
  const double b = 2.0 * DeviceTransition_detail::dot(centered_coords,
                                                      wedge.projection_center);
  const double c = DeviceTransition_detail::dot(wedge.projection_center,
                                                wedge.projection_center) -
                   wedge.outer_radius * wedge.outer_radius;
  return DeviceTransition_detail::
      smallest_root_greater_than_value_within_roundoff(
          a, b, c, -100.0 * 2.220446049250313e-16);
}

KOKKOS_INLINE_FUNCTION double DeviceTransition::wedge_lambda_cube(
    const std::array<double, 3>& centered_coords) const {
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index)
  const double factor = wedge.axis_sign * wedge.outer_half_cube_length -
                        wedge.projection_center[wedge.axis_index];
  return factor / centered_coords[wedge.axis_index];
  // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
}

KOKKOS_INLINE_FUNCTION void DeviceTransition::evaluate_wedge(
    const gsl::not_null<double*> transition,
    const gsl::not_null<double*> over_radius,
    const gsl::not_null<std::array<double, 3>*> gradient,
    const std::array<double, 3>& centered_coords) const {
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index)
  const double radius = DeviceTransition_detail::magnitude(centered_coords);
  const double inverse_cube_inner_radius =
      1.0 / (wedge.inner_radius * wedge.inner_radius * wedge.inner_radius);
  if (wedge.interior) {
    *transition = inverse_cube_inner_radius * integer_pow(radius, 2);
    *over_radius = inverse_cube_inner_radius * integer_pow(radius, 1);
    for (size_t i = 0; i < 3; ++i) {
      (*gradient)[i] =
          2.0 / (wedge.inner_radius * wedge.inner_radius * wedge.inner_radius) *
          centered_coords[i];
    }
    return;
  }

  // As `Wedge::compute_lambda`, keeping both lambdas for the gradient
  double lambda_sphere = 0.0;
  double lambda_cube = 0.0;
  double lambda = 0.0;
  if (wedge.outer_sphericity == 1.0) {
    lambda_sphere = wedge_lambda_sphere(centered_coords, radius);
    lambda = lambda_sphere;
  } else if (wedge.outer_sphericity == 0.0) {
    lambda_cube = wedge_lambda_cube(centered_coords);
    lambda = lambda_cube;
  } else {
    lambda_cube = wedge_lambda_cube(centered_coords);
    lambda_sphere = wedge_lambda_sphere(centered_coords, radius);
    lambda = (1.0 - wedge.outer_sphericity) * lambda_cube +
             wedge.outer_sphericity * lambda_sphere;
  }

  // As `Wedge::compute_inner_surface_vector` and its magnitude
  const double axis_coord = centered_coords[wedge.axis_index];
  double inner_distance = wedge.inner_radius;
  if (wedge.inner_sphericity != 1.0) {
    const double non_spherical_contribution = (1.0 - wedge.inner_sphericity) /
                                              std::sqrt(3.0) * radius /
                                              std::abs(axis_coord);
    std::array<double, 3> inner_vector{};
    for (size_t i = 0; i < 3; ++i) {
      inner_vector[i] = wedge.inner_radius *
                        (non_spherical_contribution + wedge.inner_sphericity) *
                        centered_coords[i] / radius;
    }
    inner_distance = DeviceTransition_detail::magnitude(inner_vector);
  }
  std::array<double, 3> outer_vector{};
  for (size_t i = 0; i < 3; ++i) {
    outer_vector[i] = lambda * centered_coords[i];
  }
  const double outer_distance =
      DeviceTransition_detail::magnitude(outer_vector);

  // As `Wedge::call_impl`
  double f = (outer_distance - radius) / (outer_distance - inner_distance);
  if (wedge.reverse) {
    f = 1.0 - f;
  }
  f = DeviceTransition_detail::clamp_to_unit_interval(f);
  *transition = f / integer_pow(radius, 1);
  *over_radius = f / integer_pow(radius, 2);

  // As `Wedge::gradient_impl`
  const double one_over_radius = 1.0 / radius;
  std::array<double, 3> lambda_gradient{};
  if (wedge.outer_sphericity != 0.0) {
    // As `Wedge::lambda_sphere_gradient`
    const double denominator =
        lambda_sphere * (radius * radius) +
        DeviceTransition_detail::dot(centered_coords, wedge.projection_center);
    for (size_t i = 0; i < 3; ++i) {
      lambda_gradient[i] =
          -1.0 * lambda_sphere *
          (lambda_sphere * centered_coords[i] + wedge.projection_center[i]) /
          denominator;
    }
  }
  if (wedge.outer_sphericity != 1.0) {
    // As `Wedge::lambda_cube_gradient`
    std::array<double, 3> cube_gradient{};
    cube_gradient[wedge.axis_index] = -lambda_cube / axis_coord;
    for (size_t i = 0; i < 3; ++i) {
      lambda_gradient[i] =
          wedge.outer_sphericity == 0.0
              ? cube_gradient[i]
              : (1.0 - wedge.outer_sphericity) * cube_gradient[i] +
                    wedge.outer_sphericity * lambda_gradient[i];
    }
  }
  std::array<double, 3> outer_gradient{};
  for (size_t i = 0; i < 3; ++i) {
    outer_gradient[i] = lambda * centered_coords[i] * one_over_radius +
                        lambda_gradient[i] * radius;
  }
  // As `Wedge::inner_surface_gradient`, which is zero for a spherical inner
  // surface
  std::array<double, 3> inner_gradient{};
  if (wedge.inner_sphericity != 1.0) {
    const size_t axis_plus_one = (wedge.axis_index + 1) % 3;
    const size_t axis_plus_two = (wedge.axis_index + 2) % 3;
    const double factor = wedge.inner_radius * (1.0 - wedge.inner_sphericity) /
                          std::sqrt(3.0) * one_over_radius /
                          std::abs(axis_coord);
    inner_gradient[wedge.axis_index] =
        factor * (-(radius * radius - axis_coord * axis_coord) / axis_coord);
    inner_gradient[axis_plus_one] = factor * centered_coords[axis_plus_one];
    inner_gradient[axis_plus_two] = factor * centered_coords[axis_plus_two];
  }
  const double one_over_distance_difference =
      1.0 / (outer_distance - inner_distance);
  const double f_over_radius_cubed = f / integer_pow(radius, 3);
  for (size_t i = 0; i < 3; ++i) {
    const double surface_gradient = wedge.inner_sphericity == 1.0
                                        ? outer_gradient[i]
                                        : outer_gradient[i] - inner_gradient[i];
    (*gradient)[i] = (outer_gradient[i] - centered_coords[i] * one_over_radius -
                      (outer_distance - radius) * surface_gradient *
                          one_over_distance_difference) *
                         one_over_distance_difference * one_over_radius *
                         (wedge.reverse ? -1.0 : 1.0) -
                     centered_coords[i] * f_over_radius_cubed;
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
}
}  // namespace domain::CoordinateMaps::ShapeMapTransitionFunctions
