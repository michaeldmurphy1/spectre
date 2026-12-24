// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"

namespace domain::CoordinateMaps::TimeDependent {
/*!
 * \brief The `Skew` map at one time, in a form that device kernels can
 * evaluate.
 *
 * \details The host fills this with `Skew::device_map` from the function of
 * time at that time. `apply` then evaluates the map, its Jacobian and the
 * frame velocity at a point with the formulas of `Skew::operator()`,
 * `Skew::jacobian` and `Skew::frame_velocity`, so the two agree to roundoff.
 * See `Skew` for the formulas.
 */
struct DeviceSkew {
  std::array<double, 3> center{};
  /// \f$1/R^2\f$ for the outer radius \f$R\f$
  double one_over_outer_radius_squared = 1.0;
  /// \f$\tan F_y(t)\f$ and \f$\tan F_z(t)\f$
  std::array<double, 2> tan_angles{};
  /// \f$\dot{F}_y(t) (1 + \tan^2 F_y(t))\f$ and the same for \f$z\f$
  std::array<double, 2> tan_angle_derivatives{};

  /*!
   * \brief Compute the Jacobian and the frame velocity of the map at `point`,
   * and then map `point`.
   */
  KOKKOS_FUNCTION void apply(
      gsl::not_null<std::array<double, 3>*> point,
      gsl::not_null<tnsr::Ij<double, 3, Frame::NoFrame>*> jacobian,
      gsl::not_null<std::array<double, 3>*> frame_velocity) const;

 private:
  // As `equal_within_roundoff` with its default tolerance
  KOKKOS_FUNCTION static bool equal_within_roundoff(double lhs, double rhs);
};

KOKKOS_FUNCTION inline bool DeviceSkew::equal_within_roundoff(
    const double lhs, const double rhs) {
  const double eps = 100.0 * 2.220446049250313e-16;
  const double abs_lhs = std::abs(lhs);
  const double abs_rhs = std::abs(rhs);
  return std::abs(lhs - rhs) <=
         ((abs_lhs > abs_rhs ? abs_lhs : abs_rhs) + 1.0) * eps;
}

KOKKOS_FUNCTION inline void DeviceSkew::apply(
    const gsl::not_null<std::array<double, 3>*> point,
    const gsl::not_null<tnsr::Ij<double, 3, Frame::NoFrame>*> jacobian,
    const gsl::not_null<std::array<double, 3>*> frame_velocity) const {
  const std::array<double, 3>& source = *point;
  // As `Skew::get_width` and `Skew::get_width_deriv`
  const double lambda =
      one_over_outer_radius_squared *
      (source[0] * source[0] + source[1] * source[1] + source[2] * source[2]);
  double width = 0.0;
  double width_derivative_factor = 0.0;
  if (equal_within_roundoff(lambda, 0.0)) {
    width = 1.0;
  } else if (not equal_within_roundoff(lambda, 1.0)) {
    width = 0.5 * (1.0 + std::cos(M_PI * lambda));
    width_derivative_factor =
        -one_over_outer_radius_squared * M_PI * std::sin(M_PI * lambda);
  }

  const double y_offset = source[1] - center[1];
  const double z_offset = source[2] - center[2];
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      jacobian->get(i, j) = i == j ? 1.0 : 0.0;
    }
  }
  // As `Skew::jacobian`
  const double tan_sum = -tan_angles[0] * y_offset - tan_angles[1] * z_offset;
  get<0, 0>(*jacobian) += width_derivative_factor * source[0] * tan_sum;
  get<0, 1>(*jacobian) =
      width_derivative_factor * source[1] * tan_sum + width * -tan_angles[0];
  get<0, 2>(*jacobian) =
      width_derivative_factor * source[2] * tan_sum + width * -tan_angles[1];

  (*frame_velocity)[0] = -1.0 * width *
                         (tan_angle_derivatives[0] * y_offset +
                          tan_angle_derivatives[1] * z_offset);
  (*frame_velocity)[1] = 0.0;
  (*frame_velocity)[2] = 0.0;

  (*point)[0] -= width * (tan_angles[0] * y_offset + tan_angles[1] * z_offset);
}
}  // namespace domain::CoordinateMaps::TimeDependent
