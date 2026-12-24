// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ShapeMapTransitionFunctions/DeviceTransition.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"

namespace domain::CoordinateMaps::TimeDependent {
/*!
 * \brief The `Shape` map at one time, in a form that device kernels can
 * evaluate.
 *
 * \details The host fills this with `Shape::device_map` from the functions of
 * time at that time. `apply` then evaluates the map, its Jacobian and the frame
 * velocity at a point like `Shape::coords_frame_velocity_jacobian`. See `Shape`
 * for the formulas.
 *
 * The spherical harmonic expansion \f$\Sigma = \sum_{lm} \lambda_{lm}
 * Y_{lm}\f$, its angular gradient and its time derivative are evaluated at
 * every point, rather than cached, since the coefficients change in time and
 * the angles of the points don't. With the unit vector \f$n^i\f$ from the
 * center to the point, the SPHEREPACK expansion (see `ylm::Spherepack`) is
 * written as a polynomial in \f$n^i\f$,
 *
 * \f{align}{
 * \Sigma = \sum_{m=0}^{l_{\max}} \sum_{l=m}^{l_{\max}} Q_l^m(n^z)
 *   \left(a'_{lm} \mathrm{Re}(w^m) - b_{lm} \mathrm{Im}(w^m)\right),
 * \f}
 *
 * with \f$w = n^x + i n^y = \sin\theta e^{i\phi}\f$, \f$Q_l^m(\cos\theta) =
 * \bar{P}_l^m(\cos\theta) / \sin^m\theta\f$ (which satisfies the recurrence of
 * \f$\bar{P}_l^m\f$ in \f$l\f$), and \f$a'_{lm}\f$ the SPHEREPACK coefficients
 * \f$a_{lm}\f$ with the factor \f$1/2\f$ of \f$m = 0\f$. The gradient of
 * \f$\Sigma\f$ is then the derivative of this polynomial projected onto the
 * sphere, which is regular at the poles. Since the host evaluates the
 * expansion with SPHEREPACK instead, the two agree to roundoff.
 *
 * The coefficients are in the memory at `coefficients` (see
 * `domain::CoordinateMaps::DeviceMapData`): for \f$m = 0, \ldots, l_{\max}\f$
 * and then \f$l = m, \ldots, l_{\max}\f$, the
 * `values_per_coefficient` values \f$a'_{lm}\f$, \f$b_{lm}\f$, their time
 * derivatives, and the factors \f$\alpha\f$ and \f$\beta\f$ of the recurrence
 * \f$Q_l^m = \alpha n^z Q_{l-1}^m + \beta Q_{l-2}^m\f$ (with \f$\alpha =
 * Q_m^m\f$ for \f$l = m\f$).
 */
struct DeviceShape {
  static constexpr size_t values_per_coefficient = 6;

  /// The number of values at `coefficients` for an expansion up to `l_max`
  static constexpr size_t number_of_values(const size_t l_max) {
    return values_per_coefficient * (l_max + 1) * (l_max + 2) / 2;
  }

  std::array<double, 3> center{};
  size_t l_max = 0;
  const double* coefficients = nullptr;
  ShapeMapTransitionFunctions::DeviceTransition transition{};

  /*!
   * \brief Compute the Jacobian and the frame velocity of the map at `point`,
   * and then map `point`.
   */
  KOKKOS_FUNCTION void apply(
      gsl::not_null<std::array<double, 3>*> point,
      gsl::not_null<tnsr::Ij<double, 3, Frame::NoFrame>*> jacobian,
      gsl::not_null<std::array<double, 3>*> frame_velocity) const;
};

KOKKOS_INLINE_FUNCTION void DeviceShape::apply(
    const gsl::not_null<std::array<double, 3>*> point,
    const gsl::not_null<tnsr::Ij<double, 3, Frame::NoFrame>*> jacobian,
    const gsl::not_null<std::array<double, 3>*> frame_velocity) const {
  std::array<double, 3> centered_coords{};
  for (size_t i = 0; i < 3; ++i) {
    centered_coords[i] = (*point)[i] - center[i];
  }
  const double radius = std::sqrt(centered_coords[0] * centered_coords[0] +
                                  centered_coords[1] * centered_coords[1] +
                                  centered_coords[2] * centered_coords[2]);
  // The angles of the center are those of the z axis, as on the host
  std::array<double, 3> unit_vector{{0.0, 0.0, 1.0}};
  if (radius > 0.0) {
    for (size_t i = 0; i < 3; ++i) {
      unit_vector[i] = centered_coords[i] / radius;
    }
  }

  // The expansion, the derivatives of its polynomial in the unit vector, and
  // its time derivative
  double distortion = 0.0;
  std::array<double, 3> polynomial_gradient{};
  double distortion_velocity = 0.0;
  // Re(w^m), Im(w^m) and the same for m - 1
  double re_w_m = 1.0;
  double im_w_m = 0.0;
  double re_w_m_minus_one = 0.0;
  double im_w_m_minus_one = 0.0;
  const double* coefficient = coefficients;
  for (size_t m = 0; m <= l_max; ++m) {
    double q_minus_one = 0.0;
    double q_minus_two = 0.0;
    double dq_minus_one = 0.0;
    double dq_minus_two = 0.0;
    double sum_a = 0.0;
    double sum_b = 0.0;
    double sum_da = 0.0;
    double sum_db = 0.0;
    double sum_a_dot = 0.0;
    double sum_b_dot = 0.0;
    for (size_t l = m; l <= l_max; ++l, coefficient += values_per_coefficient) {
      // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
      const double alpha = coefficient[4];
      const double beta = coefficient[5];
      double q = alpha;
      double dq = 0.0;
      if (l != m) {
        q = alpha * unit_vector[2] * q_minus_one + beta * q_minus_two;
        dq = alpha * (q_minus_one + unit_vector[2] * dq_minus_one) +
             beta * dq_minus_two;
      }
      sum_a += q * coefficient[0];
      sum_b += q * coefficient[1];
      sum_a_dot += q * coefficient[2];
      sum_b_dot += q * coefficient[3];
      sum_da += dq * coefficient[0];
      sum_db += dq * coefficient[1];
      // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
      q_minus_two = q_minus_one;
      q_minus_one = q;
      dq_minus_two = dq_minus_one;
      dq_minus_one = dq;
    }
    distortion += sum_a * re_w_m - sum_b * im_w_m;
    distortion_velocity += sum_a_dot * re_w_m - sum_b_dot * im_w_m;
    polynomial_gradient[2] += sum_da * re_w_m - sum_db * im_w_m;
    if (m > 0) {
      // d(w^m)/dn^x = m w^(m-1) and d(w^m)/dn^y = i m w^(m-1)
      const auto m_double = static_cast<double>(m);
      polynomial_gradient[0] +=
          m_double * (sum_a * re_w_m_minus_one - sum_b * im_w_m_minus_one);
      polynomial_gradient[1] -=
          m_double * (sum_a * im_w_m_minus_one + sum_b * re_w_m_minus_one);
    }
    re_w_m_minus_one = re_w_m;
    im_w_m_minus_one = im_w_m;
    re_w_m =
        re_w_m_minus_one * unit_vector[0] - im_w_m_minus_one * unit_vector[1];
    im_w_m =
        re_w_m_minus_one * unit_vector[1] + im_w_m_minus_one * unit_vector[0];
  }
  // The radius times the Cartesian gradient of the expansion
  const double radial_part = polynomial_gradient[0] * unit_vector[0] +
                             polynomial_gradient[1] * unit_vector[1] +
                             polynomial_gradient[2] * unit_vector[2];
  std::array<double, 3> distortion_gradient{};
  for (size_t i = 0; i < 3; ++i) {
    distortion_gradient[i] =
        polynomial_gradient[i] - unit_vector[i] * radial_part;
  }

  double transition_function = 0.0;
  double transition_over_radius = 0.0;
  std::array<double, 3> transition_gradient{};
  transition.evaluate(make_not_null(&transition_function),
                      make_not_null(&transition_over_radius),
                      make_not_null(&transition_gradient), centered_coords);

  // As `Shape::coords_frame_velocity_jacobian`
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      jacobian->get(i, j) = -centered_coords[i] *
                            (transition_gradient[j] * distortion +
                             distortion_gradient[j] * transition_over_radius);
    }
    jacobian->get(i, i) += 1.0 - distortion * transition_function;
    (*frame_velocity)[i] =
        -centered_coords[i] * distortion_velocity * transition_function;
    (*point)[i] = center[i] +
                  centered_coords[i] * (1.0 - distortion * transition_function);
  }
}
}  // namespace domain::CoordinateMaps::TimeDependent
