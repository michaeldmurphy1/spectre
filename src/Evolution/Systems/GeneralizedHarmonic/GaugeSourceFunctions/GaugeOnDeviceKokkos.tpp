// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.tpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/HalfPiPhiTwoNormals.tpp"
#include "PointwiseFunctions/GeneralRelativity/ThreePlusOneKokkos.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"

#ifdef SPECTRE_KOKKOS
namespace gh::gauges {
KOKKOS_FUNCTION inline void DampedHarmonicOnDevice::operator()(
    const gsl::not_null<tnsr::a<double, 3, Frame::Inertial>*> gauge_h,
    const gsl::not_null<tnsr::ab<double, 3, Frame::Inertial>*> d4_gauge_h,
    const tnsr::aa<double, 3, Frame::Inertial>& spacetime_metric,
    const tnsr::aa<double, 3, Frame::Inertial>& pi,
    const tnsr::iaa<double, 3, Frame::Inertial>& phi,
    const tnsr::I<double, 3, Frame::Inertial>& inertial_coords) const {
  // The 3+1 quantities, as `gh::TimeDerivative` computes them
  const auto [det_spatial_metric, inverse_spatial_metric] =
      gr::device::determinant_and_inverse(
          gr::device::spatial_metric(spacetime_metric));
  const auto shift =
      gr::device::shift(spacetime_metric, inverse_spatial_metric);
  const Scalar<double> lapse{gr::device::lapse(spacetime_metric, shift)};
  const Scalar<double> sqrt_det_spatial_metric{sqrt(det_spatial_metric)};
  Scalar<double> half_pi_two_normals{};
  tnsr::i<double, 3, Frame::Inertial> half_phi_two_normals{};
  half_pi_and_phi_two_normals(
      make_not_null(&half_pi_two_normals), make_not_null(&half_phi_two_normals),
      gr::device::spacetime_normal_vector(get(lapse), shift), pi, phi);
  // The spacetime derivative of the spacetime metric, with the time
  // derivative without the constraint terms
  tnsr::abb<double, 3, Frame::Inertial> d4_spacetime_metric{};
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = a; b < 4; ++b) {
      d4_spacetime_metric.get(0, a, b) = -get(lapse) * pi.get(a, b);
      for (size_t m = 0; m < 3; ++m) {
        d4_spacetime_metric.get(0, a, b) += shift.get(m) * phi.get(m, a, b);
        d4_spacetime_metric.get(m + 1, a, b) = phi.get(m, a, b);
      }
    }
  }
  // The damped harmonic gauge without roll-on doesn't depend on the time
  constexpr double unused = std::numeric_limits<double>::signaling_NaN();
  DampedHarmonicGauge_detail::damped_harmonic_impl<false, 3, Frame::Inertial,
                                                   double>(
      gauge_h, d4_gauge_h, nullptr, nullptr, lapse, shift,
      sqrt_det_spatial_metric, inverse_spatial_metric, d4_spacetime_metric,
      half_pi_two_normals, half_phi_two_normals, spacetime_metric, phi, unused,
      inertial_coords, amplitudes[0], amplitudes[1], amplitudes[2],
      exponents[0], exponents[1], exponents[2], unused, unused,
      spatial_decay_width);
}
}  // namespace gh::gauges
#endif  // SPECTRE_KOKKOS
