// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.tpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

#include "DataStructures/Blaze/IntegerPow.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/TempBuffer.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedWaveHelpers.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/HalfPiPhiTwoNormals.hpp"
#include "PointwiseFunctions/GeneralRelativity/DerivativesOfSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/DerivSpatialMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/SpacetimeDerivativeOfSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/SpatialDerivOfLapse.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/SpatialDerivOfShift.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/TimeDerivOfLapse.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/TimeDerivOfShift.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/TimeDerivOfSpatialMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/InverseSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeNormalVector.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/SetNumberOfGridPoints.hpp"
#include "Utilities/TMPL.hpp"

namespace gh::gauges {
namespace DampedHarmonicGauge_detail {
// Roll-on function for the damped harmonic gauge.
//
// For times after \f$t_0\f$, compute the roll-on function
// \f$ R(t) = 1 - \exp(-((t - t_0)/\sigma_t)^4]) \f$,
// and return \f$ R(t) = 0\f$ at times before.
double roll_on_function(const double time, const double t_start,
                        const double sigma_t) {
  if (time < t_start) {
    return 0.;
  }
  return 1. - exp(-pow<4>((time - t_start) / sigma_t));
}

// Time derivative of the damped harmonic gauge roll-on function.
//
// \details Compute the time derivative:
// \f{align*}
// \partial_0 R(t) = 4 exp[-((t - t0)/\sigma_t)^4] (t - t0)^3 / sigma_t^4
double time_deriv_of_roll_on_function(const double time, const double t_start,
                                      const double sigma_t) {
  if (time < t_start) {
    return 0.;
  }
  const double time_since_start_over_sigma = (time - t_start) / sigma_t;
  return exp(-pow<4>(time_since_start_over_sigma)) * 4. *
         pow<3>(time_since_start_over_sigma) / sigma_t;
}
}  // namespace DampedHarmonicGauge_detail

// The `DataVector` functions only run on the host. In nvcc's device pass
// they would instantiate `damped_harmonic_impl` for `DataVector`s, so that
// nvcc infers device versions of the members of their `Variables`.
#ifndef SPECTRE_KOKKOS_DEVICE_PASS
template <size_t SpatialDim, typename Frame>
void damped_harmonic_rollon(
    const gsl::not_null<tnsr::a<DataVector, SpatialDim, Frame>*> gauge_h,
    const gsl::not_null<tnsr::ab<DataVector, SpatialDim, Frame>*> d4_gauge_h,
    const tnsr::a<DataVector, SpatialDim, Frame>& gauge_h_init,
    const tnsr::ab<DataVector, SpatialDim, Frame>& dgauge_h_init,
    const Scalar<DataVector>& lapse,
    const tnsr::I<DataVector, SpatialDim, Frame>& shift,
    const Scalar<DataVector>& sqrt_det_spatial_metric,
    const tnsr::II<DataVector, SpatialDim, Frame>& inverse_spatial_metric,
    const tnsr::abb<DataVector, SpatialDim, Frame>& d4_spacetime_metric,
    const Scalar<DataVector>& half_pi_two_normals,
    const tnsr::i<DataVector, SpatialDim, Frame>& half_phi_two_normals,
    const tnsr::aa<DataVector, SpatialDim, Frame>& spacetime_metric,
    const tnsr::iaa<DataVector, SpatialDim, Frame>& phi, const double time,
    const tnsr::I<DataVector, SpatialDim, Frame>& coords,
    const double amp_coef_L1, const double amp_coef_L2, const double amp_coef_S,
    const int exp_L1, const int exp_L2, const int exp_S,
    const double rollon_start_time, const double rollon_width,
    const double sigma_r) {
  DampedHarmonicGauge_detail::damped_harmonic_impl<true, SpatialDim, Frame,
                                                   DataVector>(
      gauge_h, d4_gauge_h, &gauge_h_init, &dgauge_h_init, lapse, shift,
      sqrt_det_spatial_metric, inverse_spatial_metric, d4_spacetime_metric,
      half_pi_two_normals, half_phi_two_normals, spacetime_metric, phi, time,
      coords, amp_coef_L1, amp_coef_L2, amp_coef_S, exp_L1, exp_L2, exp_S,
      rollon_start_time, rollon_width, sigma_r);
}

template <size_t SpatialDim, typename Frame>
void damped_harmonic(
    const gsl::not_null<tnsr::a<DataVector, SpatialDim, Frame>*> gauge_h,
    const gsl::not_null<tnsr::ab<DataVector, SpatialDim, Frame>*> d4_gauge_h,
    const Scalar<DataVector>& lapse,
    const tnsr::I<DataVector, SpatialDim, Frame>& shift,
    const Scalar<DataVector>& sqrt_det_spatial_metric,
    const tnsr::II<DataVector, SpatialDim, Frame>& inverse_spatial_metric,
    const tnsr::abb<DataVector, SpatialDim, Frame>& d4_spacetime_metric,
    const Scalar<DataVector>& half_pi_two_normals,
    const tnsr::i<DataVector, SpatialDim, Frame>& half_phi_two_normals,
    const tnsr::aa<DataVector, SpatialDim, Frame>& spacetime_metric,
    const tnsr::iaa<DataVector, SpatialDim, Frame>& phi,
    const tnsr::I<DataVector, SpatialDim, Frame>& coords,
    const double amp_coef_L1, const double amp_coef_L2, const double amp_coef_S,
    const int exp_L1, const int exp_L2, const int exp_S, const double sigma_r) {
  DampedHarmonicGauge_detail::damped_harmonic_impl<false, SpatialDim, Frame,
                                                   DataVector>(
      gauge_h, d4_gauge_h, nullptr, nullptr, lapse, shift,
      sqrt_det_spatial_metric, inverse_spatial_metric, d4_spacetime_metric,
      half_pi_two_normals, half_phi_two_normals, spacetime_metric, phi,
      std::numeric_limits<double>::signaling_NaN(), coords, amp_coef_L1,
      amp_coef_L2, amp_coef_S, exp_L1, exp_L2, exp_S,
      std::numeric_limits<double>::signaling_NaN(),
      std::numeric_limits<double>::signaling_NaN(), sigma_r);
}
#endif  // SPECTRE_KOKKOS_DEVICE_PASS

DampedHarmonic::DampedHarmonic(const double width,
                               const std::array<double, 3>& amps,
                               const std::array<int, 3>& exps)
    : spatial_decay_width_(width), amplitudes_(amps), exponents_(exps) {}

DampedHarmonic::DampedHarmonic(CkMigrateMessage* const msg)
    : GaugeCondition(msg) {}

void DampedHarmonic::pup(PUP::er& p) {
  GaugeCondition::pup(p);
  p | spatial_decay_width_;
  p | amplitudes_;
  p | exponents_;
}

std::unique_ptr<GaugeCondition> DampedHarmonic::get_clone() const {
  return std::make_unique<DampedHarmonic>(*this);
}

#ifndef SPECTRE_KOKKOS_DEVICE_PASS
template <size_t SpatialDim>
void DampedHarmonic::gauge_and_spacetime_derivative(
    const gsl::not_null<tnsr::a<DataVector, SpatialDim, Frame::Inertial>*>
        gauge_h,
    const gsl::not_null<tnsr::ab<DataVector, SpatialDim, Frame::Inertial>*>
        d4_gauge_h,
    const Scalar<DataVector>& lapse,
    const tnsr::I<DataVector, SpatialDim, Frame::Inertial>& shift,
    const Scalar<DataVector>& sqrt_det_spatial_metric,
    const tnsr::II<DataVector, SpatialDim, Frame::Inertial>&
        inverse_spatial_metric,
    const tnsr::abb<DataVector, SpatialDim, Frame::Inertial>&
        d4_spacetime_metric,
    const Scalar<DataVector>& half_pi_two_normals,
    const tnsr::i<DataVector, SpatialDim, Frame::Inertial>&
        half_phi_two_normals,
    const tnsr::aa<DataVector, SpatialDim, Frame::Inertial>& spacetime_metric,
    const tnsr::iaa<DataVector, SpatialDim, Frame::Inertial>& phi,
    const double /*time*/,
    const tnsr::I<DataVector, SpatialDim, Frame::Inertial>& inertial_coords)
    const {
  damped_harmonic(gauge_h, d4_gauge_h, lapse, shift, sqrt_det_spatial_metric,
                  inverse_spatial_metric, d4_spacetime_metric,
                  half_pi_two_normals, half_phi_two_normals, spacetime_metric,
                  phi, inertial_coords, amplitudes_[0], amplitudes_[1],
                  amplitudes_[2], exponents_[0], exponents_[1], exponents_[2],
                  spatial_decay_width_);
}
#endif  // SPECTRE_KOKKOS_DEVICE_PASS

// NOLINTNEXTLINE
PUP::able::PUP_ID DampedHarmonic::my_PUP_ID = 0;

#ifndef SPECTRE_KOKKOS_DEVICE_PASS
#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATE(_, data)                                                   \
  template void DampedHarmonic::gauge_and_spacetime_derivative(                \
      gsl::not_null<tnsr::a<DataVector, DIM(data), Frame::Inertial>*> gauge_h, \
      gsl::not_null<tnsr::ab<DataVector, DIM(data), Frame::Inertial>*>         \
          d4_gauge_h,                                                          \
      const Scalar<DataVector>& lapse,                                         \
      const tnsr::I<DataVector, DIM(data), Frame::Inertial>& shift,            \
      const Scalar<DataVector>& sqrt_det_spatial_metric,                       \
      const tnsr::II<DataVector, DIM(data), Frame::Inertial>&                  \
          inverse_spatial_metric,                                              \
      const tnsr::abb<DataVector, DIM(data), Frame::Inertial>&                 \
          d4_spacetime_metric,                                                 \
      const Scalar<DataVector>& half_pi_two_normals,                           \
      const tnsr::i<DataVector, DIM(data), Frame::Inertial>&                   \
          half_phi_two_normals,                                                \
      const tnsr::aa<DataVector, DIM(data), Frame::Inertial>&                  \
          spacetime_metric,                                                    \
      const tnsr::iaa<DataVector, DIM(data), Frame::Inertial>& phi,            \
      const double /*time*/,                                                   \
      const tnsr::I<DataVector, DIM(data), Frame::Inertial>& inertial_coords)  \
      const;

GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3))

#undef INSTANTIATE

#define DTYPE(data) BOOST_PP_TUPLE_ELEM(1, data)
#define FRAME(data) BOOST_PP_TUPLE_ELEM(2, data)
#define DTYPE_SCAL(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATE_DV_FUNC(_, data)                                           \
  template void damped_harmonic_rollon(                                        \
      gsl::not_null<tnsr::a<DataVector, DIM(data), FRAME(data)>*> gauge_h,     \
      gsl::not_null<tnsr::ab<DataVector, DIM(data), FRAME(data)>*> d4_gauge_h, \
      const tnsr::a<DataVector, DIM(data), FRAME(data)>& gauge_h_init,         \
      const tnsr::ab<DataVector, DIM(data), FRAME(data)>& dgauge_h_init,       \
      const Scalar<DataVector>& lapse,                                         \
      const tnsr::I<DataVector, DIM(data), FRAME(data)>& shift,                \
      const Scalar<DataVector>& sqrt_det_spatial_metric,                       \
      const tnsr::II<DataVector, DIM(data), FRAME(data)>&                      \
          inverse_spatial_metric,                                              \
      const tnsr::abb<DataVector, DIM(data), FRAME(data)>&                     \
          d4_spacetime_metric,                                                 \
      const Scalar<DataVector>& half_pi_two_normals,                           \
      const tnsr::i<DataVector, DIM(data), FRAME(data)>& half_phi_two_normals, \
      const tnsr::aa<DataVector, DIM(data), FRAME(data)>& spacetime_metric,    \
      const tnsr::iaa<DataVector, DIM(data), FRAME(data)>& phi,                \
      const double time,                                                       \
      const tnsr::I<DataVector, DIM(data), FRAME(data)>& coords,               \
      const double amp_coef_L1, const double amp_coef_L2,                      \
      const double amp_coef_S, const int exp_L1, const int exp_L2,             \
      const int exp_S, const double rollon_start_time,                         \
      const double rollon_width, const double sigma_r);                        \
  template void damped_harmonic(                                               \
      gsl::not_null<tnsr::a<DataVector, DIM(data), FRAME(data)>*> gauge_h,     \
      gsl::not_null<tnsr::ab<DataVector, DIM(data), FRAME(data)>*> d4_gauge_h, \
      const Scalar<DataVector>& lapse,                                         \
      const tnsr::I<DataVector, DIM(data), FRAME(data)>& shift,                \
      const Scalar<DataVector>& sqrt_det_spatial_metric,                       \
      const tnsr::II<DataVector, DIM(data), FRAME(data)>&                      \
          inverse_spatial_metric,                                              \
      const tnsr::abb<DataVector, DIM(data), FRAME(data)>&                     \
          d4_spacetime_metric,                                                 \
      const Scalar<DataVector>& half_pi_two_normals,                           \
      const tnsr::i<DataVector, DIM(data), FRAME(data)>& half_phi_two_normals, \
      const tnsr::aa<DataVector, DIM(data), FRAME(data)>& spacetime_metric,    \
      const tnsr::iaa<DataVector, DIM(data), FRAME(data)>& phi,                \
      const tnsr::I<DataVector, DIM(data), FRAME(data)>& coords,               \
      const double amp_coef_L1, const double amp_coef_L2,                      \
      const double amp_coef_S, const int exp_L1, const int exp_L2,             \
      const int exp_S, const double sigma_r);

GENERATE_INSTANTIATIONS(INSTANTIATE_DV_FUNC, (1, 2, 3), (DataVector),
                        (Frame::Inertial))

#undef DIM
#undef DTYPE
#undef FRAME
#undef DTYPE_SCAL
#undef INSTANTIATE_DV_FUNC
#undef INSTANTIATE_SCALAR_FUNC
#endif  // SPECTRE_KOKKOS_DEVICE_PASS
}  // namespace gh::gauges
