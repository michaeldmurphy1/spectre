// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.hpp"

#include <cmath>
#include <cstddef>

#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/TempBuffer.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedWaveHelpers.tpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/Math.hpp"
#include "Utilities/TMPL.hpp"
#include "Utilities/TypeTraits/IsDeviceCapable.hpp"

namespace gh::gauges::DampedHarmonicGauge_detail {
// The spacetime derivative of a power of a log factor of `damped_harmonic_impl`
// (a function rather than a lambda in it, so that nvcc doesn't check its host
// instantiations for the device)
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <size_t SpatialDim, typename Frame, typename DataType>
KOKKOS_FUNCTION void spacetime_deriv_of_power_log_factor_metric_lapse(
    const gsl::not_null<tnsr::a<DataType, SpatialDim, Frame>*> result,
    const Scalar<DataType>& log_factor, const double g_exponent,
    const int exponent,
    const gsl::not_null<tnsr::a<DataType, SpatialDim, Frame>*> d_logfac,
    const gsl::not_null<Scalar<DataType>*> prefac_log,
    const tnsr::a<DataType, SpatialDim, Frame>& d_lapse_by_lapse,
    const tnsr::a<DataType, SpatialDim, Frame>& d4_log_det_spatial_metric) {
  ASSERT_DEVICE_CAPABLE(DataType);
  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    d_logfac->get(a) =
        g_exponent * d4_log_det_spatial_metric.get(a) - d_lapse_by_lapse.get(a);
  }
  get(*prefac_log) = static_cast<double>(exponent) *
                     integer_pow(get(log_factor), exponent - 1);
  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    result->get(a) = get(*prefac_log) * d_logfac->get(a);
  }
}

// The gauge source function and its spacetime derivative of `damped_harmonic`
// and `damped_harmonic_rollon` (see their documentation), for `DataVector`s on
// the host and for `double`s at a grid point on the device.
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <bool UseRollon, size_t SpatialDim, typename Frame, typename DataType>
KOKKOS_FUNCTION void damped_harmonic_impl(
    const gsl::not_null<tnsr::a<DataType, SpatialDim, Frame>*> gauge_h,
    const gsl::not_null<tnsr::ab<DataType, SpatialDim, Frame>*> d4_gauge_h,
    const tnsr::a<DataType, SpatialDim, Frame>* gauge_h_init,
    const tnsr::ab<DataType, SpatialDim, Frame>* dgauge_h_init,
    const Scalar<DataType>& lapse,
    const tnsr::I<DataType, SpatialDim, Frame>& shift,
    const Scalar<DataType>& sqrt_det_spatial_metric,
    const tnsr::II<DataType, SpatialDim, Frame>& inverse_spatial_metric,
    const tnsr::abb<DataType, SpatialDim, Frame>& d4_spacetime_metric,
    const Scalar<DataType>& half_pi_two_normals,
    const tnsr::i<DataType, SpatialDim, Frame>& half_phi_two_normals,
    const tnsr::aa<DataType, SpatialDim, Frame>& spacetime_metric,
    const tnsr::iaa<DataType, SpatialDim, Frame>& phi, const double time,
    const tnsr::I<DataType, SpatialDim, Frame>& coords,
    const double amp_coef_L1, const double amp_coef_L2, const double amp_coef_S,
    const int exp_L1, const int exp_L2, const int exp_S,
    const double rollon_start_time, const double rollon_width,
    const double sigma_r) {
  ASSERT_DEVICE_CAPABLE(DataType);
  const size_t num_points = get_size(get(lapse));

  if constexpr (UseRollon) {
    ASSERT(gauge_h_init != nullptr,
           "Cannot call damped_harmonic_impl with UseRollon enabled and "
           "gauge_h_init being nullptr");
    ASSERT(dgauge_h_init != nullptr,
           "Cannot call damped_harmonic_impl with UseRollon enabled and "
           "dgauge_h_init being nullptr");
  } else {
    ASSERT(gauge_h_init == nullptr,
           "Cannot call damped_harmonic_impl with UseRollon disabled and "
           "gauge_h_init not being nullptr");
    ASSERT(dgauge_h_init == nullptr,
           "Cannot call damped_harmonic_impl with UseRollon disabled and "
           "dgauge_h_init not being nullptr");
  }

  // Use a TempBuffer to reduce total number of allocations. This is especially
  // important in a multithreaded environment.
  TempBuffer<tmpl::list<
      ::Tags::Tempii<1, SpatialDim, Frame, DataType>,
      ::Tags::Tempijj<4, SpatialDim, Frame, DataType>,
      ::Tags::TempScalar<5, DataType>, ::Tags::TempScalar<6, DataType>,
      ::Tags::TempScalar<7, DataType>, ::Tags::TempScalar<8, DataType>,
      ::Tags::TempScalar<9, DataType>, ::Tags::TempScalar<10, DataType>,
      ::Tags::TempScalar<11, DataType>, ::Tags::TempScalar<12, DataType>,
      ::Tags::TempScalar<13, DataType>, ::Tags::TempScalar<14, DataType>,
      ::Tags::Tempa<15, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<19, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<20, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<21, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<22, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<23, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<24, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<27, SpatialDim, Frame, DataType>,
      ::Tags::TempaB<30, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<31, SpatialDim, Frame, DataType>,
      ::Tags::TempScalar<32, DataType>,
      ::Tags::Tempa<33, SpatialDim, Frame, DataType>,
      ::Tags::Tempab<35, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<36, SpatialDim, Frame, DataType>,
      ::Tags::Tempab<37, SpatialDim, Frame, DataType>,
      ::Tags::TempScalar<38, DataType>,
      ::Tags::Tempa<39, SpatialDim, Frame, DataType>,
      ::Tags::Tempa<41, SpatialDim, Frame, DataType>,
      ::Tags::TempScalar<42, DataType>,
      ::Tags::Tempa<43, SpatialDim, Frame, DataType>,
      ::Tags::TempScalar<44, DataType>, ::Tags::TempScalar<45, DataType>,
      ::Tags::TempScalar<46, DataType>, ::Tags::TempScalar<47, DataType>>>
      buffer(num_points);
  auto& one_over_lapse = get<::Tags::TempScalar<5, DataType>>(buffer);
  auto& log_fac_1 = get<::Tags::TempScalar<6, DataType>>(buffer);
  auto& log_fac_2 = get<::Tags::TempScalar<7, DataType>>(buffer);
  auto& weight = get<::Tags::TempScalar<8, DataType>>(buffer);
  auto& mu_L1 = get<::Tags::TempScalar<9, DataType>>(buffer);
  auto& mu_S = get<::Tags::TempScalar<10, DataType>>(buffer);
  auto& mu_L2 = get<::Tags::TempScalar<11, DataType>>(buffer);
  auto& mu_S_over_lapse = get<::Tags::TempScalar<12, DataType>>(buffer);
  auto& weighted_amp_L1 = get<::Tags::TempScalar<13, DataType>>(buffer);
  auto& weighted_amp_S = get<::Tags::TempScalar<14, DataType>>(buffer);
  auto& d4_rollon_weight =
      get<::Tags::Tempa<15, SpatialDim, Frame, DataType>>(buffer);
  auto& d4_mu_S = get<::Tags::Tempa<19, SpatialDim, Frame, DataType>>(buffer);
  auto& d4_mu1 = get<::Tags::Tempa<20, SpatialDim, Frame, DataType>>(buffer);
  auto& d4_mu2 = get<::Tags::Tempa<21, SpatialDim, Frame, DataType>>(buffer);
  auto& d4_log_fac_mu1 =
      get<::Tags::Tempa<22, SpatialDim, Frame, DataType>>(buffer);
  auto& d4_log_fac_muS =
      get<::Tags::Tempa<23, SpatialDim, Frame, DataType>>(buffer);
  auto& d4_log_fac_mu2 =
      get<::Tags::Tempa<24, SpatialDim, Frame, DataType>>(buffer);

  auto& spacetime_metric_dot_shift =
      get<::Tags::Tempa<31, SpatialDim, Frame, DataType>>(buffer);
  auto& prefac = get<::Tags::TempScalar<32, DataType>>(buffer);
  auto& d4_muS_over_lapse =
      get<::Tags::Tempa<33, SpatialDim, Frame, DataType>>(buffer);
  auto& dT1 = get<::Tags::Tempab<35, SpatialDim, Frame, DataType>>(buffer);
  auto& dT2 = get<::Tags::Tempa<36, SpatialDim, Frame, DataType>>(buffer);
  auto& dT3 = get<::Tags::Tempab<37, SpatialDim, Frame, DataType>>(buffer);

  auto& dt_lapse = get<::Tags::TempScalar<38, DataType>>(buffer);
  auto& d_lapse_by_lapse =
      get<::Tags::Tempa<39, SpatialDim, Frame, DataType>>(buffer);
  auto& d4_log_det_spatial_metric =
      get<::Tags::Tempa<41, SpatialDim, Frame, DataType>>(buffer);
  auto& weighted_amp_L2 = get<::Tags::TempScalar<42, DataType>>(buffer);
  auto& d_logfac = get<::Tags::Tempa<43, SpatialDim, Frame, DataType>>(buffer);
  auto& prefac_log = get<::Tags::TempScalar<44, DataType>>(buffer);

  auto& pow1 = get<::Tags::TempScalar<45, DataType>>(buffer);
  auto& pow2 = get<::Tags::TempScalar<46, DataType>>(buffer);
  auto& pow3 = get<::Tags::TempScalar<47, DataType>>(buffer);

  // commonly used terms
  constexpr auto exp_fac_1 = 0.5;
  constexpr auto exp_fac_2 = 0.;
  get(one_over_lapse) = 1. / get(lapse);
  DampedHarmonicGauge_detail::log_factor_metric_lapse<DataType>(
      make_not_null(&log_fac_1), lapse, sqrt_det_spatial_metric, exp_fac_1);
  DampedHarmonicGauge_detail::log_factor_metric_lapse<DataType>(
      make_not_null(&log_fac_2), lapse, sqrt_det_spatial_metric, exp_fac_2);

  // Tempering functions
  double roll_on = 1.0;
  if constexpr (UseRollon) {
    roll_on = DampedHarmonicGauge_detail::roll_on_function(
        time, rollon_start_time, rollon_width);
  }
  DampedHarmonicGauge_detail::spatial_weight_function<DataType, SpatialDim,
                                                      Frame>(
      make_not_null(&weight), coords, sigma_r);

  get(pow1) = integer_pow(get(log_fac_1), exp_L1);
  get(pow2) = integer_pow(get(log_fac_1), exp_S);
  get(pow3) = integer_pow(get(log_fac_2), exp_L2);

  // coeffs that enter gauge source function
  get(weighted_amp_L1) = amp_coef_L1 * roll_on * get(weight);
  get(weighted_amp_S) = amp_coef_S * roll_on * get(weight);
  get(weighted_amp_L2) = amp_coef_L2 * roll_on * get(weight);
  get(mu_L1) = get(weighted_amp_L1) * get(pow1);
  get(mu_S) = get(weighted_amp_S) * get(pow2);
  get(mu_L2) = get(weighted_amp_L2) * get(pow3);
  get(mu_S_over_lapse) = get(mu_S) * get(one_over_lapse);

  // Calc \f$ \mu_1 + \mu_2 =
  // \mu_{L1} \log(\sqrt{\gamma}/\alpha) + \mu_{L2} \log(1/\alpha) \f$.
  get(prefac) = get(mu_L1) * get(log_fac_1) + get(mu_L2) * get(log_fac_2);

  // Compute g_{ai} shift^i
  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    spacetime_metric_dot_shift.get(a) =
        spacetime_metric.get(a, 1) * shift.get(0);
    for (size_t i = 1; i < SpatialDim; ++i) {
      spacetime_metric_dot_shift.get(a) +=
          spacetime_metric.get(a, i + 1) * shift.get(i);
    }
  }

  // Calculate H_a
  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    gauge_h->get(a) = -get(mu_S_over_lapse) * spacetime_metric_dot_shift.get(a);
    if constexpr (UseRollon) {
      gauge_h->get(a) += (1. - roll_on) * gauge_h_init->get(a);
    }
  }
  // Since n_i = 0 only do H_0 term with n_0 = -lapse
  gauge_h->get(0) -= get(prefac) * get(lapse);

  [[maybe_unused]] double d0_roll_on = 0.0;
  if constexpr (UseRollon) {
    d0_roll_on = DampedHarmonicGauge_detail::time_deriv_of_roll_on_function(
        time, rollon_start_time, rollon_width);
  }

  // Calc \f$ \partial_a [R W] \f$
  DampedHarmonicGauge_detail::spacetime_deriv_of_spatial_weight_function<
      DataType, SpatialDim, Frame>(make_not_null(&d4_rollon_weight), coords,
                                   sigma_r, weight);
  if constexpr (UseRollon) {
    for (size_t a = 0; a < SpatialDim + 1; ++a) {
      d4_rollon_weight.get(a) *= roll_on;
    }
    get<0>(d4_rollon_weight) += get(weight) * d0_roll_on;
  }
  tenex::evaluate(make_not_null(&dt_lapse),
                  lapse() * (lapse() * half_pi_two_normals() -
                             shift(ti::I) * half_phi_two_normals(ti::i)));
  get<0>(d_lapse_by_lapse) = get(one_over_lapse) * get(dt_lapse);
  for (size_t i = 0; i < SpatialDim; ++i) {
    d_lapse_by_lapse.get(i + 1) = -half_phi_two_normals.get(i);
  }
  // Compute \f$\partial_a \ln(\det\gamma) = \gamma^{jk}\partial_a
  // \gamma_{jk}\f$ directly from the spatial-spatial block of the spacetime
  // metric derivative
  // \f$\partial_a\gamma_{jk} = \partial_a g_{jk}\f$. This avoids computing
  // \f$\partial_a(\det\gamma)\f$ and dividing by \f$\det\gamma\f$ (the multiply
  // and divide cancel), and also avoids the buffer allocation and metric-
  // derivative copy inside `spacetime_deriv_of_det_spatial_metric`.
  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    d4_log_det_spatial_metric.get(a) =
        inverse_spatial_metric.get(0, 0) * d4_spacetime_metric.get(a, 1, 1);
    for (size_t j = 0; j < SpatialDim; ++j) {
      for (size_t k = j; k < SpatialDim; ++k) {
        if (j != 0 or k != 0) {
          d4_log_det_spatial_metric.get(a) +=
              (j == k ? 1.0 : 2.0) * inverse_spatial_metric.get(j, k) *
              d4_spacetime_metric.get(a, j + 1, k + 1);
        }
      }
    }
  }

  // \partial_a \mu_{S} = \partial_a(A_S R_S W
  //                               \log(\sqrt{\gamma}/\alpha)^{c_{S}})
  // \partial_a \mu_1 = \partial_a(A_L1 R_L1 W
  //                               \log(\sqrt{\gamma}/\alpha)^{1+c_{L1}})
  // \partial_a \mu_2 = \partial_a(A_L2 R_L2 W
  //                               \log(1/\alpha)^{1+c_{L2}})
  spacetime_deriv_of_power_log_factor_metric_lapse(
      make_not_null(&d4_log_fac_mu1), log_fac_1, exp_fac_1, exp_L1 + 1,
      make_not_null(&d_logfac), make_not_null(&prefac_log), d_lapse_by_lapse,
      d4_log_det_spatial_metric);
  spacetime_deriv_of_power_log_factor_metric_lapse(
      make_not_null(&d4_log_fac_muS), log_fac_1, exp_fac_1, exp_S,
      make_not_null(&d_logfac), make_not_null(&prefac_log), d_lapse_by_lapse,
      d4_log_det_spatial_metric);
  spacetime_deriv_of_power_log_factor_metric_lapse(
      make_not_null(&d4_log_fac_mu2), log_fac_2, exp_fac_2, exp_L2 + 1,
      make_not_null(&d_logfac), make_not_null(&prefac_log), d_lapse_by_lapse,
      d4_log_det_spatial_metric);

  get(pow1) *= get(log_fac_1) * amp_coef_L1;
  get(pow2) *= amp_coef_S;
  get(pow3) *= get(log_fac_2) * amp_coef_L2;

  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    // \f$ \partial_a \mu_1 \f$
    d4_mu1.get(a) = get(pow1) * d4_rollon_weight.get(a) +
                    get(weighted_amp_L1) * d4_log_fac_mu1.get(a);
    // \f$ \partial_a \mu_{S} \f$
    d4_mu_S.get(a) = d4_rollon_weight.get(a) * get(pow2) +
                     get(weighted_amp_S) * d4_log_fac_muS.get(a);
    // \f$ \partial_a \mu_2 \f$
    d4_mu2.get(a) = get(pow3) * d4_rollon_weight.get(a) +
                    get(weighted_amp_L2) * d4_log_fac_mu2.get(a);
  }

  // Calc \f$ \partial_a T1 \f$
  if constexpr (UseRollon) {
    for (size_t b = 0; b < SpatialDim + 1; ++b) {
      dT1.get(0, b) = -gauge_h_init->get(b) * d0_roll_on;
      for (size_t a = 0; a < SpatialDim + 1; ++a) {
        if (a != 0) {
          dT1.get(a, b) = (1. - roll_on) * dgauge_h_init->get(a, b);
        } else {
          dT1.get(a, b) += (1. - roll_on) * dgauge_h_init->get(a, b);
        }
      }
    }
  }

  // d_t lapse = lapse * (0.5 * n^a n^b (lapse Pi_{ab} - shift^i Phi_{iab}))
  get<0>(d4_muS_over_lapse) = -get<0>(shift) * get<0>(half_phi_two_normals);
  for (size_t i = 1; i < SpatialDim; ++i) {
    get<0>(d4_muS_over_lapse) -= shift.get(i) * half_phi_two_normals.get(i);
  }
  get<0>(d4_muS_over_lapse) += get(lapse) * get(half_pi_two_normals);
  get<0>(d4_muS_over_lapse) *= get(lapse);

  // Calc \f$ \partial_a T2 \f$
  get<0>(dT2) = -(get<0>(d4_mu1) + get<0>(d4_mu2)) * get(lapse)
                // Note:  \f$ \partial_a n_b = {-\partial_a lapse, 0, 0, 0} \f$
                - get(prefac) * get<0>(d4_muS_over_lapse);

  for (size_t i = 0; i < SpatialDim; ++i) {
    dT2.get(i + 1) =
        -(d4_mu1.get(i + 1) + d4_mu2.get(i + 1)) * get(lapse)
        // Note:  \f$ \partial_a n_b = {-\partial_a lapse, 0, 0, 0} \f$
        + get(prefac) * get(lapse) * half_phi_two_normals.get(i);
  }

  // \f[ \partial_a (\mu_S/\alpha) = (1/\alpha) \partial_a \mu_{S}
  //         - (\mu_{S}/\alpha^2) \partial_a \alpha
  // \f]
  //
  // Note that the d4_lapse terms are actually
  // d_t lapse / lapse = 0.5 * n^a n^b (lapse Pi_{ab} - shift^i Phi_{iab})
  // d_i lapse / lapse = -0.5 * n^a n^b Phi_{iab}
  //
  // The GH RHS computes:
  //  0.5 * n^a n^b Pi_{ab}
  //  0.5 * n^a n^b Phi_{iab}
  // so we reuse that work by taking them as arguments.
  get<0>(d4_muS_over_lapse) *= -get(mu_S_over_lapse);
  get<0>(d4_muS_over_lapse) += get<0>(d4_mu_S);
  get<0>(d4_muS_over_lapse) *= get(one_over_lapse);
  for (size_t i = 0; i < SpatialDim; ++i) {
    d4_muS_over_lapse.get(i + 1) =
        get(one_over_lapse) * d4_mu_S.get(i + 1) +
        get(mu_S_over_lapse) * half_phi_two_normals.get(i);
  }

  // Calc \f$ \partial_a T3 \f$ (note minus sign)
  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    for (size_t j = 0; j < SpatialDim; ++j) {
      dT3.get(a, j + 1) = d4_spacetime_metric.get(a, 0, j + 1);
    }
    dT3.get(a, 0) = d4_spacetime_metric.get(a, 0, 1) * get<0>(shift);
    for (size_t j = 1; j < SpatialDim; ++j) {
      dT3.get(a, 0) += d4_spacetime_metric.get(a, 0, j + 1) * shift.get(j);
    }
    for (size_t i = 0; i < SpatialDim; ++i) {
      for (size_t j = i + 1; j < SpatialDim; ++j) {
        dT3.get(a, 0) -= shift.get(i) * shift.get(j) *
                         d4_spacetime_metric.get(a, i + 1, j + 1);
      }
    }
    dT3.get(a, 0) *= 2.0;
    for (size_t i = 0; i < SpatialDim; ++i) {
      dT3.get(a, 0) -= shift.get(i) * shift.get(i) *
                       d4_spacetime_metric.get(a, i + 1, i + 1);
    }

    for (size_t b = 0; b < SpatialDim + 1; ++b) {
      dT3.get(a, b) *= -get(mu_S_over_lapse);
      dT3.get(a, b) -=
          d4_muS_over_lapse.get(a) * spacetime_metric_dot_shift.get(b);
    }
  }

  // Calc \f$ \partial_a H_b = dT1_{ab} + dT2_{ab} + dT3_{ab} \f$
  for (size_t a = 0; a < SpatialDim + 1; ++a) {
    for (size_t b = 0; b < SpatialDim + 1; ++b) {
      if constexpr (UseRollon) {
        d4_gauge_h->get(a, b) = dT1.get(a, b) + dT3.get(a, b);
      } else {
        d4_gauge_h->get(a, b) = dT3.get(a, b);
      }
    }
    d4_gauge_h->get(a, 0) += dT2.get(a);
  }
}
}  // namespace gh::gauges::DampedHarmonicGauge_detail
