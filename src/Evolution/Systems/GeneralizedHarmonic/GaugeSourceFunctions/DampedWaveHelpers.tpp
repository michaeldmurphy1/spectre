// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedWaveHelpers.hpp"

#include <cmath>
#include <cstddef>

#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/SetNumberOfGridPoints.hpp"
#include "Utilities/TypeTraits/IsDeviceCapable.hpp"

namespace gh::gauges::DampedHarmonicGauge_detail {
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, size_t SpatialDim, typename Frame>
KOKKOS_FUNCTION void spatial_weight_function(
    const gsl::not_null<Scalar<DataType>*> weight,
    const tnsr::I<DataType, SpatialDim, Frame>& coords, const double sigma_r) {
  ASSERT_DEVICE_CAPABLE(DataType);
  dot_product(weight, coords, coords);
  get(*weight) = exp(-get(*weight) / pow<2>(sigma_r));
}

SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, size_t SpatialDim, typename Frame>
KOKKOS_FUNCTION void spacetime_deriv_of_spatial_weight_function(
    const gsl::not_null<tnsr::a<DataType, SpatialDim, Frame>*> d4_weight,
    const tnsr::I<DataType, SpatialDim, Frame>& coords, const double sigma_r,
    const Scalar<DataType>& weight_function) {
  ASSERT_DEVICE_CAPABLE(DataType);
  set_number_of_grid_points(d4_weight, coords);
  // use 0th component to avoid allocations
  get<0>(*d4_weight) = get(weight_function) * (-2. / pow<2>(sigma_r));
  for (size_t i = 0; i < SpatialDim; ++i) {
    d4_weight->get(1 + i) = get<0>(*d4_weight) * coords.get(i);
  }
  // time derivative of weight function is zero
  get<0>(*d4_weight) = 0.;
}

SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType>
KOKKOS_FUNCTION void log_factor_metric_lapse(
    const gsl::not_null<Scalar<DataType>*> logfac,
    const Scalar<DataType>& lapse,
    const Scalar<DataType>& sqrt_det_spatial_metric, const double exponent) {
  ASSERT_DEVICE_CAPABLE(DataType);
  // branching below is to avoid using pow for performance reasons
  if (exponent == 0.) {
    get(*logfac) = -log(get(lapse));
  } else if (exponent == 0.5) {
    get(*logfac) = log(get(sqrt_det_spatial_metric) / get(lapse));
  } else {
    get(*logfac) =
        2. * exponent * log(get(sqrt_det_spatial_metric)) - log(get(lapse));
  }
}

template <typename DataType>
Scalar<DataType> log_factor_metric_lapse(
    const Scalar<DataType>& lapse,
    const Scalar<DataType>& sqrt_det_spatial_metric, const double exponent) {
  Scalar<DataType> logfac{get_size(get(lapse))};
  log_factor_metric_lapse(make_not_null(&logfac), lapse,
                          sqrt_det_spatial_metric, exponent);
  return logfac;
}
}  // namespace gh::gauges::DampedHarmonicGauge_detail
