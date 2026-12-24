// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/Patches/ObservablesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/ConstraintGammasKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.tpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/ThreePlusOneKokkos.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"

namespace gh::patches::ObservablesKokkos_detail {
namespace {
constexpr size_t dim = 3;
template <typename Tag>
using Batch = typename ::Tags::PatchView<Tag>::type;
template <typename TensorType>
using BatchTensor = TensorMetafunctions::swap_type<
    Kokkos::View<double**, Kokkos::LayoutStride,
                 typename Kokkos::DefaultExecutionSpace::memory_space>,
    TensorType>;

// The tensor `TensorType` in the components of `view`
template <typename TensorType>
BatchTensor<TensorType> as_batch(const View& view) {
  BatchTensor<TensorType> result{};
  for (size_t c = 0; c < result.size(); ++c) {
    result[c] = Kokkos::subview(view, Kokkos::ALL(), c, Kokkos::ALL());
  }
  return result;
}

struct DetSpatialMetricKernel {
  Batch<gr::Tags::SpatialMetric<DataVector, dim>> spatial_metric;
  View result;
  size_t number_of_points;

  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t i = k % number_of_points;
    const size_t e = k / number_of_points;
    tnsr::ii<double, dim> metric{};
    for (size_t c = 0; c < metric.size(); ++c) {
      metric[c] = spatial_metric[c](i, e);
    }
    result(i, 0, e) = gr::device::determinant_and_inverse(metric).determinant;
  }
};
struct GaugeSourceKernel {
  View spacetime_metric;
  View pi;
  View phi;
  View inertial_coordinates;
  View gauge_h;
  View d4_gauge_h;
  gh::gauges::DampedHarmonicOnDevice gauge;
  size_t number_of_points;

  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t i = k % number_of_points;
    const size_t e = k / number_of_points;
    tnsr::aa<double, dim> metric{};
    tnsr::aa<double, dim> pi_at_point{};
    tnsr::iaa<double, dim> phi_at_point{};
    tnsr::I<double, dim> coords{};
    for (size_t c = 0; c < metric.size(); ++c) {
      metric[c] = spacetime_metric(i, c, e);
      pi_at_point[c] = pi(i, c, e);
    }
    for (size_t c = 0; c < phi_at_point.size(); ++c) {
      phi_at_point[c] = phi(i, c, e);
    }
    for (size_t c = 0; c < coords.size(); ++c) {
      coords[c] = inertial_coordinates(i, c, e);
    }
    tnsr::a<double, dim> h{};
    tnsr::ab<double, dim> d4_h{};
    gauge(make_not_null(&h), make_not_null(&d4_h), metric, pi_at_point,
          phi_at_point, coords);
    for (size_t c = 0; c < h.size(); ++c) {
      gauge_h(i, c, e) = h[c];
    }
    for (size_t c = 0; c < d4_h.size(); ++c) {
      d4_gauge_h(i, c, e) = d4_h[c];
    }
  }
};
}  // namespace

void det_spatial_metric(const Kokkos::DefaultExecutionSpace& exec,
                        const View& result, const View& spatial_metric) {
  Kokkos::parallel_for(
      "gh::patches::det_spatial_metric",
      Kokkos::RangePolicy<>(exec, 0, result.extent(0) * result.extent(2)),
      DetSpatialMetricKernel{
          .spatial_metric = as_batch<tnsr::ii<DataVector, dim>>(spatial_metric),
          .result = result,
          .number_of_points = result.extent(0)});
}

void gauge_source(const Kokkos::DefaultExecutionSpace& exec,
                  const View& gauge_h, const View& d4_gauge_h,
                  const View& spacetime_metric, const View& pi, const View& phi,
                  const View& inertial_coordinates,
                  const gh::gauges::DampedHarmonicOnDevice& gauge) {
  Kokkos::parallel_for(
      "gh::patches::gauge_source",
      Kokkos::RangePolicy<>(exec, 0, gauge_h.extent(0) * gauge_h.extent(2)),
      GaugeSourceKernel{.spacetime_metric = spacetime_metric,
                        .pi = pi,
                        .phi = phi,
                        .inertial_coordinates = inertial_coordinates,
                        .gauge_h = gauge_h,
                        .d4_gauge_h = d4_gauge_h,
                        .gauge = gauge,
                        .number_of_points = gauge_h.extent(0)});
}

void constraint_gammas(
    const Kokkos::DefaultExecutionSpace& exec, const View& gamma0,
    const View& gamma1, const View& gamma2, const View& grid_coordinates,
    const Kokkos::View<const ConstraintDamping::GaussianSum<3>*>&
        damping_functions) {
  gh::constraint_gammas_on_device(
      exec, as_batch<Scalar<DataVector>>(gamma0),
      as_batch<Scalar<DataVector>>(gamma1),
      as_batch<Scalar<DataVector>>(gamma2),
      as_batch<tnsr::I<DataVector, dim, Frame::Grid>>(grid_coordinates),
      damping_functions);
}

}  // namespace gh::patches::ObservablesKokkos_detail

namespace gh::patches {
void spatial_metric_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<spatial_metric_tags>*> metric,
    const typename ::Tags::PatchView<
        gr::Tags::SpacetimeMetric<DataVector, 3>>::type& spacetime_metric) {
  const size_t number_of_points = metric->number_of_grid_points();
  const size_t number_of_elements = metric->number_of_elements();
  ASSERT((get<0, 0>(spacetime_metric).extent(0) == number_of_points and
          get<0, 0>(spacetime_metric).extent(1) == number_of_elements),
         "The spacetime metric must have "
             << number_of_points << " grid points and " << number_of_elements
             << " elements, but has " << (get<0, 0>(spacetime_metric).extent(0))
             << " and " << (get<0, 0>(spacetime_metric).extent(1)));
  const auto spatial_metric_out =
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(*metric);
  const auto inverse_spatial_metric_out =
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
          *metric);
  const auto sqrt_det_spatial_metric_out =
      get<::Tags::PatchView<gr::Tags::SqrtDetSpatialMetric<DataVector>>>(
          *metric);
  Kokkos::parallel_for(
      "gh::patches::spatial_metric_on_device",
      Kokkos::RangePolicy<>(exec, 0, number_of_points * number_of_elements),
      KOKKOS_LAMBDA(const size_t index) {
        const size_t i = index % number_of_points;
        const size_t e = index / number_of_points;
        const auto g = make_at_index(spacetime_metric, i, e);
        const tnsr::ii<double, 3> spatial_metric =
            gr::device::spatial_metric(g);
        const auto [det, inverse] =
            gr::device::determinant_and_inverse(spatial_metric);
        for (size_t c = 0; c < spatial_metric.size(); ++c) {
          spatial_metric_out[c](i, e) = spatial_metric[c];
          inverse_spatial_metric_out[c](i, e) = inverse[c];
        }
        get(sqrt_det_spatial_metric_out)(i, e) = sqrt(det);
      });
}
}  // namespace gh::patches
#endif  // SPECTRE_KOKKOS
