// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.tpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/HalfPiPhiTwoNormals.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Harmonic.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/Utilities/Kokkos/CheckOnDevice.hpp"
#include "PointwiseFunctions/GeneralRelativity/Lapse.hpp"
#include "PointwiseFunctions/GeneralRelativity/Shift.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeNormalVector.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace {
constexpr size_t number_of_points = 5;

template <typename DataType>
struct Inputs {
  tnsr::aa<DataType, 3> spacetime_metric;
  tnsr::aa<DataType, 3> pi;
  tnsr::iaa<DataType, 3> phi;
  tnsr::I<DataType, 3> coords;
};

// Random inputs with a spacetime metric close to Minkowski
Inputs<DataVector> make_inputs(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<> small(-0.1, 0.1);
  std::uniform_real_distribution<> unit(-1.0, 1.0);
  std::uniform_real_distribution<> position(-5.0, 5.0);
  const DataVector used_for_size{number_of_points};
  Inputs<DataVector> inputs{make_with_random_values<tnsr::aa<DataVector, 3>>(
                                generator, small, used_for_size),
                            make_with_random_values<tnsr::aa<DataVector, 3>>(
                                generator, unit, used_for_size),
                            make_with_random_values<tnsr::iaa<DataVector, 3>>(
                                generator, unit, used_for_size),
                            make_with_random_values<tnsr::I<DataVector, 3>>(
                                generator, position, used_for_size)};
  for (size_t a = 0; a < 4; ++a) {
    inputs.spacetime_metric.get(a, a) += a == 0 ? -1.0 : 1.0;
  }
  return inputs;
}

template <typename Tensor>
auto at_point(const Tensor& tensor, const size_t point) {
  TensorMetafunctions::swap_type<double, Tensor> result{};
  for (size_t i = 0; i < tensor.size(); ++i) {
    result[i] = tensor[i][point];
  }
  return result;
}

// The gauge source function and its derivative on the host, computed from the
// evolved variables as `gh::TimeDerivative` does
std::pair<tnsr::a<DataVector, 3>, tnsr::ab<DataVector, 3>> on_host(
    const gh::gauges::DampedHarmonic& gauge, const Inputs<DataVector>& inputs) {
  const auto& [spacetime_metric, pi, phi, coords] = inputs;
  const auto [det_spatial_metric, inverse_spatial_metric] =
      determinant_and_inverse(gr::spatial_metric(spacetime_metric));
  const auto shift = gr::shift(spacetime_metric, inverse_spatial_metric);
  const auto lapse = gr::lapse(shift, spacetime_metric);
  Scalar<DataVector> half_pi_two_normals{};
  tnsr::i<DataVector, 3> half_phi_two_normals{};
  gh::gauges::half_pi_and_phi_two_normals(
      make_not_null(&half_pi_two_normals), make_not_null(&half_phi_two_normals),
      gr::spacetime_normal_vector(lapse, shift), pi, phi);
  tnsr::abb<DataVector, 3> d4_spacetime_metric{number_of_points};
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = a; b < 4; ++b) {
      d4_spacetime_metric.get(0, a, b) = -get(lapse) * pi.get(a, b);
      for (size_t m = 0; m < 3; ++m) {
        d4_spacetime_metric.get(0, a, b) += shift.get(m) * phi.get(m, a, b);
        d4_spacetime_metric.get(m + 1, a, b) = phi.get(m, a, b);
      }
    }
  }
  std::pair<tnsr::a<DataVector, 3>, tnsr::ab<DataVector, 3>> result{
      tnsr::a<DataVector, 3>{number_of_points},
      tnsr::ab<DataVector, 3>{number_of_points}};
  gauge.gauge_and_spacetime_derivative(
      make_not_null(&result.first), make_not_null(&result.second), lapse, shift,
      Scalar<DataVector>{sqrt(get(det_spatial_metric))}, inverse_spatial_metric,
      d4_spacetime_metric, half_pi_two_normals, half_phi_two_normals,
      spacetime_metric, phi, 0.0, coords);
  return result;
}

void test_damped_harmonic() {
  MAKE_GENERATOR(generator);
  const gh::gauges::DampedHarmonic gauge{4.0, {{1.0, 0.5, 1.5}}, {{2, 3, 4}}};
  const auto on_device = gh::gauges::gauge_on_device(gauge);
  REQUIRE(on_device.has_value());
  CHECK(on_device->spatial_decay_width == 4.0);
  CHECK(on_device->amplitudes == std::array{1.0, 0.5, 1.5});
  CHECK(on_device->exponents == std::array{2, 3, 4});
  const gh::gauges::DampedHarmonicOnDevice device_gauge = *on_device;

  const auto inputs = make_inputs(make_not_null(&generator));
  const auto [host_gauge_h, host_d4_gauge_h] = on_host(gauge, inputs);
  for (size_t point = 0; point < number_of_points; ++point) {
    CAPTURE(point);
    const Inputs<double> point_inputs{
        at_point(inputs.spacetime_metric, point), at_point(inputs.pi, point),
        at_point(inputs.phi, point), at_point(inputs.coords, point)};
    const auto evaluate = KOKKOS_LAMBDA() {
      tnsr::a<double, 3> gauge_h{};
      tnsr::ab<double, 3> d4_gauge_h{};
      device_gauge(make_not_null(&gauge_h), make_not_null(&d4_gauge_h),
                   point_inputs.spacetime_metric, point_inputs.pi,
                   point_inputs.phi, point_inputs.coords);
      return TestHelpers::flatten(gauge_h, d4_gauge_h);
    };
    // The same on the device as on the host...
    TestHelpers::check_on_device(evaluate);
    // ...and as `DampedHarmonic` on `DataVector`s
    const auto values = evaluate();
    const auto expected = TestHelpers::flatten(
        at_point(host_gauge_h, point), at_point(host_d4_gauge_h, point));
    Approx custom_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
    for (size_t i = 0; i < values.size(); ++i) {
      CAPTURE(i);
      CHECK(values[i] == custom_approx(expected[i]));
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Systems.Gh.Gauges.GaugeOnDeviceKokkos",
                  "[Unit][Evolution][Kokkos]") {
  CHECK_FALSE(gh::gauges::gauge_on_device(gh::gauges::Harmonic{}).has_value());
  test_damped_harmonic();
}
