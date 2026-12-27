// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Helpers/Utilities/Kokkos/CheckOnDevice.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/Christoffel.tpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ExtrinsicCurvature.tpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/Ricci.tpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace {
// Calls the device-callable functions of the generalized harmonic quantities
// that the horizon finder's variables need in a kernel
void test_on_device() {
  // Arbitrary values, with a symmetric inverse metric by construction
  tnsr::A<double, 3, Frame::Inertial> normal{};
  for (size_t i = 0; i < normal.size(); ++i) {
    normal[i] = 0.3 * static_cast<double>(i) + 0.7;
  }
  tnsr::aa<double, 3, Frame::Inertial> pi{};
  for (size_t i = 0; i < pi.size(); ++i) {
    pi[i] = 0.1 * static_cast<double>(i) - 0.4;
  }
  tnsr::iaa<double, 3, Frame::Inertial> phi{};
  for (size_t i = 0; i < phi.size(); ++i) {
    phi[i] = 0.05 * static_cast<double>(i) - 1.1;
  }
  tnsr::ijaa<double, 3, Frame::Inertial> deriv_phi{};
  for (size_t i = 0; i < deriv_phi.size(); ++i) {
    deriv_phi[i] = 0.02 * static_cast<double>(i) - 0.9;
  }
  tnsr::II<double, 3, Frame::Inertial> inverse_spatial_metric{};
  for (size_t i = 0; i < inverse_spatial_metric.size(); ++i) {
    inverse_spatial_metric[i] = 0.4 * static_cast<double>(i) + 1.0;
  }
  TestHelpers::check_on_device(KOKKOS_LAMBDA() {
    tnsr::ii<double, 3, Frame::Inertial> extrinsic_curvature{};
    gh::extrinsic_curvature(make_not_null(&extrinsic_curvature), normal, pi,
                            phi);
    tnsr::ii<double, 3, Frame::Inertial> spatial_ricci{};
    gh::spatial_ricci_tensor(make_not_null(&spatial_ricci), phi, deriv_phi,
                             inverse_spatial_metric);
    tnsr::Ijj<double, 3, Frame::Inertial> christoffel{};
    gh::christoffel_second_kind(make_not_null(&christoffel), phi,
                                inverse_spatial_metric);
    return TestHelpers::flatten(extrinsic_curvature, spatial_ricci,
                                christoffel);
  });
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.PointwiseFunctions.GeneralRelativity.ComputeGhQuantities.Kokkos",
    "[PointwiseFunctions][Unit][Kokkos]") {
  test_on_device();
}
