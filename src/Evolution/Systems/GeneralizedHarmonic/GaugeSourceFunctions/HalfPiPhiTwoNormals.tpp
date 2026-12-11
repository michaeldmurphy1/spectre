// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/HalfPiPhiTwoNormals.hpp"

#include <cstddef>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/SetNumberOfGridPoints.hpp"
#include "Utilities/TypeTraits/IsDeviceCapable.hpp"

namespace gh::gauges {
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <size_t Dim, typename Frame, typename DataType>
KOKKOS_FUNCTION void half_pi_and_phi_two_normals(
    const gsl::not_null<Scalar<DataType>*> half_pi_two_normals,
    const gsl::not_null<tnsr::i<DataType, Dim, Frame>*> half_phi_two_normals,
    const tnsr::A<DataType, Dim, Frame>& spacetime_normal_vector,
    const tnsr::aa<DataType, Dim, Frame>& pi,
    const tnsr::iaa<DataType, Dim, Frame>& phi) {
  ASSERT_DEVICE_CAPABLE(DataType);
  set_number_of_grid_points(half_pi_two_normals, pi);
  set_number_of_grid_points(half_phi_two_normals, pi);
  get(*half_pi_two_normals) = 0.0;
  for (size_t i = 0; i < Dim; ++i) {
    half_phi_two_normals->get(i) = 0.0;
  }
  for (size_t a = 0; a < Dim + 1; ++a) {
    get(*half_pi_two_normals) += spacetime_normal_vector.get(a) *
                                 spacetime_normal_vector.get(a) * pi.get(a, a);
    for (size_t i = 0; i < Dim; ++i) {
      half_phi_two_normals->get(i) += 0.5 * spacetime_normal_vector.get(a) *
                                      spacetime_normal_vector.get(a) *
                                      phi.get(i, a, a);
    }
    for (size_t b = a + 1; b < Dim + 1; ++b) {
      get(*half_pi_two_normals) += 2.0 * spacetime_normal_vector.get(a) *
                                   spacetime_normal_vector.get(b) *
                                   pi.get(a, b);
      for (size_t i = 0; i < Dim; ++i) {
        half_phi_two_normals->get(i) += spacetime_normal_vector.get(a) *
                                        spacetime_normal_vector.get(b) *
                                        phi.get(i, a, b);
      }
    }
  }
  get(*half_pi_two_normals) *= 0.5;
}
}  // namespace gh::gauges
