// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/ElementDataKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "NumericalAlgorithms/LinearOperators/DefiniteIntegral.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::dg::dg_patch {
Kokkos::View<double*> observation_weights(
    const Kokkos::DefaultExecutionSpace& exec, const Mesh<3>& mesh) {
  const size_t number_of_points = mesh.number_of_grid_points();
  const Kokkos::View<double*, Kokkos::HostSpace> host_weights{
      Kokkos::view_alloc(Kokkos::WithoutInitializing,
                         "DG patch observation weights"),
      number_of_points};
  DataVector unit(number_of_points, 0.0);
  for (size_t i = 0; i < number_of_points; ++i) {
    unit[i] = 1.0;
    host_weights(i) = definite_integral(unit, mesh);
    unit[i] = 0.0;
  }
  Kokkos::View<double*> weights{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "DG patch observation weights"),
      number_of_points};
  Kokkos::deep_copy(exec, weights, host_weights);
  // The host weights are freed when this returns
  exec.fence("DG patch observation weights");
  return weights;
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
