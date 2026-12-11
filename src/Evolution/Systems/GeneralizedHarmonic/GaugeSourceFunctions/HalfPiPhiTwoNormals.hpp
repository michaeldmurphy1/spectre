// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"

/// \cond
class DataVector;
/// \endcond

namespace gh::gauges {
/*!
 * \brief Compute \f$0.5 n^a n^b \Pi_{ab}\f$ and \f$0.5 n^a n^b \Phi_{iab}\f$
 */
template <size_t Dim, typename Frame, typename DataType = DataVector>
KOKKOS_FUNCTION void half_pi_and_phi_two_normals(
    gsl::not_null<Scalar<DataType>*> half_pi_two_normals,
    gsl::not_null<tnsr::i<DataType, Dim, Frame>*> half_phi_two_normals,
    const tnsr::A<DataType, Dim, Frame>& spacetime_normal_vector,
    const tnsr::aa<DataType, Dim, Frame>& pi,
    const tnsr::iaa<DataType, Dim, Frame>& phi);
}  // namespace gh::gauges
