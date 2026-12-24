// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/BoundaryFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.tpp"

template class evolution::dg::dg_patch::BoundaryFaces<
    gh::dg_patch::BoundaryFacesPolicy>;
#endif  // SPECTRE_KOKKOS
