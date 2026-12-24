// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/LtsFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include "Evolution/DiscontinuousGalerkin/DgPatch/LtsFacesKokkos.tpp"

template class evolution::dg::dg_patch::LtsFaces<
    grmhd::GhValenciaDivClean::packaged_data_tags,
    grmhd::GhValenciaDivClean::subcell::evolved_tags_on_device>;
#endif  // SPECTRE_KOKKOS
