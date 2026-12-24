// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/LtsFacesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"

#ifdef SPECTRE_KOKKOS
namespace grmhd::GhValenciaDivClean::dg_patch {
/// The faces of a GhValenciaDivClean DG patch with neighbors of other
/// equal-rate regions (see `evolution::dg::dg_patch::LtsFaces`)
using LtsFaces =
    evolution::dg::dg_patch::LtsFaces<packaged_data_tags,
                                      subcell::evolved_tags_on_device>;
}  // namespace grmhd::GhValenciaDivClean::dg_patch

extern template class evolution::dg::dg_patch::LtsFaces<
    grmhd::GhValenciaDivClean::packaged_data_tags,
    grmhd::GhValenciaDivClean::subcell::evolved_tags_on_device>;
#endif  // SPECTRE_KOKKOS
