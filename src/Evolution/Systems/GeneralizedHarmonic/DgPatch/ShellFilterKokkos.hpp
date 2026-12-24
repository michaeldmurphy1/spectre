// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstdint>

#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.hpp"
#include "Utilities/Gsl.hpp"

#ifdef SPECTRE_KOKKOS
namespace gh {
/*!
 * \brief Add the pieces of the GH variables that the TensorYlm filter filters
 * (see `evolution::dg::dg_patch::ShellFilterPieces`), as
 * `ylm::TensorYlm::apply_tensor_ylm_filter` does on the host.
 *
 * \details The pieces are the spatial parts of the GH spacetime tensors in
 * the order of `ylm::TensorYlm::filter_detail::gh_spatial_vars_list`:
 * \f$g_{00}, g_{k0}, g_{kj}, \Pi_{00}, \Pi_{k0}, \Pi_{kj}, \Phi_{k00},
 * \Phi_{ki0}, \Phi_{kij}\f$. The variables' first components are at
 * `spacetime_metric`, `pi` and `phi`.
 */
void add_shell_filter_pieces(
    gsl::not_null<evolution::dg::dg_patch::ShellFilterPieces*> pieces,
    uint32_t spacetime_metric, uint32_t pi, uint32_t phi);
}  // namespace gh
#endif  // SPECTRE_KOKKOS
