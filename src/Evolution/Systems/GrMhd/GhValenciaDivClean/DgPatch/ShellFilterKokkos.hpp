// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FdPatch/PatchKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace Filters {
template <typename TagList>
class SphericalShell;
}  // namespace Filters
/// \endcond

namespace grmhd::GhValenciaDivClean::dg_patch {
/*!
 * \brief The pieces of the GhValenciaDivClean variables that the TensorYlm
 * filter filters, and their transformations (see
 * `evolution::dg::dg_patch::ShellFilterPieces`), as
 * `ylm::TensorYlm::apply_tensor_ylm_filter` for the GhValenciaDivClean
 * variables does on the host.
 *
 * \details The pieces are the spatial parts of the GH spacetime tensors (see
 * `gh::add_shell_filter_pieces()`) and the ValenciaDivClean variables, in the
 * grid frame. The variables are in the order of the system's `variables_tag`.
 */
evolution::dg::dg_patch::ShellFilterPieces shell_filter_pieces();

/*!
 * \brief The `filter` on the device for the elements in the `slots` of a DG
 * patch with `number_of_elements` and the `mesh`, whose faces are in the
 * `face_directions`, checked in `exec` (see
 * `evolution::dg::dg_patch::make_device_shell_filter()`).
 */
evolution::dg::dg_patch::DeviceShellFilter make_device_shell_filter(
    const Kokkos::DefaultExecutionSpace& exec,
    const Filters::SphericalShell<
        typename patches::System::variables_tag::tags_list>& filter,
    const Mesh<3>& mesh, const std::vector<Direction<3>>& face_directions,
    std::vector<size_t> slots, size_t number_of_elements);
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
