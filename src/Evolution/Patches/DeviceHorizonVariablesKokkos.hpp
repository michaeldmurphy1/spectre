// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "DataStructures/Variables.hpp"
#include "Evolution/Patches/DeviceComputeTagsKokkos.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/HorizonAliases.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

/// \cond
namespace Frame {
struct Inertial;
}  // namespace Frame
/// \endcond

#ifdef SPECTRE_KOKKOS
namespace evolution::patches::device_compute {
/// The horizon finder's variables in the inertial frame (see
/// `ah::inertial_vars_to_interpolate_to_target`)
using horizon_variables =
    Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>;

/*!
 * \brief The horizon finder's variables in the inertial frame of the elements
 * in the `slots` of a patch, evaluated on the device and copied to the host,
 * in the order of the `slots`.
 *
 * \details The patch provides the spacetime metric, \f$\Pi\f$ and \f$\Phi\f$
 * (`Sources::base_tags`), and the derivative of \f$\Phi\f$ is evaluated as
 * other observable tensors (see `device_compute`). The variables are computed
 * at each grid point with the same functions as
 * `ah::inertial_vars_to_interpolate_to_target` on the host. Only the chunks of
 * `elements_per_chunk` elements with elements in the `slots` are evaluated,
 * and only the `slots` are copied to the host. This waits for `exec` to
 * complete.
 *
 * Executables instantiate this in a separate file, as
 * `device_norm_statistics`.
 */
template <typename Metavariables, typename Sources>
std::vector<horizon_variables> device_horizon_variables(
    const Kokkos::DefaultExecutionSpace& exec, const Sources& sources,
    const std::vector<size_t>& slots,
    size_t elements_per_chunk = default_elements_per_chunk);
}  // namespace evolution::patches::device_compute
#endif  // SPECTRE_KOKKOS
