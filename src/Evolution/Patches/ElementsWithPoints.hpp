// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <limits>
#include <vector>

#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"

/// \cond
class DataVector;
template <size_t VolumeDim>
class Domain;
template <size_t VolumeDim>
class ElementId;
/// \endcond

namespace evolution::patches {
/*!
 * \brief The indices in `element_ids` of the elements that contain any of the
 * `points` at `time`.
 *
 * \details Each point is in one block (`block_logical_coordinates`, which
 * assigns a point on the boundary between blocks to the block with the
 * smallest id) and in one element of it (`element_logical_coordinates`).
 * Patches run interpolation events
 * (`intrp::Events::InterpolateWithoutInterpComponent`) on only these elements:
 * the event of each of them maps the points into the element's block as
 * `block_logical_coordinates` does, so it sends the values at its points. A
 * point on the boundary between blocks is sent only from the block with the
 * smallest id, while on a `DgElementArray` the elements of both blocks send it
 * and the target keeps the first that arrives.
 */
template <size_t Dim, typename Fr>
std::vector<size_t> elements_with_points(
    const Domain<Dim>& domain, const std::vector<ElementId<Dim>>& element_ids,
    const tnsr::I<DataVector, Dim, Fr>& points,
    double time = std::numeric_limits<double>::signaling_NaN(),
    const ::domain::FunctionsOfTimeMap& functions_of_time = {});
}  // namespace evolution::patches
