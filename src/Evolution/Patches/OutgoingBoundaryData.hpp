// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/BoundaryData.hpp"

namespace evolution::patches {
/// Boundary data that an element of a patch sends to a neighbor in another
/// patch (see `Actions::SendBoundaryData`)
template <size_t Dim>
struct OutgoingBoundaryData {
  ElementId<Dim> receiver;
  /// The key of the data in the receiver's inbox: the direction from the
  /// receiver to the sender in the receiver's frame, and the sender
  DirectionalId<Dim> sender;
  evolution::dg::BoundaryData<Dim> data;
};
}  // namespace evolution::patches
