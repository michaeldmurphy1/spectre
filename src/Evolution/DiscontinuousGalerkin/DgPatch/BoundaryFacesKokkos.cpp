// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <array>

#include "Domain/Structure/Side.hpp"
#include "Utilities/Gsl.hpp"

namespace evolution::dg::dg_patch::BoundaryFaces_detail {
VolumePoints make_volume_points(
    const Index<3>& extents,
    const Kokkos::View<const Kokkos::Array<size_t, 3>*>& element_extents,
    const Kokkos::View<const size_t*>& offsets,
    const std::array<Kokkos::View<const size_t*>, 3>& face_points,
    const Direction<3>& direction) {
  return VolumePoints{
      .extents = extents,
      .element_extents = element_extents,
      .offsets = offsets,
      .face_points = gsl::at(face_points, direction.dimension()),
      .dimension = direction.dimension(),
      .upper = direction.side() == Side::Upper};
}
}  // namespace evolution::dg::dg_patch::BoundaryFaces_detail
#endif  // SPECTRE_KOKKOS
