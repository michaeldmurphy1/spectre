// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "DataStructures/Index.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
template <size_t Dim>
class Direction;
template <size_t Dim>
class Mesh;
/// \endcond

namespace dg {
/*!
 * \brief The volume grid point of the point `face_point` of the face of a
 * mesh with `extents` in dimension `dimension` on the `upper` or lower side.
 *
 * \details The face points are those of `Mesh::slice_away(dimension)`, in the
 * order of `SliceIterator`, at the first or last point in the `dimension`, so
 * the quadrature in that dimension must include the boundary (e.g.
 * Gauss-Lobatto).
 */
KOKKOS_FUNCTION inline size_t volume_point_on_face(const Index<3>& extents,
                                                   const size_t dimension,
                                                   const bool upper,
                                                   const size_t face_point) {
  const size_t fixed_index = upper ? extents[dimension] - 1 : 0;
  if (dimension == 0) {
    return fixed_index + extents[0] * face_point;
  } else if (dimension == 1) {
    return face_point % extents[0] +
           extents[0] * (fixed_index + extents[1] * (face_point / extents[0]));
  }
  return face_point + extents[0] * extents[1] * fixed_index;
}

/*!
 * \brief The factor by which `lift_flux` multiplies the boundary corrections
 * on the face in `direction` of the `mesh`, divided by the magnitude of the
 * normal.
 *
 * \details This is minus the inverse of the quadrature weight at the
 * boundary. It is an error if the quadrature in the normal direction doesn't
 * include the boundary on that side (e.g. Gauss points), whose lifting isn't
 * pointwise.
 */
double lift_flux_factor(const Mesh<3>& mesh, const Direction<3>& direction);

/*!
 * \brief Lift the boundary corrections on the faces in `direction` of a
 * batch of elements with the same `mesh` into their time derivatives on the
 * device, as `lift_flux` and `add_slice_to_data` do on the host.
 *
 * \details The data is indexed by grid point, component and element (see
 * `BatchedVariables`). The `boundary_corrections` on the faces (grid points
 * of `mesh.slice_away(direction.dimension())`) are multiplied by
 * `lift_flux_factor()` times the `magnitude_of_normal` and added to the
 * components `first_dt_component, ...` of `dt_vars` on the face. If
 * `elements` isn't empty, only the elements with `elements(e)` true are
 * lifted. Enqueued on `exec`.
 */
void lift_flux_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& dt_vars,
    size_t first_dt_component, const Mesh<3>& mesh,
    const Direction<3>& direction,
    const Kokkos::View<const double***, Kokkos::LayoutStride>&
        boundary_corrections,
    const Kokkos::View<const double**, Kokkos::LayoutStride>&
        magnitude_of_normal,
    const Kokkos::View<const bool*>& elements = {});
}  // namespace dg
#endif  // SPECTRE_KOKKOS
