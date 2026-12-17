// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
template <size_t Dim, typename TargetFrame>
class ElementMap;
namespace evolution::patches {
class PatchElements;
}  // namespace evolution::patches
/// \endcond

/// Running DG elements in patches on the device (see `evolution::patches`)
namespace evolution::dg::dg_patch {
namespace Tags {
/// The divergence of the mesh velocity at the grid points. Unlike
/// `domain::Tags::DivMeshVelocity` it isn't a `std::optional`, so it can be
/// part of a `PatchVariables`.
struct DivMeshVelocity : db::SimpleTag {
  using type = Scalar<DataVector>;
};
}  // namespace Tags

/*!
 * \brief The geometry of the elements of a DG patch at the DG grid points, on
 * the device.
 *
 * \details The grid coordinates and the inverse Jacobian of the element maps
 * (from the element logical to the grid frame) don't change in time, so the
 * host computes them once and copies them to the device. `update()` maps them
 * to the inertial frame at a time with the grid to inertial maps of the
 * elements (`domain::inertial_geometry_on_device`) and computes the
 * divergence of the mesh velocity with spectral derivatives, as the compute
 * tags of an element do on the host
 * (`evolution::domain::Tags::DivMeshVelocityCompute`).
 *
 * Unlike FD patches, which project the DG geometry to their cells and faces,
 * DG patches use the geometry at the DG grid points directly; their faces are
 * slices of the volume (see `dg::volume_point_on_face`).
 */
class Geometry {
 public:
  Geometry() = default;

  /// The geometry of the elements with the `element_maps` (in slot order) and
  /// the `mesh`, allocated on `exec`
  Geometry(const Kokkos::DefaultExecutionSpace& exec,
           gsl::span<const ElementMap<3, Frame::Grid>> element_maps,
           const Mesh<3>& mesh);

  /// Enqueue mapping the geometry to the inertial frame with the
  /// `grid_to_inertial` map of each element (see
  /// `evolution::patches::PatchElements::device_maps()`). With
  /// `mesh_is_moving`, the divergence of the mesh velocity is computed;
  /// otherwise the mesh velocity and its divergence are zero.
  void update(const Kokkos::DefaultExecutionSpace& exec,
              const Kokkos::View<const ::domain::CoordinateMaps::DeviceMap<3>*>&
                  grid_to_inertial,
              bool mesh_is_moving);

  /// The time-independent grid coordinates and logical to grid inverse
  /// Jacobian
  const PatchVariables<::domain::logical_to_grid_geometry_tags<3>>&
  logical_to_grid() const {
    return logical_to_grid_;
  }

  /// @{
  /// The inertial coordinates, the logical to inertial inverse Jacobian and
  /// its determinant, the mesh velocity and its divergence at the time of the
  /// last `update()`
  const PatchVariables<::domain::inertial_geometry_tags<3, true>>& inertial()
      const {
    return inertial_;
  }
  const PatchVariables<tmpl::list<Tags::DivMeshVelocity>>& div_mesh_velocity()
      const {
    return div_mesh_velocity_;
  }
  /// @}

 private:
  Mesh<3> mesh_{};
  PatchVariables<::domain::logical_to_grid_geometry_tags<3>> logical_to_grid_{};
  PatchVariables<::domain::inertial_geometry_tags<3, true>> inertial_{};
  PatchVariables<tmpl::list<Tags::DivMeshVelocity>> div_mesh_velocity_{};
  DeviceDivergence divergence_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
