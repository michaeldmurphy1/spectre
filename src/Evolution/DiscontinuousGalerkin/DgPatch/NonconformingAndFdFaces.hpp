// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarInfo.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"

/// \cond
template <size_t Dim>
class Domain;
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
namespace Spectral {
enum class Quadrature : uint8_t;
}  // namespace Spectral
/// \endcond

namespace evolution::dg::dg_patch {
/*!
 * \brief The faces of the elements of a DG patch with FD or non-conforming
 * neighbors (see `DgPatchElements::nonconforming_and_fd_faces()`), whose
 * neighbors' data is reconstructed or interpolated on the device.
 *
 * \details The mortars of each face are set up as an element sets them up
 * (`evolution::dg::Initialization::detail::mortar_infos`), from the initial
 * meshes of the neighbors. Each face is one of:
 * - a face with an FD neighbor (an element of an FD patch, see
 *   `neighbor_is_fd()`), which gets the face element's ghost variables and
 *   sends its ghost cells, from which the face's patch reconstructs the
 *   neighbor's packaged data. FD neighbors must be the only neighbor of their
 *   face, aligned and with the same mesh.
 * - a face with one non-conforming DG neighbor (`interpolates_neighbor()`),
 *   e.g. a cube next to a spherical shell, which interpolates the neighbor's
 *   data to its points (`interpolation_matrix()`), and sends its own data
 *   interpolated to the points of the neighbor's face that it covers
 *   (`matrix_to_neighbor()` and `neighbor_points()`), or as it is if the
 *   neighbor's face has one neighbor too (`neighbor_interpolates()`).
 * - a face with several non-conforming DG neighbors
 *   (`averages_neighbors()`), which averages the values that its neighbors
 *   interpolate to its points.
 *
 * Other faces in the list, e.g. conforming neighbors with other bases on the
 * face, aren't supported (an error), and nor is local time stepping.
 */
class NonconformingAndFdFaces {
 public:
  NonconformingAndFdFaces() = default;

  /*!
   * \brief The `faces` (slot and direction) of the `elements` (in slot order)
   * of a patch of `patch_table`, with the DG meshes `slot_meshes` (of each
   * slot).
   *
   * \details The meshes of the neighbors are their initial meshes (with
   * `initial_extents` and `quadrature`), as an element's
   * `Initialization::Domain` sets them up (and the neighbors' elements with
   * `initial_refinement_levels`).
   */
  NonconformingAndFdFaces(
      const Domain<3>& domain,
      const evolution::patches::PatchTable<3>& patch_table,
      const std::vector<Element<3>>& elements,
      const std::vector<Mesh<3>>& slot_meshes,
      const std::vector<std::pair<size_t, Direction<3>>>& faces,
      const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
      const std::vector<std::array<size_t, 3>>& initial_extents,
      Spectral::Quadrature quadrature);

  /// The number of faces
  size_t size() const { return faces_.size(); }

  /// Whether the neighbor of the face `f` is an FD element
  bool neighbor_is_fd(const size_t f) const {
    return faces_[f].kind == Kind::FdNeighbor;
  }

  /// Whether the face `f` has one non-conforming neighbor, whose data it
  /// interpolates to its points
  bool interpolates_neighbor(const size_t f) const {
    return faces_[f].kind == Kind::InterpolatesNeighbor;
  }

  /// Whether the face `f` has several non-conforming neighbors, which each
  /// interpolate their data to some of the face's points, and whose values at
  /// each point are averaged
  bool averages_neighbors(const size_t f) const {
    return faces_[f].kind == Kind::AveragesNeighbors;
  }

  /// For a face `f` with `interpolates_neighbor()`: whether the neighbor's
  /// face has one neighbor too, so that the neighbor interpolates the face's
  /// data itself
  bool neighbor_interpolates(const size_t f) const {
    return faces_[f].neighbor_interpolates;
  }

  /// @{
  /// For a face `f` with `interpolates_neighbor()`: the matrix that
  /// interpolates each component of the neighbor's data (on the neighbor's
  /// mortar, indexed by point and then component) to the face's points (see
  /// `dg::MortarInterpolator::neighbor_to_host_matrix`), the matrix that
  /// interpolates each component of the face's data to some points of the
  /// neighbor's face (see `dg::MortarInterpolator::host_to_neighbor_matrix`),
  /// and those points
  const Matrix& interpolation_matrix(size_t f) const;
  const Matrix& matrix_to_neighbor(size_t f) const;
  const std::vector<size_t>& neighbor_points(size_t f) const;
  /// @}

 private:
  enum class Kind { FdNeighbor, InterpolatesNeighbor, AveragesNeighbors };
  struct Face {
    Kind kind = Kind::FdNeighbor;
    bool neighbor_interpolates = false;
    // With `Kind::InterpolatesNeighbor`, the mortar's interpolator
    std::optional<MortarInfo<3>> info{};
  };
  const MortarInfo<3>& interpolating_info(size_t f) const;

  std::vector<Face> faces_{};
};
}  // namespace evolution::dg::dg_patch
