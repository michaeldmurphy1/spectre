// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace ylm::TensorYlm {
struct FilterMatrixHolder;
}  // namespace ylm::TensorYlm
/// \endcond

namespace evolution::dg::dg_patch {
namespace TensorYlmFilter_detail {
// Independent blocks of modes that a filter matrix couples, all with at most
// `max_modes` modes: the modes of each block (indexed by component * modes +
// mode) at `mode_offsets`, and its rows with entries (by their indices in the
// block) at `row_offsets`, with their entries (columns in the block and
// values) at `entry_offsets`. Each block is filtered on its own, in place,
// `points_per_team` points at a time.
struct ModeBlocks {
  size_t max_modes = 0;
  size_t points_per_team = 1;
  size_t number_of_blocks = 0;
  Kokkos::View<uint32_t*> mode_offsets{};
  Kokkos::View<uint32_t*> modes{};
  Kokkos::View<uint32_t*> row_offsets{};
  Kokkos::View<uint32_t*> rows{};
  Kokkos::View<uint32_t*> entry_offsets{};
  Kokkos::View<uint32_t*> entry_columns{};
  Kokkos::View<double*> entry_values{};
};
}  // namespace TensorYlmFilter_detail

/*!
 * \brief A TensorYlm filter (see `ylm::TensorYlm::apply_tensor_ylm_filter`) of
 * the spherical-harmonic angles of some elements of a DG patch on the device,
 * in the volume of spherical shells or on their radial faces.
 *
 * \details The filter acts on the components of a batch (indexed by point,
 * component and slot) as the host's TensorYlm filters do:
 * 1. The components are transformed to *pieces*: spatial tensors in the grid
 *    frame (`Piece`), e.g. the spatial parts of spacetime tensors, each a
 *    linear combination of components with coefficients made of the
 *    Jacobians between the grid and inertial frames (`Transform`).
 * 2. Each component of the pieces is transformed to SPHEREPACK's spectral
 *    coefficients at each radius.
 * 3. Each piece is filtered by its sparse matrix of the
 *    `ylm::TensorYlm::FilterMatrixHolder`, which couples its components and
 *    modes: \f$c \to c + M c\f$. The matrices couple the modes in small
 *    independent blocks (most modes are only scaled), which are filtered in
 *    place, each by a team of threads with the block's modes in scratch
 *    memory.
 * 4. The pieces are transformed back to the grid points and then to the
 *    components in the inertial frame (`Transform`).
 * 5. Optionally, each component is filtered by a matrix in the radial
 *    dimension (in the volume).
 *
 * The SPHEREPACK transforms are dense matrices extracted from SPHEREPACK on
 * construction (by transforming delta functions and single modes), applied
 * as `DeviceMatrixStages` on the angular points, so the device applies the
 * same linear operators as the host, in a different order (roundoff). Without
 * a moving mesh (no `Geometry`), the frame transformations are skipped, as
 * the host's Jacobians are the identity.
 *
 * The Jacobians at each point are computed from the inverse Jacobians from
 * the element logical frame to the grid and to the inertial frame
 * (`Geometry`).
 */
class DeviceTensorYlmFilter {
 public:
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;

  /// The matrix of the `ylm::TensorYlm::FilterMatrixHolder` that filters a
  /// piece
  enum class MatrixKind : uint8_t { Scalar, I, Ii, Ij, Kii };

  /// A spatial tensor in the grid frame: its components are at
  /// `first_component`, ... in the storage order of its tensor
  struct Piece {
    size_t first_component = 0;
    size_t number_of_components = 0;
    MatrixKind kind = MatrixKind::Scalar;
  };

  /*!
   * \brief A component of one set of tensors (the pieces or the variables)
   * in terms of the components of the other, in the other frame.
   *
   * \details The component is
   * \f$\sum_{i_0, \ldots} \prod_m T(i_m, f_m)\, s_{i_0 i_1 i_2}\f$ with
   * `rank` indices \f$f_m\f$ (`free_indices`) and the source components
   * \f$s\f$ at `sources[i_0 + 3 (i_1 + 3 i_2)]`. For lower (upper) indices,
   * \f$T(i, f)\f$ is \f$\partial x_\mathrm{source}^i / \partial
   * x_\mathrm{destination}^f\f$ (\f$\partial x_\mathrm{destination}^f /
   * \partial x_\mathrm{source}^i\f$). Without a frame transformation, the
   * component is the source component with \f$i_m = f_m\f$.
   */
  struct Transform {
    uint32_t rank = 0;
    bool upper_indices = false;
    Kokkos::Array<uint32_t, 3> free_indices{};
    Kokkos::Array<uint32_t, 27> sources{};
  };

  /// The inverse Jacobians from the element logical frame to the grid and the
  /// inertial frame at the volume points (indexed by point, component and
  /// slot of all elements of the patch), with the indices of their components
  /// \f$\partial\xi^i/\partial x^j\f$ at `i * 3 + j`
  struct Geometry {
    ConstView logical_to_grid{};
    Kokkos::Array<uint32_t, 9> logical_to_grid_components{};
    ConstView logical_to_inertial{};
    Kokkos::Array<uint32_t, 9> logical_to_inertial_components{};
  };

  DeviceTensorYlmFilter() = default;
  /*!
   * \brief The filter on the points of the `mesh` (a spherical shell, with
   * the angles in the last two dimensions), or of its face in the
   * `direction` (a radial direction), for the elements in the `slots` of a
   * patch with `number_of_elements`.
   *
   * \details The `pieces` cover the components of the pieces, in order. The
   * pieces are computed from the variables by `to_pieces` (one per component
   * of the pieces) and the variables from the pieces by `from_pieces` (one per
   * component of the variables). The `matrices` filter the pieces, and the
   * `radial_filter` (if any) the variables in the volume.
   */
  DeviceTensorYlmFilter(const Mesh<3>& mesh,
                        const std::optional<Direction<3>>& direction,
                        const std::vector<Piece>& pieces,
                        const std::vector<Transform>& to_pieces,
                        const std::vector<Transform>& from_pieces,
                        const ylm::TensorYlm::FilterMatrixHolder& matrices,
                        const std::optional<Matrix>& radial_filter,
                        const std::vector<size_t>& slots,
                        size_t number_of_elements);

  /// Filter the `data` (the variables, indexed by point, component and slot of
  /// all elements of the patch) of the filter's elements in place, enqueued on
  /// `exec`. The `geometry` is needed if the mesh moves. If `slots` isn't
  /// empty, only the elements in those slots (some of the filter's) are
  /// filtered.
  void apply(const Kokkos::DefaultExecutionSpace& exec, const View& data,
             const std::optional<Geometry>& geometry,
             const Kokkos::View<const size_t*>& slots = {});

 private:
  Index<3> volume_extents_{};
  // The dimension and side of the face, or 3 for the volume
  size_t face_dimension_ = 3;
  bool upper_face_ = false;
  // The points that the filter acts on: (radii, angles)
  size_t number_of_radii_ = 0;
  size_t number_of_angles_ = 0;
  size_t number_of_modes_ = 0;
  size_t number_of_piece_components_ = 0;
  size_t number_of_components_ = 0;
  DeviceMatrixStages to_modes_{};
  DeviceMatrixStages from_modes_{};
  std::optional<DeviceMatrixStages> radial_filter_{};
  // The sparse matrix of all pieces in independent blocks of modes, grouped
  // by their sizes: blocks of one mode (only scaled) and of at most 2, 4, ...
  // modes
  std::vector<TensorYlmFilter_detail::ModeBlocks> mode_blocks_{};
  Kokkos::View<Transform*> to_pieces_{};
  Kokkos::View<Transform*> from_pieces_{};
  Kokkos::View<size_t*> slots_{};
  // Buffers, reused while their sizes don't grow
  std::array<Kokkos::View<double*>, 3> buffers_{};
};

/*!
 * \brief A spectral filter of some elements of a DG patch whose volume and
 * face filters are `DeviceTensorYlmFilter`s (e.g. `Filters::SphericalShell`),
 * applied as `DeviceFilter` applies its filters.
 */
class DeviceShellFilter {
 public:
  using View = DeviceTensorYlmFilter::View;
  using Geometry = DeviceTensorYlmFilter::Geometry;

  DeviceShellFilter() = default;
  /// The filter with the `volume` filter and the filter on each face (as in
  /// `DgPatchElements::face_directions()`), if the filter acts there
  DeviceShellFilter(
      std::optional<DeviceTensorYlmFilter> volume,
      std::optional<std::vector<std::optional<DeviceTensorYlmFilter>>> faces,
      DeviceFilter::Schedule schedule, std::vector<size_t> slots);

  const std::vector<size_t>& slots() const { return slots_; }

  /// As `DeviceFilter::filters_volume` and `DeviceFilter::filters_faces`
  bool filters_volume(bool step_complete, size_t step_number) const;
  bool filters_faces(bool step_complete, size_t step_number) const;

  /// Filter the `variables` in place, enqueued on `exec`
  void apply_in_volume(const Kokkos::DefaultExecutionSpace& exec,
                       const View& variables,
                       const std::optional<Geometry>& geometry);

  /// Filter the `corrections` on the face `face` in place, enqueued on
  /// `exec`. Does nothing on faces that the filter doesn't act on (e.g. the
  /// faces of a shell in angular directions, which don't exist). If `slots`
  /// isn't empty, only the faces of the elements in those slots (some of the
  /// filter's `slots()`) are filtered.
  void apply_on_face(const Kokkos::DefaultExecutionSpace& exec, size_t face,
                     const View& corrections,
                     const std::optional<Geometry>& geometry,
                     const Kokkos::View<const size_t*>& slots = {});

 private:
  std::optional<DeviceTensorYlmFilter> volume_{};
  std::vector<std::optional<DeviceTensorYlmFilter>> faces_{};
  DeviceFilter::Schedule schedule_{};
  std::vector<size_t> slots_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
