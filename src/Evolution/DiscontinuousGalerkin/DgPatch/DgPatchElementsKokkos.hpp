// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/GeometryKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "Evolution/Patches/PatchElementsKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
template <size_t Dim>
class Domain;
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
/// \endcond

namespace evolution::dg::dg_patch {
/*!
 * \brief The directions in which the elements with the DG `mesh` have faces
 * with grid points on them, i.e. where they exchange boundary corrections
 * with their neighbors or have external boundaries.
 *
 * \details There are no faces in directions without boundaries (Fourier and
 * spherical harmonic bases, and the angle of filled cylinders), and only an
 * upper face in Gauss-Radau-upper directions. Directions with Gauss points
 * have faces without grid points, which DG patches don't support (an error).
 */
std::vector<Direction<3>> face_directions(const Mesh<3>& mesh);

/*!
 * \brief The faces in one direction of the elements of a DG patch whose
 * neighbor is in the same patch, conforming and at the same points, so that
 * the exterior data is gathered from the neighbor's packaged data at its face
 * points (see `DgPatchElements::gather_exterior()`).
 *
 * \details For element `e`, `neighbor_slot(e)` is the slot of the neighbor,
 * or -1 if the face isn't such a face.
 * `neighbor_face(e)` is the index of the neighbor's face (in
 * `DgPatchElements::face_directions()`), and `neighbor_point(f, e)` the
 * neighbor's face point at the face point `f`, accounting for the
 * orientation of the neighbor. In a patch with several meshes, the faces are
 * padded to the most points of a face in their dimension (see
 * `PatchMeshes`), and `neighbor_point` of the padding is zero.
 */
struct GatheredFaces {
  Kokkos::View<int*> neighbor_slot{};
  Kokkos::View<size_t*> neighbor_face{};
  Kokkos::View<size_t**> neighbor_point{};
  /// Whether each element's face is one of these faces, as a mask for
  /// kernels on the faces
  Kokkos::View<bool*> is_gathered{};
};

/// Batch data on the host that the device reads and writes directly (pinned,
/// device accessible), indexed by grid point, component and element
using HostBatchView =
    Kokkos::View<double***, Kokkos::LayoutLeft, Kokkos::SharedHostPinnedSpace>;

/*!
 * \brief Copy the element `k` of the `source` (host memory that the device
 * reads directly, e.g. the data of the boundary conditions that the host
 * applies) into the element `slots(k)` of the `destination`, enqueued on
 * `exec`.
 *
 * \details The batches are indexed by grid point, component and element. The
 * other elements of the `destination` are unchanged.
 */
void scatter_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& destination,
    const HostBatchView& source, const Kokkos::View<const size_t*>& slots);

/// @{
/// Copy the elements `slots` of the batch `source` into the batch
/// `destination`, whose element `k` is the element `slots(k)` of the
/// `source`, and the reverse, between batches in device memory. With `add`,
/// the scatter adds the `source` to the `destination`. The batch of the
/// elements `slots` may have fewer points than the other (e.g. faces padded
/// to more points, see `PatchMeshes`): those are its elements' first points.
void gather_device_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& destination,
    const Kokkos::View<const double***, Kokkos::LayoutStride>& source,
    const Kokkos::View<const size_t*>& slots);
void scatter_device_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& destination,
    const Kokkos::View<const double***, Kokkos::LayoutStride>& source,
    const Kokkos::View<const size_t*>& slots, bool add = false);
/// @}

/// Set the elements `slots` of the `batch` (indexed by point, component and
/// element) to zero, enqueued on `exec`
void zero_device_elements(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& batch,
    const Kokkos::View<const size_t*>& slots);

/*!
 * \brief The projections of data on faces with the `face_mesh` to a mortar
 * with the `mortar_mesh` and `mortar_size` and back, as
 * `::dg::project_to_mortar` and `::dg::project_from_mortar` do, as device
 * operators on batches of faces.
 *
 * \details Where the projections are tensor products (see
 * `mortar_projection_matrices_in_dimensions()`), the operators apply the
 * matrices of the dimensions that project, the first dimension first, to the
 * points of the faces and mortars (extents \f$(n_0, n_1, 1)\f$). Otherwise
 * (spherical-harmonic bases) they act on the points as one dimension
 * (extents \f$(1, n, 1)\f$), with dense matrices extracted from the host
 * projections by projecting delta functions
 * (`mortar_projection_matrices()`).
 */
std::pair<DeviceMatrixStages, DeviceMatrixStages> device_mortar_projections(
    const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
    const std::array<Spectral::SegmentSize, 2>& mortar_size);

/// The dense matrices of the projections onto the mortar (mortar points by
/// face points) and back (face points by mortar points)
std::pair<Matrix, Matrix> mortar_projection_matrices(
    const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
    const std::array<Spectral::SegmentSize, 2>& mortar_size);

/// The matrices of the projections onto the mortar and back in each dimension
/// of the face, as `Spectral::projection_matrices()` gives them to
/// `::dg::project_to_mortar` and `::dg::project_from_mortar` (empty in
/// dimensions without projection), or `std::nullopt` if the projections
/// aren't tensor products (spherical-harmonic bases)
std::optional<std::pair<std::array<Matrix, 2>, std::array<Matrix, 2>>>
mortar_projection_matrices_in_dimensions(
    const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh,
    const std::array<Spectral::SegmentSize, 2>& mortar_size);

/*!
 * \brief The elements of a DG patch: their maps (see
 * `evolution::patches::PatchElements`), their geometry at the DG grid points,
 * and their faces.
 *
 * \details The elements have the same DG mesh, or (a prototype) different
 * meshes with the same bases and quadratures (see `meshes()`), so the same
 * `face_directions()`. Each face is one of:
 * - a face with a single conforming neighbor in the patch, without projection
 *   onto the mortar: the exterior data is gathered from the neighbor's
 *   packaged data on the device (`gathered_faces()`, `gather_exterior()`);
 * - a face with conforming DG neighbors with the same bases on the face,
 *   unless it is a face of the first kind: the patches (or the patch itself)
 *   exchange the packaged data on the mortars in device memory (copied
 *   between processes, see `evolution::patches::RemoteOutboxes`), projected
 *   onto a mortar where it has more points than the face or covers only part
 *   of it (h refinement, `exchanged_faces()`);
 * - a face on an external boundary (`boundary_faces()`), whose boundary
 *   condition the system's patch applies;
 * - a face with FD or non-conforming neighbors (or neighbors with other bases
 *   on the face, which aren't supported): the `nonconforming_and_fd_faces()`,
 *   whose neighbors' data the system's patch reconstructs or interpolates
 *   (see `NonconformingAndFdFaces`).
 */
class DgPatchElements : public evolution::patches::PatchElements {
 public:
  DgPatchElements() = default;
  DgPatchElements(const DgPatchElements&) = delete;
  DgPatchElements& operator=(const DgPatchElements&) = delete;
  DgPatchElements(DgPatchElements&&) = default;
  DgPatchElements& operator=(DgPatchElements&&) = default;
  ~DgPatchElements() = default;

  /// Set up the elements of the patch `patch` of `patch_table`, their faces,
  /// and their geometry at the `time`
  DgPatchElements(
      const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
      const evolution::patches::PatchTable<3>& patch_table, size_t patch,
      const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
      double time, const ::domain::FunctionsOfTimeMap& functions_of_time);

  /// The meshes of the elements and the layout of their data
  const PatchMeshes& meshes() const { return meshes_; }

  /// The geometry of the elements at the last `update_geometry()` (an ERROR
  /// for a patch with several meshes)
  const Geometry& geometry() const;

  /// The time-independent geometry of the elements of the mesh `mesh_index`
  /// (see `meshes()`): only its `Geometry::logical_to_grid()` is used, the
  /// geometry at the time of `update_geometry()` is that of all grid points
  /// (`inertial_of_all()`)
  const Geometry& geometry(size_t mesh_index) const;

  /// @{
  /// With several meshes, the geometry of all elements as batches of all grid
  /// points (see `PatchMeshes`), as the `geometry()` of a patch with one mesh
  /// computes them: the time-independent logical to grid geometry, and at the
  /// last `update_geometry()` the inertial geometry and the divergence of the
  /// mesh velocity (zero unless the mesh moves)
  const PatchVariables<::domain::logical_to_grid_geometry_tags<3>>&
  logical_to_grid_of_all() const {
    return logical_to_grid_of_all_;
  }
  const PatchVariables<::domain::inertial_geometry_tags<3, true>>&
  inertial_of_all() const {
    return inertial_of_all_;
  }
  const PatchVariables<tmpl::list<Tags::DivMeshVelocity>>&
  div_mesh_velocity_of_all() const {
    return div_mesh_velocity_of_all_;
  }
  /// @}

  /// Update the geometry to the `time` (see `Geometry::update()`). The maps
  /// are copied to the device asynchronously, so the previous call's copy
  /// must be done, e.g. because the patch waited for the device in between.
  void update_geometry(const Kokkos::DefaultExecutionSpace& exec, double time,
                       const ::domain::FunctionsOfTimeMap& functions_of_time);

  /// The geometry on the host of an element, e.g. for its initial data
  using HostGeometry =
      Variables<tmpl::list<::domain::Tags::Coordinates<3, Frame::Inertial>,
                           ::domain::Tags::InverseJacobian<
                               3, Frame::ElementLogical, Frame::Inertial>>>;

  /// @{
  /// The inertial coordinates and the inverse Jacobian from the logical to
  /// the inertial frame at the DG grid points of the element in `slot` (or the
  /// points of another `mesh` of the element, e.g. its subcell mesh) at the
  /// `time`, computed on the host as the compute tags of an element compute
  /// them (see `evolution::dg::Initialization::Domain`)
  HostGeometry host_inertial_geometry(
      size_t slot, double time,
      const ::domain::FunctionsOfTimeMap& functions_of_time) const;
  HostGeometry host_inertial_geometry(
      size_t slot, double time,
      const ::domain::FunctionsOfTimeMap& functions_of_time,
      const Mesh<3>& mesh) const;
  /// @}

  /// The directions of the faces of the elements (see `face_directions()`)
  const std::vector<Direction<3>>& face_directions() const {
    return face_directions_;
  }

  /// The faces in `face_directions()[face]` whose exterior data is gathered
  /// on the device
  const GatheredFaces& gathered_faces(const size_t face) const {
    return gathered_faces_[face];
  }

  /// The faces with FD or non-conforming neighbors (see the class
  /// documentation), as (slot, index in `face_directions()`)
  const std::vector<std::pair<size_t, size_t>>& nonconforming_and_fd_faces()
      const {
    return nonconforming_and_fd_faces_;
  }

  /// A mortar of a face whose packaged data the patch exchanges with a patch
  /// (possibly itself) in device memory: the element's slot and the index of
  /// the face's direction in `face_directions()`, the neighbor (in the
  /// `neighbor_patch`) and the direction of the face from the neighbor, the
  /// mortar (its mesh and size in our frame, and whether the face's data is
  /// `projected` onto it), and for each point of the mortar the point of the
  /// neighbor's data on its mortar. Each side sends its packaged data on the
  /// mortar, i.e., projected if it has fewer points than the mortar or covers
  /// only part of the face, as an element sends it, and the receiver orients
  /// it. The face has `number_of_mortars` mortars, one for each neighbor (h
  /// refinement), and the neighbor's face several if `neighbor_has_mortars`.
  struct ExchangedFace {
    size_t slot = 0;
    size_t face = 0;
    size_t neighbor_patch = 0;
    ElementId<3> neighbor{};
    Direction<3> neighbor_direction{};
    Mesh<2> mortar_mesh{};
    std::array<Spectral::SegmentSize, 2> mortar_size{};
    bool projected = false;
    std::vector<size_t> neighbor_points{};
    size_t number_of_mortars = 1;
    bool neighbor_has_mortars = false;
  };

  /// The mortars of the faces whose data the patch exchanges with patches
  /// (possibly itself) in device memory, those of each face one after the
  /// other in the order of the neighbors. The exchange is symmetric: the
  /// neighbors' mortars are their patches' `exchanged_faces()`.
  const std::vector<ExchangedFace>& exchanged_faces() const {
    return exchanged_faces_;
  }

  /// The `nonconforming_and_fd_faces()` in `face_directions()[face]`: their
  /// indices in `nonconforming_and_fd_faces()`, and the slots of their
  /// elements on the device
  struct FacesInDirection {
    std::vector<size_t> faces{};
    Kokkos::View<size_t*> slots{};
  };
  const FacesInDirection& nonconforming_and_fd_faces_in_direction(
      const size_t face) const {
    return nonconforming_and_fd_faces_in_direction_[face];
  }

  /// The faces on external boundaries, as the slot of the element and the
  /// index of the face's direction in `face_directions()`
  const std::vector<std::pair<size_t, size_t>>& boundary_faces() const {
    return boundary_faces_;
  }
  /// The `boundary_faces()` in `face_directions()[face]`: their indices in
  /// `boundary_faces()` (in `faces`), and the slots of their elements on the
  /// device (e.g. for `scatter_elements()`)
  const FacesInDirection& boundary_faces_in_direction(const size_t face) const {
    return boundary_faces_in_direction_[face];
  }

  /*!
   * \brief Gather the exterior data of the `gathered_faces()` in
   * `face_directions()[face]` from the `packaged_data` of the faces in all
   * directions (indexed as `face_directions()`, by face point, component and
   * element), enqueued on `exec`.
   *
   * \details The `exterior` is indexed by face point, component and element.
   * Entries of other faces are left unchanged.
   */
  void gather_exterior(
      const Kokkos::DefaultExecutionSpace& exec,
      const Kokkos::View<double***, Kokkos::LayoutStride>& exterior,
      const std::vector<Kokkos::View<const double***, Kokkos::LayoutStride>>&
          packaged_data,
      size_t face) const;

 private:
  PatchMeshes meshes_{};
  // The geometry of the elements of each mesh, and with several meshes of all
  // grid points
  std::vector<Geometry> geometries_{};
  PatchVariables<::domain::logical_to_grid_geometry_tags<3>>
      logical_to_grid_of_all_{};
  PatchVariables<::domain::inertial_geometry_tags<3, true>> inertial_of_all_{};
  PatchVariables<tmpl::list<Tags::DivMeshVelocity>> div_mesh_velocity_of_all_{};
  // With several meshes and a moving mesh, the divergence of the mesh
  // velocity, and whether the geometry of all grid points was updated
  DeviceDerivativesOfSeveralMeshes mesh_velocity_divergence_{};
  bool geometry_updated_ = false;
  std::vector<Direction<3>> face_directions_{};
  std::vector<GatheredFaces> gathered_faces_{};
  std::vector<std::pair<size_t, size_t>> nonconforming_and_fd_faces_{};
  std::vector<FacesInDirection> nonconforming_and_fd_faces_in_direction_{};
  std::vector<std::pair<size_t, size_t>> boundary_faces_{};
  std::vector<FacesInDirection> boundary_faces_in_direction_{};
  std::vector<ExchangedFace> exchanged_faces_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
