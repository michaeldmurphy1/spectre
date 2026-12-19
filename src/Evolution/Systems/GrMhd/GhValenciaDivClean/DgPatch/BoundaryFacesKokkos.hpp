// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryConditions/ConstraintPreservingFreeOutflow.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace EquationsOfState {
template <bool IsRelativistic, size_t ThermodynamicDim>
class EquationOfState;
}  // namespace EquationsOfState
/// \endcond

namespace grmhd::GhValenciaDivClean::dg_patch {
/*!
 * \brief The faces of the elements of a DG patch on external boundaries,
 * whose boundary conditions the host applies on data that the device slices
 * onto the faces.
 *
 * \details Each substep:
 * 1. `gather()` enqueues copying the data that the boundary conditions use
 *    (`input_tags`) at the points of the faces into pinned host memory, from
 *    the volume data of the patch (the evolved and primitive variables, the
 *    results of `VolumeTermsOnDevice::apply()`, the time derivatives of its
 *    volume terms, and the geometry).
 * 2. Once the device is done, `apply()` applies the boundary conditions on the
 *    host, as an element does (see `apply_boundary_condition_on_face` in
 *    `evolution::dg::Actions::detail`): the corrections of the time
 *    derivatives at the face points (`dt_corrections()`) and the exterior
 *    side of the boundary correction, the packaged data of the ghost state
 *    with the reversed normal (`exterior()`). The patch computes the boundary
 *    terms from it and lifts them, without filtering them, and adds the time
 *    derivative corrections at the face points.
 *
 * The temporaries that the boundary conditions use but the device doesn't
 * keep (the inverse spacetime metric, the spacetime unit normal and the three
 * index constraint) are computed from the data on the faces, as the host
 * computes them in the volume. The gauge source function and its derivative
 * are zero in the harmonic gauge, and otherwise gathered from the volume
 * (see `gh::TimeDerivativeOnDevice::gauge_cache()`). The faces are faces of
 * Gauss-Lobatto points, so the data on them are the volume data at those
 * points.
 *
 * In patches with several meshes (see `evolution::dg::dg_patch::PatchMeshes`)
 * the volume data are batches of all grid points, and the faces of each
 * direction are padded to the most points of a face: only the points of each
 * element's face are gathered, used and added.
 *
 * Only `BoundaryConditions::ConstraintPreservingFreeOutflow` is supported (see
 * `boundary_conditions`).
 */
class BoundaryFaces {
 public:
  using PinnedSpace = Kokkos::SharedHostPinnedSpace;
  /// The boundary conditions that DG patches support
  using boundary_conditions =
      tmpl::list<BoundaryConditions::ConstraintPreservingFreeOutflow>;
  using BoundaryCondition = BoundaryConditions::ConstraintPreservingFreeOutflow;
  using EquationOfState = EquationsOfState::EquationOfState<true, 3>;

  /// The data on the faces that the boundary conditions use
  using input_tags = tmpl::append<
      subcell::gh_tags_on_device, hydro::grmhd_tags<DataVector>,
      tmpl::list<gh::Tags::ConstraintGamma1, gh::Tags::ConstraintGamma2,
                 gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
                 gr::Tags::InverseSpatialMetric<DataVector, 3>>,
      VolumeTermsOnDevice::deriv_tags,
      db::wrap_tags_in<::Tags::dt, subcell::gh_tags_on_device>,
      tmpl::list<domain::Tags::Coordinates<3, Frame::Inertial>,
                 domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                               Frame::Inertial>,
                 domain::Tags::MeshVelocityTensor<3>,
                 gh::Tags::GaugeH<DataVector, 3>,
                 gh::Tags::SpacetimeDerivGaugeH<DataVector, 3>>>;

  BoundaryFaces() = default;
  /// The `elements.boundary_faces()` with their `conditions` (in the same
  /// order)
  BoundaryFaces(const Kokkos::DefaultExecutionSpace& exec,
                const evolution::dg::dg_patch::DgPatchElements& elements,
                std::vector<std::unique_ptr<BoundaryCondition>> conditions);

  /// Whether there are faces on external boundaries
  bool empty() const { return conditions_.empty(); }

  /// Enqueue copying the data of the faces into pinned host memory on `exec`,
  /// from the volume data (the `geometry` is
  /// `DgPatchElements::Geometry::inertial()`, or
  /// `DgPatchElements::inertial_of_all()` with several meshes, and
  /// `volume_dt` the time derivatives of the volume terms)
  void gather(
      const Kokkos::DefaultExecutionSpace& exec,
      const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
      const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
      const VolumeTermsOnDevice& volume_terms,
      const PatchVariables<subcell::dt_tags_on_device>& volume_dt,
      const PatchVariables<domain::inertial_geometry_tags<3, true>>& geometry);

  /// Apply the boundary conditions on the host to the data of the last
  /// `gather()`, after the device finished it. With `mesh_is_moving`, the mesh
  /// velocity is passed to them. Since they are pointwise, the points of the
  /// faces are processed in chunks on the PEs of the node that are idle
  /// (`Parallel::parallel_for_on_node`).
  void apply(const BoundaryCorrectionOnDevice& boundary_correction,
             const EquationOfState& equation_of_state, bool mesh_is_moving);

  /// Enqueue adding the corrections of the time derivatives of the last
  /// `apply()` at the points of the faces to the time derivatives `dt_vars` of
  /// the patch (indexed by grid point, component and slot) on `exec`
  void add_dt_corrections(
      const Kokkos::DefaultExecutionSpace& exec,
      const Kokkos::View<double***, Kokkos::LayoutStride>& dt_vars) const;

  /// Enqueue setting the `corrections` (indexed by face point, component and
  /// slot) of the faces on external boundaries in `face_directions()[face]`
  /// to zero on `exec`, e.g. so that the face filters, which act on all faces
  /// of their elements, see finite values there before the boundary terms
  /// are computed
  void zero_corrections(
      const Kokkos::DefaultExecutionSpace& exec,
      const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
      size_t face) const;

  /// The elements with faces on external boundaries in
  /// `face_directions()[face]`, as a mask over the slots of the patch (for
  /// kernels on the faces)
  const Kokkos::View<bool*>& mask(const size_t face) const {
    return masks_[face];
  }

  /// @{
  /// The results of the last `apply()` for the faces in
  /// `face_directions()[face]`, in pinned host memory: the exterior packaged
  /// data and the corrections of the time derivatives at the face points, of
  /// the elements at `DgPatchElements::boundary_faces_in_direction(face)`
  const ElementMajorPatchVariables<packaged_data_tags, PinnedSpace>& exterior(
      const size_t face) const {
    return exterior_[face];
  }
  const ElementMajorPatchVariables<subcell::dt_tags_on_device, PinnedSpace>& dt_corrections(
      const size_t face) const {
    return dt_corrections_[face];
  }
  /// @}

 private:
  // The volume points of the faces: with one mesh its extents, with several
  // the extents and first grid point of each slot, and the points of each
  // slot's face in each dimension
  Index<3> volume_extents_{};
  Kokkos::View<const Kokkos::Array<size_t, 3>*> element_extents_{};
  Kokkos::View<const size_t*> offsets_{};
  std::array<Kokkos::View<const size_t*>, 3> face_points_of_slots_{};
  std::vector<Direction<3>> face_directions_{};
  // The points of each face in each direction (fewer than the padded points
  // of the direction in patches with several meshes)
  std::vector<std::vector<size_t>> face_points_{};
  // For each face direction, the slots on the device and the boundary
  // conditions of the faces in it
  std::vector<Kokkos::View<size_t*>> slots_{};
  std::vector<Kokkos::View<bool*>> masks_{};
  std::vector<std::vector<const BoundaryCondition*>> conditions_in_direction_{};
  std::vector<std::vector<ElementId<3>>> element_ids_{};
  std::vector<std::unique_ptr<BoundaryCondition>> conditions_{};
  std::vector<ElementMajorPatchVariables<input_tags, PinnedSpace>> inputs_{};
  std::vector<ElementMajorPatchVariables<packaged_data_tags, PinnedSpace>> exterior_{};
  std::vector<ElementMajorPatchVariables<subcell::dt_tags_on_device, PinnedSpace>>
      dt_corrections_{};
  // Whether the last `gather()` gathered the gauge source function and its
  // derivative, i.e. the gauge isn't the harmonic gauge
  bool gauge_gathered_ = false;
};
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
