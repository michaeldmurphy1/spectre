// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeferredPointwiseStatusKokkos.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FdPatch/PatchKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Reconstructor.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FiniteDifference/FaceTags.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FiniteDifference/ReconstructorOnDeviceKokkos.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "Evolution/VariableFixing/FixToAtmosphereOnDeviceKokkos.hpp"
#include "NumericalAlgorithms/FiniteDifference/VolumeViewKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Gsl.hpp"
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
 * \brief The faces of the elements of a DG patch whose neighbors are FD
 * elements (of FD patches), whose data is exchanged with them in device
 * memory as DG elements exchange it with FD neighbors.
 *
 * \details Each substep:
 * 1. `gather()` enqueues writing the outboxes for the FD patches: the ghost
 *    variables of the elements with such faces, as
 *    `evolution::dg::subcell::prepare_neighbor_data` gives them on the DG grid
 *    (`subcell::PrimitiveGhostVariables`), and their
 *    packaged data on the faces. It also enqueues the steps of the
 *    reconstruction of the neighbors' packaged data on the faces that don't
 *    need the neighbors' data: the projection of the GH and primitive
 *    variables of the elements to the subcells next to the faces that the
 *    reconstruction reads (as many as the reconstructor's ghost zone), and of
 *    the constraint damping parameters, the mesh velocity and the unit normal
 *    covector on the faces to the subcell faces.
 * 2. Once notified of the neighbors' ghost cells in the outboxes of their
 *    patches, `reconstruct()` enqueues reconstructing the neighbors' packaged
 *    data on the faces, as `subcell::NeighborPackagedData` does on the host:
 *    - the hydro variables (with the FD reconstruction of the patch, see
 *      `subcell::hydro_reconstructor_on_device`) and the GH variables (with
 *      unlimited reconstruction) on the neighbor's side of the face, along the
 *      lines of cells through it, made of the subcells of the element and the
 *      neighbor's ghost cells,
 *    - the lapse, shift and spatial metric there, then the fix to the
 *      atmosphere (if the reconstructor fixes states at DG-FD interfaces, see
 *      `subcell::fix_neighbor_states_to_atmosphere`), the conserved
 *      variables, the fluxes minus the mesh velocity times the evolved
 *      variables, and the `Hll` packaged data, with the negated normal
 *      normalized with the reconstructed inverse spatial metric
 *      (`ValenciaDivClean::BoundaryCorrections::
 *      package_data_from_reconstruction_on_device`),
 *    - the `UpwindPenalty` packaged data with the same normal, and
 *    - the reconstruction of the packaged data from the subcell faces to the
 *      DG faces, dimension by dimension.
 * 3. `scatter_exterior()` writes the result into the exterior data of the
 *    faces in a direction.
 *
 * The results agree with the host to roundoff. Failures of the fix to the
 * atmosphere are reported by `check_last_step()`.
 *
 * The elements of DG patches never switch to FD, and their FD neighbors never
 * switch to DG (with `AlwaysUseSubcells`) and don't use the RDMP data of
 * their neighbors, so no RDMP data is sent.
 */
class FdNeighborFaces {
 public:
  using EquationOfState = EquationsOfState::EquationOfState<true, 3>;
  using Reconstructor = fd::Reconstructor<patches::System>;
  using Hll = ValenciaDivClean::BoundaryCorrections::Hll;
  using gh_packaged_data_tags =
      typename gh::BoundaryCorrections::UpwindPenalty<3>::dg_package_field_tags;
  using hll_packaged_data_tags = typename Hll::dg_package_field_tags;
  /// The constraint damping parameters on the subcell faces
  using face_gamma_tags =
      tmpl::list<gh::Tags::ConstraintGamma1, gh::Tags::ConstraintGamma2>;

  /// A face with an FD neighbor: the slot of its element and its direction
  /// (an index of the patch's face directions). Its ghost cells are read from
  /// the outbox `fd_ghost_cells` of the `neighbor_patch` (see
  /// `evolution::patches::DeviceOutbox`), at its face with this element (its
  /// direction and element, `neighbor_face`).
  struct Face {
    size_t slot = 0;
    size_t face = 0;
    size_t neighbor_patch = 0;
    DirectionalId<3> neighbor_face{};
  };

  /// The layout of a patch's batches of the data on the faces in each of the
  /// face directions (see `evolution::dg::dg_patch::PatchMeshes`): the
  /// points of the (padded) faces in each face direction and the number of
  /// slots, and the slot of the first of the elements of the faces (the
  /// elements of a mesh of a patch with several meshes are consecutive)
  struct FaceBatches {
    std::vector<size_t> face_points{};
    size_t number_of_slots = 0;
    size_t first_slot = 0;
  };

  FdNeighborFaces() = default;
  FdNeighborFaces(const FdNeighborFaces&) = delete;
  FdNeighborFaces& operator=(const FdNeighborFaces&) = delete;
  FdNeighborFaces(FdNeighborFaces&&) = default;
  FdNeighborFaces& operator=(FdNeighborFaces&&) = default;
  ~FdNeighborFaces() = default;

  /// The `faces` with FD neighbors of the `elements` (in slot order, with the
  /// `dg_mesh`) of a patch whose faces are in the `face_directions`, whose
  /// neighbors' packaged data is reconstructed with the `reconstructor` and
  /// the `reconstruction_method` (which must be `DimByDim`) and fixed with
  /// the `fix_to_atmosphere`, as on the host. The slots of the `faces` are
  /// those of the `elements`, which in a patch with several meshes are the
  /// elements of one mesh, whose data on the faces is at their slots in the
  /// patch's `face_batches` (by default those of a patch of the `elements`).
  /// The `patch` publishes the outboxes for the FD patches with
  /// `publish_outboxes()`.
  FdNeighborFaces(
      const Kokkos::DefaultExecutionSpace& exec, size_t patch,
      const Mesh<3>& dg_mesh, const std::vector<Element<3>>& elements,
      const std::vector<Direction<3>>& face_directions,
      const std::vector<Face>& faces, const Reconstructor& reconstructor,
      evolution::dg::subcell::fd::ReconstructionMethod reconstruction_method,
      const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
      const std::optional<FaceBatches>& face_batches = std::nullopt);

  /// Publish the outboxes of the faces of the `parts` (e.g. those of the
  /// elements of each mesh of a patch with several meshes) for the FD
  /// patches as the outboxes of the `patch`: `dg_ghost_variables` (the ghost
  /// variables of their elements) and `dg_packaged` (their packaged data),
  /// which the FD patches read (see
  /// `evolution::dg::subcell::fd_patch::FdPatchElements`).
  static void publish_outboxes(const Kokkos::DefaultExecutionSpace& exec,
                               size_t patch,
                               const std::vector<FdNeighborFaces*>& parts);

  /// Whether there are faces with FD neighbors
  bool empty() const { return faces_.empty(); }

  /// Enqueue writing the `buffer` of the outboxes for the FD patches (the
  /// ghost variables of the elements and their `packaged_data` on the faces
  /// in each direction), and the steps of the reconstruction that don't need
  /// the neighbors' data, on `exec` (see the class documentation), from the
  /// variables, the constraint damping parameters (`gammas`), the mesh
  /// velocity of the `geometry` (`DgPatchElements::Geometry::inertial()`) if
  /// `mesh_is_moving`, and the unit `normals` on the faces in each direction.
  /// The volume data is that of the `elements` (e.g. the segment of their
  /// mesh in a patch with several meshes), the data on the faces that of the
  /// patch's face batches. The patch must wait for the device before
  /// notifying the FD patches.
  void gather(
      const Kokkos::DefaultExecutionSpace& exec,
      const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
      const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
      const PatchVariables<VolumeTermsOnDevice::gamma_tags>& gammas,
      const PatchVariables<domain::inertial_geometry_tags<3, true>>& geometry,
      bool mesh_is_moving,
      const std::vector<PatchVariables<face_normal_tags>>& normals,
      const std::vector<PatchVariables<packaged_data_tags>>& packaged_data,
      size_t buffer);

  /// The FD patches with which the faces exchange their data in device
  /// memory, in increasing order
  const std::vector<size_t>& device_neighbor_patches() const {
    return device_neighbor_patches_;
  }

  /// Enqueue the reconstruction of the neighbors' packaged data on the faces
  /// on `exec`, from the ghost cells in the outboxes of the neighbors' FD
  /// patches, whose buffers the `notices` (patch and buffer, see
  /// `evolution::patches::Tags::DeviceDataInbox`) name, and the data of the
  /// last `gather()`, with the `hll` correction and the `equation_of_state`.
  void reconstruct(const Kokkos::DefaultExecutionSpace& exec,
                   const std::vector<std::pair<size_t, size_t>>& notices,
                   const Hll& hll, const EquationOfState& equation_of_state);

  /// Enqueue writing the packaged data of the last `reconstruct()` into the
  /// `exterior` data (indexed by face point, component and slot, a batch of
  /// the patch's faces) of the faces in `face_directions()[face]` on `exec`
  void scatter_exterior(
      const Kokkos::DefaultExecutionSpace& exec, size_t face,
      const Kokkos::View<double***, Kokkos::LayoutStride>& exterior) const;

  /// ERRORs if the fix to the atmosphere failed in the last `reconstruct()`.
  /// Only valid after the device finished it.
  void check_last_step() const;

 private:
  using geometry_tags = domain::inertial_geometry_tags<3, true>;
  using face_conormal_tags = tmpl::list<evolution::dg::Tags::NormalCovector<3>>;
  using face_mesh_velocity_tags =
      tmpl::list<domain::Tags::MeshVelocityTensor<3>>;
  // The faces with FD neighbors in a direction and what their reconstruction
  // needs
  struct InDirection {
    // The faces (indices of `faces_`) and their slots on the device, among
    // the elements and in the patch's face batches
    std::vector<size_t> faces{};
    Kokkos::View<size_t*> slots{};
    Kokkos::View<size_t*> face_slots{};
    // The projections to the subcells next to the faces of the GH variables
    // (the first components of the evolved variables) and of the primitive
    // variables, and to the subcell faces of the gammas, the mesh velocity and
    // the normal covector
    DeviceApplyMatrices slab_spacetime{};
    DeviceApplyMatrices slab_primitives{};
    DeviceApplyMatrices face_gammas{};
    DeviceApplyMatrices face_mesh_velocity{};
    DeviceApplyMatrices face_normals{};
    // The reconstruction from the subcell faces to the DG faces
    DeviceApplyMatrices to_dg_face{};
    // The reconstruction of the hydro variables (one per direction, since it
    // keeps a buffer of the size of the data)
    ValenciaDivClean::fd::ReconstructorOnDevice hydro_reconstructor{};
    // The data of the elements gathered from the patch's batches
    PatchVariables<subcell::evolved_tags_on_device> evolved{};
    PatchVariables<hydro::grmhd_tags<DataVector>> primitives{};
    PatchVariables<VolumeTermsOnDevice::gamma_tags> gammas{};
    PatchVariables<geometry_tags> geometry{};
    PatchVariables<face_normal_tags> normals{};
    // The projections
    PatchVariables<subcell::gh_tags_on_device> slab_spacetime_vars{};
    PatchVariables<hydro::grmhd_tags<DataVector>> slab_primitive_vars{};
    PatchVariables<face_gamma_tags> gammas_on_faces{};
    PatchVariables<face_mesh_velocity_tags> mesh_velocity_on_faces{};
    PatchVariables<face_conormal_tags> conormal_on_faces{};
    // The neighbors' ghost cells
    Kokkos::View<double*> ghost_cells{};
    // The copies of the ghost cells from the outboxes of each FD patch, and
    // those outboxes' buffers, built at the first `reconstruct()`
    std::vector<size_t> neighbor_patches{};
    std::vector<std::array<Kokkos::View<double*>, 2>> neighbor_outboxes{};
    std::vector<evolution::patches::DeviceBlockCopies> ghost_cell_reads{};
    // The copies of the packaged data of these faces into the outbox
    evolution::patches::DeviceBlockCopies packaged_writes{};
    // The lines of cells through the faces (padded, and the neighbor's cells
    // next to the faces), and the reconstructed values on their faces
    ::fd::device::VolumeView padded_lines{};
    ::fd::device::VolumeView line_cells{};
    ::fd::device::VolumeView upper_side_of_line_faces{};
    ::fd::device::VolumeView lower_side_of_line_faces{};
    // The variables and packaged data on the subcell faces, and the packaged
    // data on the DG faces
    PatchVariables<ValenciaDivClean::fd::reconstruction_face_tags>
        reconstructed{};
    PatchVariables<subcell::gh_tags_on_device> reconstructed_spacetime{};
    PatchVariables<gh_packaged_data_tags> gh_packaged{};
    PatchVariables<hll_packaged_data_tags> hll_packaged{};
    PatchVariables<packaged_data_tags> dg_packaged{};
    Kokkos::View<bool*> use_hydro_speeds{};
  };

  void reconstruct_in_direction(
      const Kokkos::DefaultExecutionSpace& exec, size_t face,
      const std::vector<std::pair<size_t, size_t>>& notices, const Hll& hll,
      const EquationOfState& equation_of_state);
  void build_ghost_cell_reads(const Kokkos::DefaultExecutionSpace& exec);

  size_t patch_ = 0;
  Mesh<3> dg_mesh_{};
  Index<3> subcell_extents_{};
  std::vector<Element<3>> elements_{};
  std::vector<Direction<3>> face_directions_{};
  size_t ghost_zone_size_ = 0;
  size_t spacetime_reconstruction_degree_ = 0;
  ValenciaDivClean::fd::ReconstructorOnDevice hydro_reconstructor_{};
  std::optional<VariableFixing::FixToAtmosphere<3>::DeviceView>
      fix_to_atmosphere_{};
  std::vector<Face> faces_{};
  std::vector<InDirection> in_direction_{};
  bool mesh_is_moving_ = false;
  // The failures of the fix to the atmosphere on the faces
  DeferredPointwiseStatus<ValenciaDivClean::fd::face_atmosphere_snapshot_tags>
      status_{};
  // The FD patches, the slots of the elements with FD neighbors, and the
  // outboxes of the ghost variables of these elements and of the packaged
  // data on the faces (parts of the patch's outboxes, see
  // `publish_outboxes()`), with the offset and size of the data of each face
  // in them, and their sizes
  std::vector<size_t> device_neighbor_patches_{};
  Kokkos::View<size_t*> device_slots_{};
  std::array<Kokkos::View<double*>, 2> ghost_variables_outbox_{};
  std::array<Kokkos::View<double*>, 2> packaged_outbox_{};
  std::vector<std::pair<DirectionalId<3>, std::pair<size_t, size_t>>>
      ghost_variables_entries_{};
  std::vector<std::pair<DirectionalId<3>, std::pair<size_t, size_t>>>
      packaged_entries_{};
  size_t ghost_variables_size_ = 0;
  size_t packaged_size_ = 0;
  bool ghost_cell_reads_built_ = false;
};
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
