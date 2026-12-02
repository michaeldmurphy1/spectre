// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeferredPointwiseStatusKokkos.hpp"
#include "DataStructures/Index.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/HostFaces.hpp"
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
/// The faces of a DG patch processed on the host (see
/// `evolution::dg::dg_patch::HostFaces`)
using HostFaces =
    evolution::dg::dg_patch::HostFaces<BoundaryCorrectionOnDevice,
                                       subcell::evolved_tags_on_device>;

/*!
 * \brief The faces of the elements of a DG patch whose neighbors are FD
 * elements (of FD patches), whose data is exchanged with them through the
 * host, as DG elements do with FD neighbors.
 *
 * \details Each substep:
 * 1. `gather()` enqueues copying the volume data of the elements with such
 *    faces (the evolved and primitive variables) into pinned host memory, for
 *    the ghost data, and the steps of the reconstruction of the neighbors'
 *    packaged data on the faces that don't need the neighbors' data: the
 *    projection of the GH and primitive variables of the elements to the
 *    subcells next to the faces that the reconstruction reads (as many as the
 *    reconstructor's ghost zone), and of the constraint damping parameters,
 *    the mesh velocity and the unit normal covector on the faces to the
 *    subcell faces.
 * 2. Once the device is done, `ghost_data()` holds the ghost variables that
 *    the elements send to their FD neighbors, as
 *    `evolution::dg::subcell::prepare_neighbor_data` sends them on the DG grid
 *    (`subcell::PrimitiveGhostVariables`), followed by the RDMP data.
 * 3. After the neighbors' ghost cells are received (see
 *    `HostFaces::neighbor_is_fd()`), `reconstruct()` copies them to the
 *    device and enqueues reconstructing the neighbors' packaged data on the
 *    faces, as `subcell::NeighborPackagedData` does on the host:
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
 * 4. `scatter_exterior()` writes the result into the exterior data of the
 *    faces in a direction.
 *
 * The results agree with the host to roundoff. Failures of the fix to the
 * atmosphere are reported by `check_last_step()`.
 *
 * The elements of DG patches never switch to FD, and their FD neighbors never
 * switch to DG (with `AlwaysUseSubcells`) and don't use the RDMP data of
 * their neighbors, so the RDMP data sent is zero. (An element in the
 * `DgElementArray` that can't use FD sends the RDMP data of the initial TCI,
 * combined with that of its neighbors.)
 */
class FdNeighborFaces {
 public:
  using PinnedSpace = Kokkos::SharedHostPinnedSpace;
  using EquationOfState = EquationsOfState::EquationOfState<true, 3>;
  using Reconstructor = fd::Reconstructor<fd_patch::System>;
  using Hll = ValenciaDivClean::BoundaryCorrections::Hll;
  using gh_packaged_data_tags =
      typename gh::BoundaryCorrections::UpwindPenalty<3>::dg_package_field_tags;
  using hll_packaged_data_tags = typename Hll::dg_package_field_tags;
  /// The constraint damping parameters on the subcell faces
  using face_gamma_tags =
      tmpl::list<gh::Tags::ConstraintGamma1, gh::Tags::ConstraintGamma2>;

  /// A face with an FD neighbor: its index in the `HostFaces`, the slot of
  /// its element and its direction (an index of the patch's face directions).
  /// If the neighbor is in an FD patch of this process, the face exchanges its
  /// data with it in device memory (`on_device`, see
  /// `HostFaces::exchanged_on_device()`): its ghost cells are read from the
  /// outbox `fd_ghost_cells` of the `neighbor_patch` (see
  /// `evolution::patches::DeviceOutbox`), at its face with this element (its
  /// direction and element, `neighbor_face`).
  struct Face {
    size_t host_face = 0;
    size_t slot = 0;
    size_t face = 0;
    bool on_device = false;
    size_t neighbor_patch = 0;
    DirectionalId<3> neighbor_face{};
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
  /// the `fix_to_atmosphere`, as on the host. The ghost data has
  /// `number_of_rdmp_values` RDMP values. For the faces exchanged in device
  /// memory, the `patch` publishes the outboxes `dg_ghost_variables` (the
  /// ghost variables of their elements) and `dg_packaged` (their packaged
  /// data), which their FD patches read (see
  /// `evolution::dg::subcell::fd_patch::FdPatchElements`).
  FdNeighborFaces(
      const Kokkos::DefaultExecutionSpace& exec, size_t patch,
      const Mesh<3>& dg_mesh, const std::vector<Element<3>>& elements,
      const std::vector<Direction<3>>& face_directions,
      const std::vector<Face>& faces, size_t number_of_rdmp_values,
      const Reconstructor& reconstructor,
      evolution::dg::subcell::fd::ReconstructionMethod reconstruction_method,
      const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere);

  /// Whether there are faces with FD neighbors
  bool empty() const { return faces_.empty(); }

  /// Enqueue copying the volume data of the elements with FD neighbors whose
  /// data isn't exchanged in device memory into pinned host memory, writing
  /// the `buffer` of the outboxes for the FD patches of this process (the
  /// ghost variables of the elements and their `packaged_data` on the faces
  /// in each direction), and the steps of the reconstruction that don't need
  /// the neighbors' data, on `exec` (see the class documentation), from the
  /// variables, the constraint damping parameters (`gammas`), the mesh
  /// velocity of the `geometry` (`DgPatchElements::Geometry::inertial()`) if
  /// `mesh_is_moving`, and the unit `normals` on the faces in each direction.
  /// The patch must wait for the device before notifying the FD patches.
  void gather(
      const Kokkos::DefaultExecutionSpace& exec,
      const BatchedVariables<subcell::evolved_tags_on_device>&
          evolved_variables,
      const BatchedVariables<hydro::grmhd_tags<DataVector>>& primitives,
      const BatchedVariables<VolumeTermsOnDevice::gamma_tags>& gammas,
      const BatchedVariables<domain::inertial_geometry_tags<3, true>>& geometry,
      bool mesh_is_moving,
      const std::vector<BatchedVariables<face_normal_tags>>& normals,
      const std::vector<BatchedVariables<packaged_data_tags>>& packaged_data,
      size_t buffer);

  /// The FD patches of this process with which the faces exchange their data
  /// in device memory, in increasing order
  const std::vector<size_t>& device_neighbor_patches() const {
    return device_neighbor_patches_;
  }

  /// The ghost data of each element (by slot) for its FD neighbors whose
  /// data isn't exchanged in device memory, from the data of the last
  /// `gather()`, after the device finished it, and empty for the other
  /// elements. Valid until the next call.
  const std::vector<gsl::span<const double>>& ghost_data();

  /// Enqueue the reconstruction of the neighbors' packaged data on the faces
  /// on `exec`, from the ghost cells that the neighbors sent and the data of
  /// the last `gather()`, with the `hll` correction and the
  /// `equation_of_state`. For faces not exchanged in device memory,
  /// `neighbor_data` returns the data that the neighbor of the face with a
  /// `Face::host_face` sent: its ghost cells followed by its RDMP data (see
  /// `HostFaces::neighbor_data()`), which is copied to the device first. The
  /// other faces read the ghost cells from the outboxes of their FD patches,
  /// whose buffers the `notices` (patch and buffer, see
  /// `evolution::patches::Tags::DeviceDataInbox`) name. The pinned memory of
  /// the ghost cells must not be in use by the device, e.g. after the wait in
  /// the patch's `prepare_send()`.
  void reconstruct(
      const Kokkos::DefaultExecutionSpace& exec,
      const std::function<const DataVector&(size_t)>& neighbor_data,
      const std::vector<std::pair<size_t, size_t>>& notices, const Hll& hll,
      const EquationOfState& equation_of_state);

  /// Enqueue writing the packaged data of the last `reconstruct()` into the
  /// `exterior` data (indexed by face point, component and slot) of the faces
  /// in `face_directions()[face]` on `exec`
  void scatter_exterior(
      const Kokkos::DefaultExecutionSpace& exec, size_t face,
      const Kokkos::View<double***, Kokkos::LayoutLeft>& exterior) const;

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
    // The faces (indices of `faces_`) and their slots on the device
    std::vector<size_t> faces{};
    Kokkos::View<size_t*> slots{};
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
    BatchedVariables<subcell::evolved_tags_on_device> evolved{};
    BatchedVariables<hydro::grmhd_tags<DataVector>> primitives{};
    BatchedVariables<VolumeTermsOnDevice::gamma_tags> gammas{};
    BatchedVariables<geometry_tags> geometry{};
    BatchedVariables<face_normal_tags> normals{};
    // The projections
    BatchedVariables<subcell::gh_tags_on_device> slab_spacetime_vars{};
    BatchedVariables<hydro::grmhd_tags<DataVector>> slab_primitive_vars{};
    BatchedVariables<face_gamma_tags> gammas_on_faces{};
    BatchedVariables<face_mesh_velocity_tags> mesh_velocity_on_faces{};
    BatchedVariables<face_conormal_tags> conormal_on_faces{};
    // The neighbors' ghost cells, in pinned memory and on the device
    Kokkos::View<double*, PinnedSpace> host_ghost_cells{};
    Kokkos::View<double*> ghost_cells{};
    bool has_host_faces = false;
    // For the faces exchanged in device memory, the copies of the ghost cells
    // from the outboxes of each FD patch, and those outboxes' buffers, built
    // at the first `reconstruct()`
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
    BatchedVariables<ValenciaDivClean::fd::reconstruction_face_tags>
        reconstructed{};
    BatchedVariables<subcell::gh_tags_on_device> reconstructed_spacetime{};
    BatchedVariables<gh_packaged_data_tags> gh_packaged{};
    BatchedVariables<hll_packaged_data_tags> hll_packaged{};
    BatchedVariables<packaged_data_tags> dg_packaged{};
    Kokkos::View<bool*> use_hydro_speeds{};
  };

  void reconstruct_in_direction(
      const Kokkos::DefaultExecutionSpace& exec, size_t face,
      const std::vector<std::pair<size_t, size_t>>& notices, const Hll& hll,
      const EquationOfState& equation_of_state);
  void build_ghost_cell_reads(const Kokkos::DefaultExecutionSpace& exec);

  Mesh<3> dg_mesh_{};
  Index<3> subcell_extents_{};
  std::vector<Element<3>> elements_{};
  std::vector<Direction<3>> face_directions_{};
  size_t number_of_rdmp_values_ = 0;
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
  // The faces exchanged in device memory: the FD patches, the slots of their
  // elements, and the outboxes of the ghost variables of these elements and of
  // the packaged data on the faces
  std::vector<size_t> device_neighbor_patches_{};
  Kokkos::View<size_t*> device_slots_{};
  std::array<Kokkos::View<double*>, 2> ghost_variables_outbox_{};
  std::array<Kokkos::View<double*>, 2> packaged_outbox_{};
  bool ghost_cell_reads_built_ = false;
  // The slots of the elements with FD neighbors whose data isn't exchanged in
  // device memory and their volume data in pinned memory, and their ghost
  // data, also by slot
  std::vector<size_t> host_slots_{};
  Kokkos::View<size_t*> slots_{};
  BatchedVariables<subcell::evolved_tags_on_device, PinnedSpace> evolved_{};
  BatchedVariables<hydro::grmhd_tags<DataVector>, PinnedSpace> primitives_{};
  std::vector<DataVector> ghost_data_{};
  std::vector<gsl::span<const double>> ghost_data_by_slot_{};
};
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
