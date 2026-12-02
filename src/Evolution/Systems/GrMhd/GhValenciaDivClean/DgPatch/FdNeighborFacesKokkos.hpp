// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/HostFaces.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FdPatch/PatchKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Reconstructor.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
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
 * elements (of FD patches), whose data the host exchanges as a DG element
 * does with FD neighbors.
 *
 * \details Each substep:
 * 1. `gather()` enqueues copying the volume data of the elements with such
 *    faces (the evolved and primitive variables, the constraint damping
 *    parameters and, if the mesh moves, the mesh velocity) and the normals of
 *    the faces into pinned host memory.
 * 2. Once the device is done, `ghost_data()` holds the ghost variables that
 *    the elements send to their FD neighbors, as
 *    `evolution::dg::subcell::prepare_neighbor_data` sends them on the DG grid
 *    (`subcell::PrimitiveGhostVariables`), without the RDMP data.
 * 3. After the neighbors' ghost cells are received (see
 *    `HostFaces::neighbor_is_fd()`), `exterior_data()` reconstructs the
 *    neighbors' packaged data on the faces from them, as
 *    `subcell::NeighborPackagedData` does (with
 *    `subcell::neighbor_packaged_data_on_face`), on the PEs of the node that
 *    are idle. Unlike `subcell::NeighborPackagedData`, which projects the
 *    whole volume of the element to the subcells, only the cells next to the
 *    face that the reconstruction reads (as many as the reconstructor's ghost
 *    zone) are projected, so the results agree to roundoff.
 *
 * The elements of DG patches never switch to FD, and their FD neighbors never
 * switch to DG (with `AlwaysUseSubcells`) and don't use the RDMP data of
 * their neighbors, so no RDMP data is sent.
 */
class FdNeighborFaces {
 public:
  using PinnedSpace = Kokkos::SharedHostPinnedSpace;
  using EquationOfState = EquationsOfState::EquationOfState<true, 3>;
  using Reconstructor = fd::Reconstructor<patches::System>;
  using Hll = ValenciaDivClean::BoundaryCorrections::Hll;
  using gh_packaged_data_tags =
      typename gh::BoundaryCorrections::UpwindPenalty<3>::dg_package_field_tags;
  using hll_packaged_data_tags = typename Hll::dg_package_field_tags;
  /// The constraint damping parameters on the subcell faces
  using face_gamma_tags =
      tmpl::list<gh::Tags::ConstraintGamma1, gh::Tags::ConstraintGamma2>;

  /// A face with an FD neighbor: its index in the `HostFaces`, the slot of
  /// its element and its direction (an index of the patch's face directions)
  struct Face {
    size_t host_face = 0;
    size_t slot = 0;
    size_t face = 0;
  };

  FdNeighborFaces() = default;
  FdNeighborFaces(const FdNeighborFaces&) = delete;
  FdNeighborFaces& operator=(const FdNeighborFaces&) = delete;
  FdNeighborFaces(FdNeighborFaces&&) = default;
  FdNeighborFaces& operator=(FdNeighborFaces&&) = default;
  ~FdNeighborFaces() = default;

  /// The `faces` of the `elements` of a patch with FD neighbors, whose
  /// neighbors' packaged data is reconstructed with the `reconstructor`, the
  /// `reconstruction_method` and the `fix_to_atmosphere`, as on the host. The
  /// ghost data has `number_of_rdmp_values` RDMP values.
  FdNeighborFaces(
      const Kokkos::DefaultExecutionSpace& exec, size_t patch,
      const Mesh<3>& dg_mesh, const std::vector<Element<3>>& elements,
      const std::vector<Direction<3>>& face_directions,
      const std::vector<Face>& faces, const Reconstructor& reconstructor,
      evolution::dg::subcell::fd::ReconstructionMethod reconstruction_method,
      const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere);

  /// Whether there are faces with FD neighbors
  bool empty() const { return faces_.empty(); }

  /// Enqueue copying the volume data of the elements with FD neighbors and
  /// the `normals` of the faces (for each face direction) into pinned host
  /// memory on `exec` (the `geometry` is
  /// `DgPatchElements::Geometry::inertial()`, whose mesh velocity is copied
  /// if `mesh_is_moving`)
  void gather(
      const Kokkos::DefaultExecutionSpace& exec,
      const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
      const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
      const VolumeTermsOnDevice& volume_terms,
      const PatchVariables<domain::inertial_geometry_tags<3, true>>& geometry,
      bool mesh_is_moving,
      const std::vector<PatchVariables<face_normal_tags>>& normals);

  /// The ghost data of each element (by slot) for its FD neighbors from the
  /// data of the last `gather()`, after the device finished it, and empty for
  /// the elements without FD neighbors. Valid until the next call.
  const std::vector<gsl::span<const double>>& ghost_data();

  /// Write the neighbors' packaged data of the faces with FD neighbors into
  /// their `exterior` (in the order of the `host_faces`), from the ghost
  /// cells that the `host_faces` received and the data of the last
  /// `gather()`, with the `boundary_correction` and the `equation_of_state`
  void exterior_data(
      gsl::not_null<std::vector<HostFaces::PackagedData>*> exterior,
      const HostFaces& host_faces,
      const BoundaryCorrectionOnDevice& boundary_correction,
      const EquationOfState& equation_of_state);

 private:
  using geometry_tags = domain::inertial_geometry_tags<3, true>;

  Mesh<3> dg_mesh_{};
  std::vector<Element<3>> elements_{};
  size_t number_of_rdmp_values_ = 0;
  std::unique_ptr<Reconstructor> reconstructor_{};
  evolution::dg::subcell::fd::ReconstructionMethod reconstruction_method_{};
  VariableFixing::FixToAtmosphere<3> fix_to_atmosphere_{};
  std::vector<Direction<3>> face_directions_{};
  // For each face direction, the projection to the subcells next to the face
  // in the normal dimension, and the subcell mesh of those cells
  std::vector<Matrix> slab_projections_{};
  std::vector<Mesh<3>> slab_meshes_{};
  // The slots of the elements with FD neighbors (on the host and the device),
  // and for each of them its faces with FD neighbors (indices of `faces_`)
  std::vector<size_t> host_slots_{};
  Kokkos::View<size_t*> slots_{};
  std::vector<std::vector<size_t>> faces_of_slot_{};
  std::vector<Face> faces_{};
  // For each face direction, the slots of the faces with FD neighbors in it
  // (on the device) and the index of each face in them
  std::vector<Kokkos::View<size_t*>> slots_in_direction_{};
  std::vector<size_t> index_in_direction_{};
  // The gathered data, indexed like `host_slots_` and, for the normals, like
  // `slots_in_direction_`
  PatchVariables<subcell::evolved_tags_on_device, PinnedSpace> evolved_{};
  PatchVariables<hydro::grmhd_tags<DataVector>, PinnedSpace> primitives_{};
  PatchVariables<VolumeTermsOnDevice::gamma_tags, PinnedSpace> gammas_{};
  PatchVariables<geometry_tags, PinnedSpace> geometry_{};
  bool mesh_is_moving_ = false;
  std::vector<PatchVariables<face_normal_tags, PinnedSpace>> normals_{};
  // The ghost data of the elements with FD neighbors, and views of it by slot
  std::vector<DataVector> ghost_data_{};
  std::vector<gsl::span<const double>> ghost_data_by_slot_{};
};
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
