// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/Tensor/TypeAliases.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Tags.hpp"
#include "PointwiseFunctions/Hydro/TagsDeclarations.hpp"

/// \cond
namespace db {
class Access;
}  // namespace db
class DataVector;
template <size_t VolumeDim>
class Direction;
template <size_t VolumeDim>
struct DirectionalId;
template <size_t Dim, typename T>
class DirectionalIdMap;
template <size_t VolumeDim>
class Element;
namespace EquationsOfState {
template <bool IsRelativistic, size_t ThermodynamicDim>
class EquationOfState;
}  // namespace EquationsOfState
namespace evolution {
class BoundaryCorrection;
}  // namespace evolution
namespace evolution::dg::subcell {
class GhostData;
}  // namespace evolution::dg::subcell
namespace grmhd::GhValenciaDivClean::fd {
template <typename System>
class Reconstructor;
}  // namespace grmhd::GhValenciaDivClean::fd
template <size_t Dim>
class Mesh;
namespace VariableFixing {
template <size_t Dim>
class FixToAtmosphere;
}  // namespace VariableFixing
/// \endcond

namespace grmhd::GhValenciaDivClean::subcell {
/*!
 * \brief On elements using DG, reconstructs the interface data from a
 * neighboring element doing subcell.
 *
 * The neighbor's packaged data needed by the boundary correction is computed
 * and returned so that it can be used for solving the Riemann problem on the
 * interfaces.
 *
 * Note that for strict conservation the Riemann solve should be done on the
 * subcells, with the correction being projected back to the DG interface.
 * However, in practice such strict conservation doesn't seem to be necessary
 * and can be explained by that we only need strict conservation at shocks, and
 * if one element is doing DG, then we aren't at a shock.
 *
 * Each interface is computed by `neighbor_packaged_data_on_face`.
 *
 * Developer note: For performance reasons We should consider storing the mesh
 * velocity on the faces instead of re-slicing/projecting.
 */
template <typename System>
struct NeighborPackagedData {
  static DirectionalIdMap<3, DataVector> apply(
      const db::Access& box,
      const std::vector<DirectionalId<3>>& mortars_to_reconstruct_to);
};

/*!
 * \brief The packaged data of the neighbor doing subcell in the `direction`
 * of a DG `element`, on the DG face, as `NeighborPackagedData` computes it
 * from the DataBox of the element.
 *
 * \details The neighbor's ghost cells are in `ghost_data`, and the
 * `subcell_volume_prims` and `subcell_volume_spacetime_vars` are those of the
 * element projected to its `subcell_mesh`. Since the reconstruction only reads
 * the subcells next to the face, these may also be only those cells: the
 * `subcell_mesh` then has as many cells as the reconstructor's ghost zone in
 * the dimension of `direction`. The mesh velocity (if the mesh
 * moves), the constraint damping parameters \f$\gamma_1\f$ and
 * \f$\gamma_2\f$, and the element's outward unit normal covector are those on
 * the element's DG face in `direction`. The result holds the
 * `dg_package_field_tags` of the `boundary_correction`'s derived class at the
 * points of the DG face, as a `Variables` does. Only boundary corrections whose
 * packaged data uses no volume data except the equation of state are
 * supported (checked at compile time).
 */
template <typename System>
DataVector neighbor_packaged_data_on_face(
    const evolution::BoundaryCorrection& boundary_correction,
    const fd::Reconstructor<System>& reconstructor,
    const EquationsOfState::EquationOfState<true, 3>& eos,
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
    const Element<3>& element,
    const DirectionalIdMap<3, evolution::dg::subcell::GhostData>& ghost_data,
    const Mesh<3>& dg_mesh, const Mesh<3>& subcell_mesh,
    evolution::dg::subcell::fd::ReconstructionMethod reconstruction_method,
    const Variables<hydro::grmhd_tags<DataVector>>& subcell_volume_prims,
    const Variables<Tags::spacetime_reconstruction_tags>&
        subcell_volume_spacetime_vars,
    const Direction<3>& direction,
    const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>&
        mesh_velocity_on_dg_face,
    const Scalar<DataVector>& gamma1_on_dg_face,
    const Scalar<DataVector>& gamma2_on_dg_face,
    const tnsr::i<DataVector, 3, Frame::Inertial>&
        unit_normal_covector_on_dg_face);
}  // namespace grmhd::GhValenciaDivClean::subcell
