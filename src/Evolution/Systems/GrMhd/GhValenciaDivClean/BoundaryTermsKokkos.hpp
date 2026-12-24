// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <optional>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryCorrections/ProductOfCorrections.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
template <size_t Dim>
class Direction;
template <size_t Dim>
class Mesh;
namespace EquationsOfState {
template <bool IsRelativistic, size_t ThermodynamicDim>
class EquationOfState;
}  // namespace EquationsOfState
/// \endcond

namespace grmhd::GhValenciaDivClean {
/// The boundary correction of the DG elements whose boundary terms are
/// computed on the device
using BoundaryCorrectionOnDevice = BoundaryCorrections::ProductOfCorrections<
    gh::BoundaryCorrections::UpwindPenalty<3>,
    ValenciaDivClean::BoundaryCorrections::Hll>;

/// The packaged data of `BoundaryCorrectionOnDevice` on the faces
using packaged_data_tags =
    typename BoundaryCorrectionOnDevice::dg_package_field_tags;

/// The magnitude of the normal and the unit normal covector on the faces, as
/// `evolution::dg::Tags::NormalCovectorAndMagnitude` holds them on the host
using face_normal_tags = gh::face_normal_tags;

/*!
 * \brief Compute the packaged data of `BoundaryCorrectionOnDevice` on the
 * faces in `direction` of a batch of DG elements with the same `mesh` on the
 * device, as an element does on the host (see
 * `evolution::dg::Actions::detail::internal_mortar_data`).
 *
 * \details The face values are the values at the volume grid points on the
 * face (`dg::volume_point_on_face`), so the quadrature in the normal direction
 * must include the boundary, as for Gauss-Lobatto points. As on the host:
 * - the unit normal covector is row `direction.dimension()` of the inverse
 *   Jacobian (negated on the lower side), normalized with the inverse spatial
 *   metric, and its magnitude is kept in the `normals`;
 * - the normal vector is the covector raised with the inverse spatial metric;
 * - with a moving mesh, the normal dot the mesh velocity is passed to the
 *   corrections;
 * - the GH packaged data is that of `gh::package_data_on_faces_on_device`;
 * - `Hll` decides for each face whether to use the hydro characteristic
 *   speeds (`Hll::use_hydro_speeds`) from the density and \f$\tilde{B}^i\f$
 *   on the face.
 *
 * The volume data are the evolved and primitive variables, the results of
 * the last `VolumeTermsOnDevice::apply()` (the GRMHD fluxes, the 3+1
 * variables and the constraint damping parameters), the inverse Jacobian from
 * the element logical to the inertial frame, and the mesh velocity if the
 * mesh moves. The `packaged_data` and `normals` have the grid points of the
 * face and the elements of the batch. `use_hydro_speeds_scratch` holds the
 * decisions of `Hll` between calls, so that they aren't allocated every time.
 * Enqueued on `exec`.
 *
 * The elements have the `meshes` (a prototype of patches with several
 * meshes, see `evolution::dg::dg_patch::PatchMeshes`): with several meshes
 * the volume data are batches of all grid points (`gh_cache()` of the
 * `volume_terms` as one grid point per element), and the faces are padded
 * to the most points of a face, whose padding isn't written.
 */
void package_data_on_faces_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    gsl::not_null<PatchVariables<packaged_data_tags>*> packaged_data,
    gsl::not_null<PatchVariables<face_normal_tags>*> normals,
    gsl::not_null<Kokkos::View<bool*>*> use_hydro_speeds_scratch,
    const evolution::dg::dg_patch::PatchMeshes& meshes,
    const Direction<3>& direction,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const VolumeTermsOnDevice& volume_terms,
    const VolumeTermsOnDevice::InverseJacobianView& inverse_jacobian,
    const std::optional<
        VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>>&
        mesh_velocity,
    const ValenciaDivClean::BoundaryCorrections::Hll& hll,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state);

/*!
 * \brief Compute the boundary corrections of `BoundaryCorrectionOnDevice`
 * with the strong form from the packaged data on both sides of the faces of a
 * batch on the device, as `dg_boundary_terms` does on the host.
 *
 * \details The exterior data is that of the neighbors on the same grid
 * points, as computed by the neighbors (i.e. with their normals pointing out
 * of them). The `boundary_corrections` hold the corrections of the evolved
 * variables. If `elements` isn't empty, only the elements with `elements(e)`
 * true are computed, and if `points_of_elements` isn't empty, only the first
 * `points_of_elements(e)` points of each element (e.g. of faces padded to more
 * points, see `evolution::dg::dg_patch::PatchMeshes`). Enqueued on `exec`.
 */
void boundary_terms_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    gsl::not_null<PatchVariables<subcell::evolved_tags_on_device>*>
        boundary_corrections,
    const PatchVariables<packaged_data_tags>& interior_packaged_data,
    const PatchVariables<packaged_data_tags>& exterior_packaged_data,
    const Kokkos::View<const bool*>& elements = {},
    const Kokkos::View<const size_t*>& points_of_elements = {});
}  // namespace grmhd::GhValenciaDivClean
#endif  // SPECTRE_KOKKOS
