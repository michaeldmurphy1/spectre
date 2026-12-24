// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/VolumeTermsKokkos.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
template <size_t Dim>
class Direction;
/// \endcond

namespace gh {
/// The packaged data of the `BoundaryCorrections::UpwindPenalty` on the faces
using packaged_data_tags =
    typename BoundaryCorrections::UpwindPenalty<3>::dg_package_field_tags;

/// The magnitude of the normal and the unit normal covector on the faces, as
/// `evolution::dg::Tags::NormalCovectorAndMagnitude` holds them on the host
using face_normal_tags = tmpl::list<evolution::dg::Tags::MagnitudeOfNormal,
                                    evolution::dg::Tags::NormalCovector<3>>;

/*!
 * \brief Compute the normals and the packaged data of the
 * `BoundaryCorrections::UpwindPenalty` on the faces in `direction` of a batch
 * of DG elements on the device, as an element does on the host (see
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
 *   correction.
 *
 * The volume data are the GH variables, the results of the last
 * `VolumeTermsOnDevice::apply()` (the 3+1 variables and the constraint
 * damping parameters), the inverse Jacobian from the element logical to the
 * inertial frame, and the mesh velocity if the mesh moves. The
 * `packaged_data` and `normals` have the grid points of the face and the
 * elements of the batch. Enqueued on `exec`.
 *
 * The elements have the `meshes` (see
 * `evolution::dg::dg_patch::PatchMeshes`): with several meshes the volume
 * data are batches of all grid points (`gh_cache()` of the `volume_terms` as
 * one grid point per element), and the faces are padded to the most points
 * of a face, whose padding isn't written.
 */
void package_data_on_faces_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    gsl::not_null<PatchVariables<packaged_data_tags>*> packaged_data,
    gsl::not_null<PatchVariables<face_normal_tags>*> normals,
    const evolution::dg::dg_patch::PatchMeshes& meshes,
    const Direction<3>& direction,
    const PatchVariables<evolved_tags_on_device>& evolved_variables,
    const VolumeTermsOnDevice& volume_terms,
    const VolumeTermsOnDevice::InverseJacobianView& inverse_jacobian,
    const std::optional<
        VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>>&
        mesh_velocity);

/*!
 * \brief Compute the boundary corrections of the
 * `BoundaryCorrections::UpwindPenalty` with the strong form from the packaged
 * data on both sides of the faces of a batch on the device, as
 * `dg_boundary_terms` does on the host.
 *
 * \details The exterior data is that of the neighbors on the same grid
 * points, as computed by the neighbors (i.e. with their normals pointing out
 * of them). If `elements` isn't empty, only the elements with `elements(e)`
 * true are computed, and if `points_of_elements` isn't empty, only the first
 * `points_of_elements(e)` points of each element (e.g. of faces padded to more
 * points, see `evolution::dg::dg_patch::PatchMeshes`). Enqueued on `exec`.
 */
void boundary_terms_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    gsl::not_null<PatchVariables<evolved_tags_on_device>*> boundary_corrections,
    const PatchVariables<packaged_data_tags>& interior_packaged_data,
    const PatchVariables<packaged_data_tags>& exterior_packaged_data,
    const Kokkos::View<const bool*>& elements = {},
    const Kokkos::View<const size_t*>& points_of_elements = {});
}  // namespace gh
#endif  // SPECTRE_KOKKOS
