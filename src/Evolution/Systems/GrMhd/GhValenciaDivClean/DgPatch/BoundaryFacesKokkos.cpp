// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/BoundaryFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.tpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
void gather_boundary_inputs(
    const Kokkos::DefaultExecutionSpace& exec,
    const BoundaryFaces& boundary_faces,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const VolumeTermsOnDevice& volume_terms,
    const PatchVariables<subcell::dt_tags_on_device>& volume_dt,
    const PatchVariables<domain::inertial_geometry_tags<3, true>>& geometry) {
  gh::dg_patch::gather_boundary_inputs(
      exec, boundary_faces,
      leading_tags<gh::evolved_tags_on_device>(evolved_variables),
      volume_terms.gh_terms(), leading_tags<gh::dt_tags_on_device>(volume_dt),
      geometry);
  boundary_faces.gather<hydro::grmhd_tags<DataVector>>(exec, primitives);
}
}  // namespace grmhd::GhValenciaDivClean::dg_patch

template class evolution::dg::dg_patch::BoundaryFaces<
    grmhd::GhValenciaDivClean::dg_patch::BoundaryFacesPolicy>;
#endif  // SPECTRE_KOKKOS
