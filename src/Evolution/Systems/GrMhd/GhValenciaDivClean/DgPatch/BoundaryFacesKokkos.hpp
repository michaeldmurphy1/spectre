// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <tuple>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryConditions/ConstraintPreservingFreeOutflow.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Patches/ElementVariablesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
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
/// The boundary conditions of GhValenciaDivClean DG patches (see
/// `evolution::dg::dg_patch::BoundaryFaces`): only
/// `BoundaryConditions::ConstraintPreservingFreeOutflow`. The GH temporaries
/// are those of GH patches (see `gh::dg_patch::boundary_input_tags`), and the
/// boundary conditions also use the primitive variables.
struct BoundaryFacesPolicy {
  using System = patches::System;
  using boundary_conditions =
      tmpl::list<BoundaryConditions::ConstraintPreservingFreeOutflow>;
  using input_tags = tmpl::append<gh::dg_patch::boundary_input_tags,
                                  hydro::grmhd_tags<DataVector>>;
  using packaged_data_tags = GhValenciaDivClean::packaged_data_tags;
  using BoundaryCorrection = BoundaryCorrectionOnDevice;
  using EquationOfState = EquationsOfState::EquationOfState<true, 3>;
  struct Arguments {
    /// The equation of state, for the packaged data
    const EquationOfState* equation_of_state = nullptr;
    /// Whether the gauge source function and its derivative were gathered
    bool gauge_gathered = false;
  };
  template <typename InteriorTags>
  static void interior_temporaries(
      const gsl::not_null<Variables<InteriorTags>*> interior,
      const Variables<input_tags>& inputs, const Arguments& arguments) {
    gh::dg_patch::boundary_condition_temporaries(interior, inputs,
                                                 arguments.gauge_gathered);
  }
  static std::tuple<const EquationOfState&> package_data_arguments(
      const Arguments& arguments) {
    return {*arguments.equation_of_state};
  }
};

/// The faces of GhValenciaDivClean DG patches on external boundaries
using BoundaryFaces =
    evolution::dg::dg_patch::BoundaryFaces<BoundaryFacesPolicy>;

/// Enqueue gathering the `BoundaryFacesPolicy::input_tags` at the points of
/// the faces of the `boundary_faces` on `exec`, as
/// `gh::dg_patch::gather_boundary_inputs()` does, and the `primitives`
void gather_boundary_inputs(
    const Kokkos::DefaultExecutionSpace& exec,
    const BoundaryFaces& boundary_faces,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const VolumeTermsOnDevice& volume_terms,
    const PatchVariables<subcell::dt_tags_on_device>& volume_dt,
    const PatchVariables<domain::inertial_geometry_tags<3, true>>& geometry);
}  // namespace grmhd::GhValenciaDivClean::dg_patch

extern template class evolution::dg::dg_patch::BoundaryFaces<
    grmhd::GhValenciaDivClean::dg_patch::BoundaryFacesPolicy>;
#endif  // SPECTRE_KOKKOS
