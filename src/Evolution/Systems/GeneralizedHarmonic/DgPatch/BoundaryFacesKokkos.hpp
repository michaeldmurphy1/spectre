// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <tuple>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryConditions/Bjorhus.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryConditions/DemandOutgoingCharSpeeds.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Constraints.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/System.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/VolumeTermsKokkos.hpp"
#include "PointwiseFunctions/GeneralRelativity/InverseSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeNormalVector.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace gh::dg_patch {
/// The GH data on the faces on external boundaries that the boundary
/// conditions use, which `gather_boundary_inputs()` gathers (see
/// `evolution::dg::dg_patch::BoundaryFaces`)
using boundary_input_tags = tmpl::append<
    evolved_tags_on_device,
    tmpl::list<Tags::ConstraintGamma1, Tags::ConstraintGamma2,
               gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
               gr::Tags::InverseSpatialMetric<DataVector, 3>>,
    VolumeTermsOnDevice::deriv_tags, dt_tags_on_device,
    tmpl::list<domain::Tags::Coordinates<3, Frame::Inertial>,
               domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                             Frame::Inertial>,
               domain::Tags::MeshVelocityTensor<3>, Tags::GaugeH<DataVector, 3>,
               Tags::SpacetimeDerivGaugeH<DataVector, 3>>>;

/*!
 * \brief Enqueue gathering the `boundary_input_tags` at the points of the
 * faces of the `boundary_faces` on `exec`.
 *
 * \details From the GH variables `evolved`, the `volume_terms` of the
 * substep, the time derivatives `volume_dt` of the volume terms, and the
 * `geometry` (`DgPatchElements::Geometry::inertial()`, or
 * `DgPatchElements::inertial_of_all()` with several meshes). The gauge source
 * function and its derivative are only gathered if the gauge isn't the
 * harmonic gauge (see `VolumeTermsOnDevice::gh_gauge_cache()`).
 */
template <typename Policy>
void gather_boundary_inputs(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::dg::dg_patch::BoundaryFaces<Policy>& boundary_faces,
    const PatchVariables<evolved_tags_on_device>& evolved,
    const VolumeTermsOnDevice& volume_terms,
    const PatchVariables<dt_tags_on_device>& volume_dt,
    const PatchVariables<domain::inertial_geometry_tags<3, true>>& geometry) {
  boundary_faces.template gather<evolved_tags_on_device>(exec, evolved);
  boundary_faces.template gather<
      tmpl::list<Tags::ConstraintGamma1, Tags::ConstraintGamma2>>(
      exec, volume_terms.gammas());
  boundary_faces.template gather<
      tmpl::list<gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
                 gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
      exec, volume_terms.gh_cache());
  if (volume_terms.gauge().has_value()) {
    boundary_faces
        .template gather<tmpl::list<Tags::GaugeH<DataVector, 3>,
                                    Tags::SpacetimeDerivGaugeH<DataVector, 3>>>(
            exec, volume_terms.gh_gauge_cache());
  }
  boundary_faces.template gather<VolumeTermsOnDevice::deriv_tags>(
      exec, volume_terms.derivatives());
  boundary_faces.template gather<dt_tags_on_device>(exec, volume_dt);
  boundary_faces.template gather<
      tmpl::list<domain::Tags::Coordinates<3, Frame::Inertial>,
                 domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                               Frame::Inertial>>>(exec,
                                                                  geometry);
  boundary_faces
      .template gather<tmpl::list<domain::Tags::MeshVelocityTensor<3>>>(
          exec, geometry);
}

/*!
 * \brief The GH temporaries among the `InteriorTags` that the boundary
 * conditions use but the device doesn't keep, from the data on the faces
 * `inputs` (`boundary_input_tags`), as the host computes them in the volume:
 * the inverse spacetime metric, the spacetime unit normal vector and the three
 * index constraint.
 *
 * \details The gauge source function and its derivative are zero in the
 * harmonic gauge, and otherwise gathered (`gauge_gathered`).
 */
template <typename InteriorTags, typename InputTags>
void boundary_condition_temporaries(
    const gsl::not_null<Variables<InteriorTags>*> interior,
    const Variables<InputTags>& inputs, const bool gauge_gathered) {
  const auto& lapse = get<gr::Tags::Lapse<DataVector>>(inputs);
  const auto& shift = get<gr::Tags::Shift<DataVector, 3>>(inputs);
  if constexpr (tmpl::list_contains_v<
                    InteriorTags,
                    gr::Tags::InverseSpacetimeMetric<DataVector, 3>>) {
    gr::inverse_spacetime_metric(
        make_not_null(
            &get<gr::Tags::InverseSpacetimeMetric<DataVector, 3>>(*interior)),
        lapse, shift,
        get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(inputs));
  }
  if constexpr (tmpl::list_contains_v<
                    InteriorTags,
                    gr::Tags::SpacetimeNormalVector<DataVector, 3>>) {
    gr::spacetime_normal_vector(
        make_not_null(
            &get<gr::Tags::SpacetimeNormalVector<DataVector, 3>>(*interior)),
        lapse, shift);
  }
  if constexpr (tmpl::list_contains_v<
                    InteriorTags, Tags::ThreeIndexConstraint<DataVector, 3>>) {
    three_index_constraint(
        make_not_null(
            &get<Tags::ThreeIndexConstraint<DataVector, 3>>(*interior)),
        get<::Tags::deriv<gr::Tags::SpacetimeMetric<DataVector, 3>,
                          tmpl::size_t<3>, Frame::Inertial>>(inputs),
        get<Tags::Phi<DataVector, 3>>(inputs));
  }
  // The harmonic gauge (otherwise they are gathered from the volume)
  if (not gauge_gathered) {
    if constexpr (tmpl::list_contains_v<InteriorTags,
                                        Tags::GaugeH<DataVector, 3>>) {
      for (auto& component : get<Tags::GaugeH<DataVector, 3>>(*interior)) {
        component = 0.0;
      }
    }
    if constexpr (tmpl::list_contains_v<
                      InteriorTags,
                      Tags::SpacetimeDerivGaugeH<DataVector, 3>>) {
      for (auto& component :
           get<Tags::SpacetimeDerivGaugeH<DataVector, 3>>(*interior)) {
        component = 0.0;
      }
    }
  }
}

/// The boundary conditions of GH DG patches (see
/// `evolution::dg::dg_patch::BoundaryFaces`): the time derivative conditions
/// `gh::BoundaryConditions::ConstraintPreservingBjorhus` (e.g. on outer
/// boundaries) and `gh::BoundaryConditions::DemandOutgoingCharSpeeds` (e.g. on
/// excision boundaries)
struct BoundaryFacesPolicy {
  using System = gh::System<3>;
  using boundary_conditions =
      tmpl::list<BoundaryConditions::ConstraintPreservingBjorhus<3>,
                 BoundaryConditions::DemandOutgoingCharSpeeds<3>>;
  using input_tags = boundary_input_tags;
  using packaged_data_tags = gh::packaged_data_tags;
  using BoundaryCorrection = BoundaryCorrections::UpwindPenalty<3>;
  struct Arguments {
    /// Whether the gauge source function and its derivative were gathered
    bool gauge_gathered = false;
  };
  template <typename InteriorTags>
  static void interior_temporaries(
      const gsl::not_null<Variables<InteriorTags>*> interior,
      const Variables<input_tags>& inputs, const Arguments& arguments) {
    boundary_condition_temporaries(interior, inputs, arguments.gauge_gathered);
  }
  static std::tuple<> package_data_arguments(const Arguments& /*arguments*/) {
    return {};
  }
};

/// The faces of GH DG patches on external boundaries
using BoundaryFaces =
    evolution::dg::dg_patch::BoundaryFaces<BoundaryFacesPolicy>;
}  // namespace gh::dg_patch

extern template class evolution::dg::dg_patch::BoundaryFaces<
    gh::dg_patch::BoundaryFacesPolicy>;
#endif  // SPECTRE_KOKKOS
