// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/VolumeTermsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/ConstraintGammasKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

namespace gh {
VolumeTermsOnDevice::VolumeTermsOnDevice(
    const Kokkos::DefaultExecutionSpace& exec, const size_t number_of_elements,
    const Mesh<dim>& mesh,
    const std::optional<gauges::DampedHarmonicOnDevice>& gauge)
    : number_of_elements_(number_of_elements),
      mesh_(mesh),
      gauge_(gauge),
      partial_derivatives_(
          mesh, partial_derivative_components<evolved_tags_on_device>()) {
  allocate(exec, mesh.number_of_grid_points(), number_of_elements);
}

VolumeTermsOnDevice::VolumeTermsOnDevice(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::dg::dg_patch::PatchMeshes& meshes,
    const std::optional<gauges::DampedHarmonicOnDevice>& gauge) {
  if (not meshes.has_several_meshes()) {
    *this = VolumeTermsOnDevice{exec, meshes.number_of_elements(),
                                meshes.mesh(0), gauge};
    return;
  }
  number_of_elements_ = 1;
  mesh_ = meshes.mesh(0);
  gauge_ = gauge;
  meshes_ = meshes;
  std::vector<Mesh<dim>> slot_meshes{};
  slot_meshes.reserve(meshes.number_of_elements());
  for (size_t slot = 0; slot < meshes.number_of_elements(); ++slot) {
    slot_meshes.push_back(meshes.slot_mesh(slot));
  }
  several_meshes_derivatives_ = DeviceDerivativesOfSeveralMeshes{
      exec,
      slot_meshes,
      partial_derivative_components<evolved_tags_on_device>(),
      {}};
  allocate(exec, meshes.number_of_points(), 1);
}

void VolumeTermsOnDevice::allocate(const Kokkos::DefaultExecutionSpace& exec,
                                   const size_t number_of_points,
                                   const size_t number_of_elements) {
  derivatives_ =
      PatchVariables<deriv_tags>{exec, number_of_points, number_of_elements};
  gammas_ =
      PatchVariables<gamma_tags>{exec, number_of_points, number_of_elements};
}

void VolumeTermsOnDevice::apply(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<dt_tags_on_device>*> dt_vars,
    const PatchVariables<evolved_tags_on_device>& evolved_variables,
    const InverseJacobianView& inverse_jacobian,
    const Batch<domain::Tags::Coordinates<dim, Frame::Grid>>& grid_coordinates,
    const Batch<domain::Tags::Coordinates<dim, Frame::Inertial>>&
        inertial_coordinates,
    const std::optional<Batch<MeshVelocity>>& mesh_velocity,
    const Kokkos::View<const ConstraintDamping::GaussianSum<dim>*>&
        damping_functions) {
  const bool several_meshes = meshes_.has_several_meshes();
  const size_t number_of_points = several_meshes
                                      ? meshes_.number_of_points()
                                      : mesh_.number_of_grid_points();
  ASSERT(evolved_variables.number_of_grid_points() == number_of_points and
             evolved_variables.number_of_elements() == number_of_elements_,
         "The evolved variables have "
             << evolved_variables.number_of_grid_points() << " points and "
             << evolved_variables.number_of_elements()
             << " elements instead of " << number_of_points << " and "
             << number_of_elements_);

  // The batches of the steps at each grid point: with several meshes, as one
  // grid point per element (the same memory as the batches of all grid
  // points, see `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`)
  auto dt = meshes_.points_as_elements(*dt_vars);
  const auto evolved = meshes_.points_as_elements(evolved_variables);
  const auto derivatives = meshes_.points_as_elements(derivatives_);
  const auto gammas = meshes_.points_as_elements(gammas_);

  // 1. The derivatives of the GH variables
  if (several_meshes) {
    several_meshes_derivatives_.partial_derivatives(
        exec, derivatives_.view(), evolved_variables.view(), inverse_jacobian);
  } else {
    partial_derivatives_.apply(exec, derivatives_.view(),
                               evolved_variables.view(), inverse_jacobian);
  }

  // 2. The constraint damping parameters
  constraint_gammas_on_device(
      exec, get<::Tags::PatchView<Tags::ConstraintGamma0>>(gammas),
      get<::Tags::PatchView<Tags::ConstraintGamma1>>(gammas),
      get<::Tags::PatchView<Tags::ConstraintGamma2>>(gammas), grid_coordinates,
      damping_functions);

  // 3. The GH time derivatives, and the mesh velocity times the derivatives
  using spacetime_metric_tag = gr::Tags::SpacetimeMetric<DataVector, dim>;
  using pi_tag = Tags::Pi<DataVector, dim>;
  using phi_tag = Tags::Phi<DataVector, dim>;
  gh_.apply(
      exec, get<::Tags::PatchView<::Tags::dt<spacetime_metric_tag>>>(dt),
      get<::Tags::PatchView<::Tags::dt<pi_tag>>>(dt),
      get<::Tags::PatchView<::Tags::dt<phi_tag>>>(dt),
      get<::Tags::PatchView<tmpl::at_c<deriv_tags, 0>>>(derivatives),
      get<::Tags::PatchView<tmpl::at_c<deriv_tags, 1>>>(derivatives),
      get<::Tags::PatchView<tmpl::at_c<deriv_tags, 2>>>(derivatives),
      get<::Tags::PatchView<spacetime_metric_tag>>(evolved),
      get<::Tags::PatchView<pi_tag>>(evolved),
      get<::Tags::PatchView<phi_tag>>(evolved),
      get<::Tags::PatchView<Tags::ConstraintGamma0>>(gammas),
      get<::Tags::PatchView<Tags::ConstraintGamma1>>(gammas),
      get<::Tags::PatchView<Tags::ConstraintGamma2>>(gammas), mesh_velocity,
      gauge_,
      gauge_.has_value() ? std::optional{inertial_coordinates} : std::nullopt);
}
}  // namespace gh
#endif  // SPECTRE_KOKKOS
