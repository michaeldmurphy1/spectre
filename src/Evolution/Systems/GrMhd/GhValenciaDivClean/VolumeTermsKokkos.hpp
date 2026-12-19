// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/CouplingKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/System.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "PointwiseFunctions/ConstraintDamping/GaussianSum.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace VariableFixing {
template <size_t Dim>
class FixToAtmosphere;
}  // namespace VariableFixing
/// \endcond

namespace grmhd::GhValenciaDivClean {
/// The fluxes of the GRMHD variables
using flux_tags_on_device =
    db::wrap_tags_in<::Tags::Flux,
                     typename ValenciaDivClean::System::flux_variables,
                     tmpl::size_t<3>, Frame::Inertial>;

/*!
 * \brief The rest mass density at or below which the DG time derivative
 * doesn't evolve the GRMHD variables of an element: if the density is at most
 * this everywhere in the element, the GRMHD time derivatives and fluxes are
 * zero and the fluid doesn't contribute to \f$\partial_t\Pi_{ab}\f$, as
 * `TimeDerivativeTerms` decides on the host.
 */
double atmosphere_density_of_time_derivative(
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere);

/*!
 * \brief The volume terms of the DG time derivative of the GhValenciaDivClean
 * system with the strong form, for a batch of elements with the same mesh
 * whose data is on the device, as `evolution::dg::Actions::detail::
 * volume_terms` computes them with `TimeDerivativeTerms` for one element on
 * the host, with the harmonic gauge.
 *
 * \details The time derivatives are computed as on the host:
 * 1. the partial derivatives of the GH variables (`DevicePartialDerivatives`);
 * 2. the constraint damping parameters from the damping functions;
 * 3. the GH time derivatives (`gh::TimeDerivativeOnDevice`, which also adds
 *    the mesh velocity times the derivatives if the mesh moves);
 * 4. the spacetime variables that the GRMHD fluxes and sources need
 *    (`subcell::grmhd_spacetime_on_device`, which is pointwise and so works
 *    on the DG grid as well);
 * 5. the GRMHD fluxes, the sources as the time derivatives (with the mesh
 *    velocity term \f$-u \partial_i v^i_g\f$), the mesh velocity term of the
 *    fluxes \f$F^i \to F^i - u v^i_g\f$, and the divergence of the fluxes
 *    (`DeviceDivergence`), which is subtracted;
 * 6. the stress energy of the fluid in \f$\partial_t\Pi_{ab}\f$.
 *
 * Elements in which the rest mass density is at most the
 * `atmosphere_density` everywhere don't evolve the fluid (see
 * `atmosphere_density_of_time_derivative`): their GRMHD time derivatives and
 * fluxes are zero, and step 6 skips them.
 *
 * The fluxes, the 3+1 variables of the GH time derivative, the constraint
 * damping parameters and the computed spacetime variables of the last
 * `apply()` stay available for the boundary terms. The intermediate results
 * are in device memory that the constructor allocates once.
 *
 * \note The GRMHD parts reuse pointwise functions of the FD time derivative
 * (`subcell` namespaces); they don't depend on the grid.
 */
class VolumeTermsOnDevice {
 public:
  static constexpr size_t dim = 3;
  template <typename Tag>
  using Batch = typename ::Tags::PatchView<Tag>::type;

  /// The derivatives of the GH variables
  using deriv_tags = db::wrap_tags_in<::Tags::deriv, subcell::gh_tags_on_device,
                                      tmpl::size_t<dim>, Frame::Inertial>;
  /// The constraint damping parameters
  using gamma_tags =
      tmpl::list<gh::Tags::ConstraintGamma0, gh::Tags::ConstraintGamma1,
                 gh::Tags::ConstraintGamma2>;
  /// The inverse Jacobian from the element logical to the inertial frame
  using inverse_jacobian_tags =
      tmpl::list<domain::Tags::InverseJacobian<dim, Frame::ElementLogical,
                                               Frame::Inertial>>;
  /// The components of the inverse Jacobian of a batch (in the storage order
  /// of `InverseJacobian`), e.g. of a `PatchVariables` that holds it
  using InverseJacobianView =
      Kokkos::View<const double***, Kokkos::LayoutStride>;
  /// The mesh velocity
  using MeshVelocity = gh::TimeDerivativeOnDevice::MeshVelocity;
  /// The divergence of the mesh velocity at the grid points
  struct DivMeshVelocity : db::SimpleTag {
    using type = Scalar<DataVector>;
  };

  VolumeTermsOnDevice() = default;

  /// Allocate the intermediate results for `number_of_elements` elements with
  /// the `mesh` on `exec`. The `gauge` is the gauge condition of the GH
  /// system (`std::nullopt` for the harmonic gauge, see
  /// `gh::gauges::gauge_on_device()`).
  VolumeTermsOnDevice(
      const Kokkos::DefaultExecutionSpace& exec, size_t number_of_elements,
      const Mesh<dim>& mesh,
      const std::optional<gh::gauges::DampedHarmonicOnDevice>& gauge);

  /*!
   * \brief The same for the elements of a DG patch with the `meshes` (a
   * prototype of patches with several meshes, see
   * `evolution::dg::dg_patch::PatchMeshes`).
   *
   * \details With several meshes, the batches of `apply()` are those of all
   * grid points: the derivatives and the divergence act on all elements with
   * their meshes (`DeviceDerivativesOfSeveralMeshes`), and the steps at each
   * grid point act on all grid points at once
   * (as one grid point per element, see
   * `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`), with
   * whether each grid point's element is in the atmosphere. The results
   * (e.g. `fluxes()` and `gh_cache()`) are batches of all grid points too:
   * `gh_cache()` as one grid point per element.
   */
  VolumeTermsOnDevice(
      const Kokkos::DefaultExecutionSpace& exec,
      const evolution::dg::dg_patch::PatchMeshes& meshes,
      const std::optional<gh::gauges::DampedHarmonicOnDevice>& gauge);

  /*!
   * \brief Compute the volume terms `dt_vars` of the time derivatives of a
   * batch of elements.
   *
   * \param exec the execution space instance that runs the kernels.
   * \param dt_vars the time derivatives of the evolved variables.
   * \param evolved_variables the evolved variables.
   * \param primitives the primitive variables.
   * \param inverse_jacobian the inverse Jacobian from the element logical to
   * the inertial frame (see `InverseJacobianView`).
   * \param grid_coordinates the grid coordinates, at which the damping
   * functions are evaluated.
   * \param inertial_coordinates the inertial coordinates, at which the gauge
   * is evaluated (unused in the harmonic gauge).
   * \param mesh_velocity the mesh velocity, if the mesh moves.
   * \param div_mesh_velocity the divergence of the mesh velocity, if the mesh
   * moves.
   * \param damping_functions the damping functions of \f$\gamma_0\f$,
   * \f$\gamma_1\f$ and \f$\gamma_2\f$ at the current time, in device memory.
   * \param constraint_damping_parameter the damping parameter of the
   * divergence cleaning field.
   * \param atmosphere_density the density at or below which the fluid of an
   * element isn't evolved (see `atmosphere_density_of_time_derivative`).
   *
   * With several meshes, the batches of all grid points are passed as they
   * are stored (one element of all grid points), except the coordinates, the
   * mesh velocity and its divergence, which are passed with one grid point
   * per element (see
   * `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`).
   *
   * All work is only enqueued on `exec`.
   */
  void apply(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<PatchVariables<subcell::dt_tags_on_device>*> dt_vars,
      const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
      const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
      const InverseJacobianView& inverse_jacobian,
      const Batch<domain::Tags::Coordinates<dim, Frame::Grid>>&
          grid_coordinates,
      const Batch<domain::Tags::Coordinates<dim, Frame::Inertial>>&
          inertial_coordinates,
      const std::optional<Batch<MeshVelocity>>& mesh_velocity,
      const std::optional<Batch<DivMeshVelocity>>& div_mesh_velocity,
      const Kokkos::View<const ConstraintDamping::GaussianSum<dim>*>&
          damping_functions,
      double constraint_damping_parameter, double atmosphere_density);

  /// @{
  /// Results of the last `apply()` that the boundary terms use: the GRMHD
  /// fluxes (with the mesh velocity term), the lapse, shift and inverse
  /// spatial metric (see `gh::TimeDerivativeOnDevice::cache()`), the gauge
  /// source function and its derivative if the gauge isn't the harmonic
  /// gauge (see `gh::TimeDerivativeOnDevice::gauge_cache()`), the
  /// constraint damping parameters, the derivatives of the GH variables, the
  /// computed spacetime variables (see
  /// `subcell::grmhd_spacetime_on_device`), and whether each element is in
  /// the atmosphere, i.e. doesn't evolve the fluid
  const PatchVariables<flux_tags_on_device>& fluxes() const { return fluxes_; }
  const PatchVariables<gh::TimeDerivativeOnDevice::cache_tags>& gh_cache()
      const {
    return gh_.cache();
  }
  const PatchVariables<gh::TimeDerivativeOnDevice::gauge_cache_tags>&
  gh_gauge_cache() const {
    return gh_.gauge_cache();
  }
  const std::optional<gh::gauges::DampedHarmonicOnDevice>& gauge() const {
    return gauge_;
  }
  const PatchVariables<gamma_tags>& gammas() const { return gammas_; }
  const PatchVariables<deriv_tags>& derivatives() const { return derivatives_; }
  const PatchVariables<subcell::computed_cell_spacetime_tags>& spacetime()
      const {
    return computed_spacetime_;
  }
  Kokkos::View<const bool*> in_atmosphere() const { return in_atmosphere_; }
  /// @}

  /// The meshes of the elements (with several meshes, see the constructor)
  const evolution::dg::dg_patch::PatchMeshes& meshes() const { return meshes_; }

 private:
  // Allocate the intermediate results, and the flags of the elements in the
  // atmosphere (one per grid point with several meshes)
  void allocate(const Kokkos::DefaultExecutionSpace& exec,
                size_t number_of_points, size_t number_of_elements,
                size_t number_of_atmosphere_flags);

  size_t number_of_elements_ = 0;
  Mesh<dim> mesh_{};
  // With several meshes: the meshes, and their derivatives and divergence
  evolution::dg::dg_patch::PatchMeshes meshes_{};
  DeviceDerivativesOfSeveralMeshes several_meshes_derivatives_{};
  std::optional<gh::gauges::DampedHarmonicOnDevice> gauge_{};
  DevicePartialDerivatives partial_derivatives_{};
  DeviceDivergence divergence_{};
  // For each component of the fluxes: the component of the evolved variables
  // and the index of the flux, for the mesh velocity term
  Kokkos::View<size_t**> flux_components_{};
  gh::TimeDerivativeOnDevice gh_{};
  PatchVariables<deriv_tags> derivatives_{};
  PatchVariables<gamma_tags> gammas_{};
  PatchVariables<subcell::computed_cell_spacetime_tags> computed_spacetime_{};
  PatchVariables<flux_tags_on_device> fluxes_{};
  PatchVariables<db::wrap_tags_in<::Tags::div, flux_tags_on_device>>
      divergences_{};
  Kokkos::View<bool*> in_atmosphere_{};
  // The divergence of the mesh velocity of each element if the mesh doesn't
  // move, i.e. zero
  Kokkos::View<double*> zero_div_mesh_velocity_{};
};
}  // namespace grmhd::GhValenciaDivClean
#endif  // SPECTRE_KOKKOS
