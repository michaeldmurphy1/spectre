// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "PointwiseFunctions/ConstraintDamping/GaussianSum.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace gh {
/// The evolved variables of the GH system, in the order of the variables of
/// `gh::System`
using evolved_tags_on_device =
    tmpl::list<gr::Tags::SpacetimeMetric<DataVector, 3>,
               Tags::Pi<DataVector, 3>, Tags::Phi<DataVector, 3>>;
/// Their time derivatives
using dt_tags_on_device = db::wrap_tags_in<::Tags::dt, evolved_tags_on_device>;

/*!
 * \brief The volume terms of the DG time derivative of the GH system with the
 * strong form, for a batch of elements whose data is on the device, as
 * `evolution::dg::Actions::detail::volume_terms` computes them with
 * `gh::TimeDerivative` for one element on the host.
 *
 * \details The time derivatives are computed in three steps:
 * 1. the partial derivatives of the GH variables (`DevicePartialDerivatives`);
 * 2. the constraint damping parameters from the damping functions
 *    (`gh::constraint_gammas_on_device`);
 * 3. the GH time derivatives (`gh::TimeDerivativeOnDevice`, which also adds
 *    the mesh velocity times the derivatives if the mesh moves).
 *
 * The GH system has no fluxes, so this is the whole volume term. Systems that
 * couple GH to other fields (e.g. GhValenciaDivClean) add their terms to
 * these: the GH variables are the first variables of their batches, which
 * they pass as batches of the GH variables only (see `PatchVariables`
 * constructed from a subview).
 *
 * The 3+1 variables of the GH time derivative, the constraint damping
 * parameters and the derivatives of the last `apply()` stay available for the
 * boundary terms. The intermediate results are in device memory that the
 * constructor allocates once.
 */
class VolumeTermsOnDevice {
 public:
  static constexpr size_t dim = 3;
  template <typename Tag>
  using Batch = typename ::Tags::PatchView<Tag>::type;

  /// The derivatives of the GH variables
  using deriv_tags = db::wrap_tags_in<::Tags::deriv, evolved_tags_on_device,
                                      tmpl::size_t<dim>, Frame::Inertial>;
  /// The constraint damping parameters
  using gamma_tags = tmpl::list<Tags::ConstraintGamma0, Tags::ConstraintGamma1,
                                Tags::ConstraintGamma2>;
  /// The components of the inverse Jacobian from the element logical to the
  /// inertial frame of a batch (in the storage order of `InverseJacobian`),
  /// e.g. of a `PatchVariables` that holds it
  using InverseJacobianView =
      Kokkos::View<const double***, Kokkos::LayoutStride>;
  /// The mesh velocity
  using MeshVelocity = TimeDerivativeOnDevice::MeshVelocity;

  VolumeTermsOnDevice() = default;

  /// Allocate the intermediate results for `number_of_elements` elements with
  /// the `mesh` on `exec`. The `gauge` is the gauge condition
  /// (`std::nullopt` for the harmonic gauge, see `gauges::gauge_on_device()`).
  VolumeTermsOnDevice(
      const Kokkos::DefaultExecutionSpace& exec, size_t number_of_elements,
      const Mesh<dim>& mesh,
      const std::optional<gauges::DampedHarmonicOnDevice>& gauge);

  /*!
   * \brief The same for the elements of a DG patch with the `meshes` (see
   * `evolution::dg::dg_patch::PatchMeshes`).
   *
   * \details With several meshes, the batches of `apply()` are those of all
   * grid points: the derivatives act on all elements with their meshes
   * (`DeviceDerivativesOfSeveralMeshes`), and the steps at each grid point act
   * on all grid points at once (as one grid point per element, see
   * `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`). The
   * results (e.g. `gh_cache()`) are batches of all grid points too:
   * `gh_cache()` as one grid point per element.
   */
  VolumeTermsOnDevice(
      const Kokkos::DefaultExecutionSpace& exec,
      const evolution::dg::dg_patch::PatchMeshes& meshes,
      const std::optional<gauges::DampedHarmonicOnDevice>& gauge);

  /*!
   * \brief Compute the volume terms `dt_vars` of the time derivatives of a
   * batch of elements.
   *
   * \param exec the execution space instance that runs the kernels.
   * \param dt_vars the time derivatives of the GH variables.
   * \param evolved_variables the GH variables.
   * \param inverse_jacobian the inverse Jacobian from the element logical to
   * the inertial frame (see `InverseJacobianView`).
   * \param grid_coordinates the grid coordinates, at which the damping
   * functions are evaluated.
   * \param inertial_coordinates the inertial coordinates, at which the gauge
   * is evaluated (unused in the harmonic gauge).
   * \param mesh_velocity the mesh velocity, if the mesh moves.
   * \param damping_functions the damping functions of \f$\gamma_0\f$,
   * \f$\gamma_1\f$ and \f$\gamma_2\f$ at the current time, in device memory.
   *
   * With several meshes, the batches of all grid points are passed as they
   * are stored (one element of all grid points), except the coordinates and
   * the mesh velocity, which are passed with one grid point per element (see
   * `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`).
   *
   * All work is only enqueued on `exec`.
   */
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             gsl::not_null<PatchVariables<dt_tags_on_device>*> dt_vars,
             const PatchVariables<evolved_tags_on_device>& evolved_variables,
             const InverseJacobianView& inverse_jacobian,
             const Batch<domain::Tags::Coordinates<dim, Frame::Grid>>&
                 grid_coordinates,
             const Batch<domain::Tags::Coordinates<dim, Frame::Inertial>>&
                 inertial_coordinates,
             const std::optional<Batch<MeshVelocity>>& mesh_velocity,
             const Kokkos::View<const ConstraintDamping::GaussianSum<dim>*>&
                 damping_functions);

  /// @{
  /// Results of the last `apply()` that the boundary terms use: the lapse,
  /// shift and inverse spatial metric (see `TimeDerivativeOnDevice::cache()`),
  /// the gauge source function and its derivative if the gauge isn't the
  /// harmonic gauge (see `TimeDerivativeOnDevice::gauge_cache()`), the
  /// constraint damping parameters and the derivatives of the GH variables
  const PatchVariables<TimeDerivativeOnDevice::cache_tags>& gh_cache() const {
    return gh_.cache();
  }
  const PatchVariables<TimeDerivativeOnDevice::gauge_cache_tags>&
  gh_gauge_cache() const {
    return gh_.gauge_cache();
  }
  const std::optional<gauges::DampedHarmonicOnDevice>& gauge() const {
    return gauge_;
  }
  const PatchVariables<gamma_tags>& gammas() const { return gammas_; }
  const PatchVariables<deriv_tags>& derivatives() const { return derivatives_; }
  /// @}

  /// The meshes of the elements (with several meshes, see the constructor)
  const evolution::dg::dg_patch::PatchMeshes& meshes() const { return meshes_; }

 private:
  void allocate(const Kokkos::DefaultExecutionSpace& exec,
                size_t number_of_points, size_t number_of_elements);

  size_t number_of_elements_ = 0;
  Mesh<dim> mesh_{};
  // With several meshes: the meshes and their derivatives
  evolution::dg::dg_patch::PatchMeshes meshes_{};
  DeviceDerivativesOfSeveralMeshes several_meshes_derivatives_{};
  std::optional<gauges::DampedHarmonicOnDevice> gauge_{};
  DevicePartialDerivatives partial_derivatives_{};
  TimeDerivativeOnDevice gh_{};
  PatchVariables<deriv_tags> derivatives_{};
  PatchVariables<gamma_tags> gammas_{};
};
}  // namespace gh
#endif  // SPECTRE_KOKKOS
