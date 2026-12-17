// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/ConstraintGammasKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/CouplingKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Subcell/SourcesOnDeviceKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean {
namespace {
template <typename Tag>
using Batch = typename ::Tags::PatchView<Tag>::type;

// The divergence of the mesh velocity of an element that doesn't move
struct ZeroDivMeshVelocity : db::SimpleTag {
  using type = double;
};

constexpr size_t number_of_gh_variables =
    Variables<subcell::gh_tags_on_device>::number_of_independent_components;
constexpr size_t number_of_grmhd_variables =
    Variables<ValenciaDivClean::subcell::evolved_tags_on_device>::
        number_of_independent_components;
static_assert(
    std::is_same_v<
        subcell::evolved_tags_on_device,
        tmpl::append<subcell::gh_tags_on_device,
                     ValenciaDivClean::subcell::evolved_tags_on_device>>,
    "The GRMHD variables must follow the GH variables");
static_assert(
    std::is_same_v<typename ValenciaDivClean::System::flux_variables,
                   ValenciaDivClean::subcell::evolved_tags_on_device>,
    "Every GRMHD variable must have a flux, in the order of the variables, so "
    "that the divergences of the fluxes are in the order of the time "
    "derivatives");

// For each component of the fluxes: the component of the evolved variables
// that it transports and the index of the flux, as the mesh velocity term of
// `evolution::dg::Actions::detail::volume_terms` reads them
std::vector<std::array<size_t, 2>> mesh_velocity_flux_components() {
  std::vector<std::array<size_t, 2>> result{};
  tmpl::for_each<flux_tags_on_device>([&result]<typename FluxTag>(
                                          tmpl::type_<FluxTag> /*meta*/) {
    using VariableTag = typename FluxTag::tag;
    size_t variable_offset = 0;
    tmpl::for_each<subcell::evolved_tags_on_device>(
        [&variable_offset]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          if (tmpl::index_of<subcell::evolved_tags_on_device, Tag>::value <
              tmpl::index_of<subcell::evolved_tags_on_device,
                             VariableTag>::value) {
            variable_offset += Tag::type::size();
          }
        });
    using Flux = typename FluxTag::type;
    for (size_t c = 0; c < Flux::size(); ++c) {
      const auto index = Flux::structure::get_canonical_tensor_index(c);
      std::array<size_t, VariableTag::type::rank()> variable_index{};
      for (size_t r = 0; r < variable_index.size(); ++r) {
        gsl::at(variable_index, r) = gsl::at(index, r + 1);
      }
      result.push_back({{variable_offset + VariableTag::type::get_storage_index(
                                               variable_index),
                         index[0]}});
    }
  });
  return result;
}
}  // namespace

double atmosphere_density_of_time_derivative(
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere) {
  // As `TimeDerivativeTerms::apply`
  return std::min(
             {fix_to_atmosphere.density_of_atmosphere(),
              (fix_to_atmosphere.velocity_limiting().has_value()
                   ? fix_to_atmosphere.velocity_limiting()
                         ->atmosphere_density_cutoff
                   : std::numeric_limits<double>::infinity()),
              (fix_to_atmosphere.kappa_limiting().has_value()
                   ? fix_to_atmosphere.kappa_limiting()->density_lower_bound
                   : std::numeric_limits<double>::infinity())}) *
         (1.0 + 10.0 * std::numeric_limits<double>::epsilon());
}

VolumeTermsOnDevice::VolumeTermsOnDevice(
    const Kokkos::DefaultExecutionSpace& exec, const size_t number_of_elements,
    const Mesh<dim>& mesh,
    const std::optional<gh::gauges::DampedHarmonicOnDevice>& gauge)
    : number_of_elements_(number_of_elements),
      mesh_(mesh),
      gauge_(gauge),
      partial_derivatives_(
          mesh, partial_derivative_components<subcell::gh_tags_on_device>()),
      divergence_(mesh, divergence_components<flux_tags_on_device>()) {
  allocate(exec, mesh.number_of_grid_points(), number_of_elements,
           number_of_elements);
}

VolumeTermsOnDevice::VolumeTermsOnDevice(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::dg::dg_patch::PatchMeshes& meshes,
    const std::optional<gh::gauges::DampedHarmonicOnDevice>& gauge) {
  if (not meshes.has_several_meshes()) {
    *this = VolumeTermsOnDevice{exec, meshes.number_of_elements(),
                                meshes.mesh(0), gauge};
    return;
  }
  number_of_elements_ = 1;
  // For the `Mesh` argument of the fluxes, which only the host checks
  mesh_ = meshes.mesh(0);
  gauge_ = gauge;
  meshes_ = meshes;
  for (size_t m = 0; m < meshes.number_of_meshes(); ++m) {
    mesh_partial_derivatives_.emplace_back(
        meshes.mesh(m),
        partial_derivative_components<subcell::gh_tags_on_device>());
    mesh_divergences_.emplace_back(
        meshes.mesh(m), divergence_components<flux_tags_on_device>());
  }
  // Whether each grid point's element is in the atmosphere
  allocate(exec, meshes.number_of_points(), 1, meshes.number_of_points());
}

void VolumeTermsOnDevice::allocate(const Kokkos::DefaultExecutionSpace& exec,
                                   const size_t number_of_points,
                                   const size_t number_of_elements,
                                   const size_t number_of_atmosphere_flags) {
  derivatives_ =
      PatchVariables<deriv_tags>{exec, number_of_points, number_of_elements};
  gammas_ =
      PatchVariables<gamma_tags>{exec, number_of_points, number_of_elements};
  computed_spacetime_ = PatchVariables<subcell::computed_cell_spacetime_tags>{
      exec, number_of_points, number_of_elements};
  fluxes_ = PatchVariables<flux_tags_on_device>{exec, number_of_points,
                                                number_of_elements};
  divergences_ =
      PatchVariables<db::wrap_tags_in<::Tags::div, flux_tags_on_device>>{
          exec, number_of_points, number_of_elements};
  in_atmosphere_ = Kokkos::View<bool*>{
      Kokkos::view_alloc(exec, "GhValenciaDivClean elements in atmosphere"),
      number_of_atmosphere_flags};
  zero_div_mesh_velocity_ = Kokkos::View<double*>{
      Kokkos::view_alloc(exec, "GhValenciaDivClean zero div mesh velocity"),
      number_of_atmosphere_flags};
  const auto components = mesh_velocity_flux_components();
  flux_components_ = Kokkos::View<size_t**>{
      "GhValenciaDivClean flux components", components.size(), 2};
  const auto host_components = Kokkos::create_mirror_view(flux_components_);
  for (size_t c = 0; c < components.size(); ++c) {
    host_components(c, 0) = components[c][0];
    host_components(c, 1) = components[c][1];
  }
  Kokkos::deep_copy(exec, flux_components_, host_components);
  // The host mirror is freed when this returns
  exec.fence("GhValenciaDivClean::VolumeTermsOnDevice");
}

void VolumeTermsOnDevice::apply(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<subcell::dt_tags_on_device>*> dt_vars,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const InverseJacobianView& inverse_jacobian,
    const Batch<domain::Tags::Coordinates<dim, Frame::Grid>>& grid_coordinates,
    const Batch<domain::Tags::Coordinates<dim, Frame::Inertial>>&
        inertial_coordinates,
    const std::optional<Batch<MeshVelocity>>& mesh_velocity,
    const std::optional<Batch<DivMeshVelocity>>& div_mesh_velocity,
    const Kokkos::View<const ConstraintDamping::GaussianSum<dim>*>&
        damping_functions,
    const double constraint_damping_parameter,
    const double atmosphere_density) {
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
  ASSERT(mesh_velocity.has_value() == div_mesh_velocity.has_value(),
         "The mesh velocity and its divergence must both be given or both "
         "not");

  ASSERT(not(several_meshes and mesh_velocity.has_value()),
         "Several meshes don't support moving meshes yet");
  // The batches of the steps at each grid point: with several meshes, as one
  // grid point per element (the same memory as the batches of all grid
  // points, see `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`)
  const size_t points = several_meshes ? 1 : number_of_points;
  const size_t elements =
      several_meshes ? meshes_.number_of_points() : number_of_elements_;
  auto dt = meshes_.points_as_elements(*dt_vars);
  const auto evolved = meshes_.points_as_elements(evolved_variables);
  const auto prims = meshes_.points_as_elements(primitives);
  const auto derivatives = meshes_.points_as_elements(derivatives_);
  const auto gammas = meshes_.points_as_elements(gammas_);
  auto computed_spacetime = meshes_.points_as_elements(computed_spacetime_);
  auto fluxes_at_points = meshes_.points_as_elements(fluxes_);
  const auto divergences_at_points = meshes_.points_as_elements(divergences_);

  // 1. The derivatives of the GH variables (on each mesh's segment)
  if (several_meshes) {
    for (size_t m = 0; m < meshes_.number_of_meshes(); ++m) {
      mesh_partial_derivatives_[m].apply(
          exec, meshes_.segment(derivatives_.view(), m),
          meshes_.segment(evolved_variables.view(), m),
          meshes_.segment(inverse_jacobian, m));
    }
  } else {
    partial_derivatives_.apply(exec, derivatives_.view(),
                               evolved_variables.view(), inverse_jacobian);
  }

  // 2. The constraint damping parameters
  gh::constraint_gammas_on_device(
      exec, get<::Tags::PatchView<gh::Tags::ConstraintGamma0>>(gammas),
      get<::Tags::PatchView<gh::Tags::ConstraintGamma1>>(gammas),
      get<::Tags::PatchView<gh::Tags::ConstraintGamma2>>(gammas),
      grid_coordinates, damping_functions);

  // 3. The GH time derivatives, and the mesh velocity times the derivatives
  using spacetime_metric_tag = gr::Tags::SpacetimeMetric<DataVector, dim>;
  using pi_tag = gh::Tags::Pi<DataVector, dim>;
  using phi_tag = gh::Tags::Phi<DataVector, dim>;
  const auto spacetime_metric =
      get<::Tags::PatchView<spacetime_metric_tag>>(evolved);
  const auto pi = get<::Tags::PatchView<pi_tag>>(evolved);
  const auto phi = get<::Tags::PatchView<phi_tag>>(evolved);
  gh_.apply(
      exec, get<::Tags::PatchView<::Tags::dt<spacetime_metric_tag>>>(dt),
      get<::Tags::PatchView<::Tags::dt<pi_tag>>>(dt),
      get<::Tags::PatchView<::Tags::dt<phi_tag>>>(dt),
      get<::Tags::PatchView<tmpl::at_c<deriv_tags, 0>>>(derivatives),
      get<::Tags::PatchView<tmpl::at_c<deriv_tags, 1>>>(derivatives),
      get<::Tags::PatchView<tmpl::at_c<deriv_tags, 2>>>(derivatives),
      spacetime_metric, pi, phi,
      get<::Tags::PatchView<gh::Tags::ConstraintGamma0>>(gammas),
      get<::Tags::PatchView<gh::Tags::ConstraintGamma1>>(gammas),
      get<::Tags::PatchView<gh::Tags::ConstraintGamma2>>(gammas), mesh_velocity,
      gauge_,
      gauge_.has_value() ? std::optional{inertial_coordinates} : std::nullopt);

  // 4. The spacetime variables that the GRMHD fluxes and sources need
  const auto& gh_cache = gh_.cache();
  const auto lapse =
      get<::Tags::PatchView<gr::Tags::Lapse<DataVector>>>(gh_cache);
  const auto shift =
      get<::Tags::PatchView<gr::Tags::Shift<DataVector, dim>>>(gh_cache);
  const auto inverse_spatial_metric =
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, dim>>>(
          gh_cache);
  subcell::grmhd_spacetime_on_device(exec, make_not_null(&computed_spacetime),
                                     spacetime_metric, pi, phi, lapse, shift,
                                     inverse_spatial_metric);
  const auto spacetime =
      subcell::cell_spacetime_views(computed_spacetime, spacetime_metric, phi,
                                    lapse, shift, inverse_spatial_metric);

  // 5. The elements in the atmosphere, which don't evolve the fluid (with
  // several meshes, whether each grid point's element is)
  {
    const auto rest_mass_density =
        get(get<::Tags::PatchView<hydro::Tags::RestMassDensity<DataVector>>>(
            primitives));
    const auto in_atmosphere = in_atmosphere_;
    using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
    if (several_meshes) {
      const auto offsets = meshes_.device_tables().offsets;
      Kokkos::parallel_for(
          "GhValenciaDivClean::VolumeTermsOnDevice::in_atmosphere",
          TeamPolicy(exec, static_cast<int>(meshes_.number_of_elements()),
                     Kokkos::AUTO),
          KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            const auto e = static_cast<size_t>(team.league_rank());
            const size_t first = offsets(e);
            const size_t end = offsets(e + 1);
            double maximum = -std::numeric_limits<double>::infinity();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, first, end),
                [&](const size_t i, double& local_maximum) {
                  local_maximum =
                      Kokkos::max(local_maximum, rest_mass_density(i, 0));
                },
                Kokkos::Max<double>(maximum));
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, first, end), [&](const size_t i) {
                  in_atmosphere(i) = maximum <= atmosphere_density;
                });
          });
    } else {
      Kokkos::parallel_for(
          "GhValenciaDivClean::VolumeTermsOnDevice::in_atmosphere",
          TeamPolicy(exec, static_cast<int>(number_of_elements_), Kokkos::AUTO),
          KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            const auto e = static_cast<size_t>(team.league_rank());
            double maximum = -std::numeric_limits<double>::infinity();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, number_of_points),
                [&](const size_t i, double& local_maximum) {
                  local_maximum =
                      Kokkos::max(local_maximum, rest_mass_density(i, e));
                },
                Kokkos::Max<double>(maximum));
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
              in_atmosphere(e) = maximum <= atmosphere_density;
            });
          });
    }
  }

  // 6. The GRMHD fluxes
  const auto argument = [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    if constexpr (tmpl::list_contains_v<subcell::evolved_tags_on_device, Tag>) {
      return get<::Tags::PatchView<Tag>>(evolved);
    } else if constexpr (tmpl::list_contains_v<hydro::grmhd_tags<DataVector>,
                                               Tag>) {
      return get<::Tags::PatchView<Tag>>(prims);
    } else if constexpr (tmpl::list_contains_v<
                             ValenciaDivClean::subcell::cell_spacetime_tags,
                             Tag>) {
      return tuples::get<::Tags::PatchView<Tag>>(spacetime);
    } else if constexpr (std::is_same_v<Tag, ValenciaDivClean::Tags::
                                                 ConstraintDampingParameter>) {
      return constraint_damping_parameter;
    } else if constexpr (std::is_same_v<Tag, domain::Tags::Mesh<dim>>) {
      return mesh_;
    } else if constexpr (std::is_same_v<Tag, DivMeshVelocity>) {
      return *div_mesh_velocity;
    } else {
      static_assert(
          std::is_same_v<Tag, ::Tags::PerElement<ZeroDivMeshVelocity>>,
          "Unexpected argument of the GRMHD fluxes or sources");
      return Kokkos::View<const double*>{zero_div_mesh_velocity_};
    }
  };
  const auto apply_pointwise = [&]<typename Function, typename ResultTags>(
                                   const auto results,
                                   tmpl::type_<Function> /*meta*/,
                                   ResultTags /*meta*/) {
    apply_pointwise_on_device<Function>(
        exec, results, ResultTags{}, typename Function::argument_tags{},
        [&]<typename... ArgumentTags>(tmpl::list<ArgumentTags...> /*meta*/) {
          return make_device_arguments<ArgumentTags...>(
              exec, argument(tmpl::type_<ArgumentTags>{})...);
        }(typename Function::argument_tags{}));
  };
  apply_pointwise(make_not_null(&fluxes_at_points),
                  tmpl::type_<ValenciaDivClean::ComputeFluxes>{},
                  typename ValenciaDivClean::ComputeFluxes::return_tags{});

  // 7. The sources as the time derivatives, with the mesh velocity term
  if (div_mesh_velocity.has_value()) {
    using Sources =
        ValenciaDivClean::subcell::SourcesAsTimeDerivatives<DivMeshVelocity>;
    apply_pointwise(make_not_null(&dt), tmpl::type_<Sources>{},
                    typename Sources::return_tags{});
  } else {
    using Sources = ValenciaDivClean::subcell::SourcesAsTimeDerivatives<
        ::Tags::PerElement<ZeroDivMeshVelocity>>;
    apply_pointwise(make_not_null(&dt), tmpl::type_<Sources>{},
                    typename Sources::return_tags{});
  }

  // 8. The mesh velocity term of the fluxes, F^i -= u v^i_g
  const auto& evolved_view = evolved.view();
  const auto fluxes = fluxes_at_points.view();
  const auto in_atmosphere = in_atmosphere_;
  if (mesh_velocity.has_value()) {
    const auto mesh_velocity_x = get<0>(*mesh_velocity);
    const auto mesh_velocity_y = get<1>(*mesh_velocity);
    const auto mesh_velocity_z = get<2>(*mesh_velocity);
    const auto components = flux_components_;
    const size_t number_of_fluxes = flux_components_.extent(0);
    Kokkos::parallel_for(
        "GhValenciaDivClean::VolumeTermsOnDevice::mesh_velocity_fluxes",
        Kokkos::RangePolicy<>(exec, 0, points * elements),
        KOKKOS_LAMBDA(const size_t k) {
          const size_t i = k % points;
          const size_t e = k / points;
          // The host skips the term where the fluid isn't evolved
          if (in_atmosphere(e)) {
            return;
          }
          const double velocity_x = mesh_velocity_x(i, e);
          const double velocity_y = mesh_velocity_y(i, e);
          const double velocity_z = mesh_velocity_z(i, e);
          for (size_t c = 0; c < number_of_fluxes; ++c) {
            // Selected rather than read from an array indexed at run time,
            // which would live in local memory
            const size_t d = components(c, 1);
            const double velocity =
                d == 0 ? velocity_x : (d == 1 ? velocity_y : velocity_z);
            fluxes(i, c, e) -= evolved_view(i, components(c, 0), e) * velocity;
          }
        });
  }

  // 9. The divergence of the fluxes, which is subtracted, and no GRMHD time
  // derivatives and fluxes in the atmosphere
  if (several_meshes) {
    for (size_t m = 0; m < meshes_.number_of_meshes(); ++m) {
      mesh_divergences_[m].apply(exec, meshes_.segment(divergences_.view(), m),
                                 meshes_.segment(fluxes_.view(), m),
                                 meshes_.segment(inverse_jacobian, m));
    }
  } else {
    divergence_.apply(exec, divergences_.view(), fluxes_.view(),
                      inverse_jacobian);
  }
  const auto dt_view = dt.view();
  const auto& divergences = divergences_at_points.view();
  const size_t number_of_flux_components = fluxes.extent(1);
  Kokkos::parallel_for(
      "GhValenciaDivClean::VolumeTermsOnDevice::flux_divergence",
      Kokkos::RangePolicy<>(exec, 0, points * elements),
      KOKKOS_LAMBDA(const size_t k) {
        const size_t i = k % points;
        const size_t e = k / points;
        if (in_atmosphere(e)) {
          for (size_t c = 0; c < number_of_grmhd_variables; ++c) {
            dt_view(i, number_of_gh_variables + c, e) = 0.0;
          }
          for (size_t c = 0; c < number_of_flux_components; ++c) {
            fluxes(i, c, e) = 0.0;
          }
        } else {
          for (size_t c = 0; c < number_of_grmhd_variables; ++c) {
            dt_view(i, number_of_gh_variables + c, e) -= divergences(i, c, e);
          }
        }
      });

  // 10. The stress energy of the fluid in d_t Pi
  subcell::add_stress_energy_to_dt_pi_on_device(
      exec, get<::Tags::PatchView<::Tags::dt<pi_tag>>>(dt),
      get<::Tags::PatchView<hydro::Tags::RestMassDensity<DataVector>>>(prims),
      get<::Tags::PatchView<hydro::Tags::SpecificInternalEnergy<DataVector>>>(
          prims),
      get<::Tags::PatchView<hydro::Tags::Pressure<DataVector>>>(prims),
      get<::Tags::PatchView<hydro::Tags::LorentzFactor<DataVector>>>(prims),
      get<::Tags::PatchView<hydro::Tags::SpatialVelocity<DataVector, dim>>>(
          prims),
      get<::Tags::PatchView<hydro::Tags::MagneticField<DataVector, dim>>>(
          prims),
      spacetime_metric, lapse, shift, in_atmosphere_);
}
}  // namespace grmhd::GhValenciaDivClean
#endif  // SPECTRE_KOKKOS
