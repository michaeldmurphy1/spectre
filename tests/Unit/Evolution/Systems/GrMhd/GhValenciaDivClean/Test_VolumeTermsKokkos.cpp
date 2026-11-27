// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/VolumeTermsImpl.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/VolumeTermsImpl.tpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Gauges.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Harmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/System.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/TimeDerivativeTerms.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Evolution/Systems/RadiationTransport/NoNeutrinos/System.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "Evolution/VariableFixing/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/WrappedGr.hpp"
#include "PointwiseFunctions/AnalyticSolutions/RelativisticEuler/TovStar.hpp"
#include "PointwiseFunctions/ConstraintDamping/DampingFunction.hpp"
#include "PointwiseFunctions/ConstraintDamping/GaussianPlusConstant.hpp"
#include "PointwiseFunctions/ConstraintDamping/GaussianSum.hpp"
#include "PointwiseFunctions/GeneralRelativity/DetAndInverseSpatialMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/PolytropicFluid.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/TMPL.hpp"
#include "Utilities/TypeTraits/IsA.hpp"

namespace grmhd::GhValenciaDivClean {
namespace {
using TheSystem =
    GhValenciaDivClean::System<RadiationTransport::NoNeutrinos::System>;
using prim_tags = typename TheSystem::primitive_variables_tag::tags_list;
using evolved_tags = typename TheSystem::variables_tag::tags_list;
using gh_tags = typename TheSystem::gh_system::variables_tag::tags_list;
using dt_tags = db::wrap_tags_in<::Tags::dt, evolved_tags>;
using flux_tags =
    db::wrap_tags_in<::Tags::Flux, typename TheSystem::flux_variables,
                     tmpl::size_t<3>, Frame::Inertial>;
using deriv_tags =
    db::wrap_tags_in<::Tags::deriv, typename TheSystem::gradient_variables,
                     tmpl::size_t<3>, Frame::Inertial>;
using InverseJacobianType =
    InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>;
using DampingFunction = ConstraintDamping::DampingFunction<3, Frame::Grid>;
using Device = VolumeTermsOnDevice;

// The host variables of each element in a device batch
template <typename Tags, typename HostTags>
BatchedVariables<Tags> to_device_batch(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Variables<HostTags>>& host_vars) {
  BatchedVariables<Tags, Kokkos::HostSpace> host_batch{
      host_vars.front().number_of_grid_points(), host_vars.size()};
  for (size_t e = 0; e < host_vars.size(); ++e) {
    Variables<Tags> element{};
    set_data_ref_to_element(make_not_null(&element), host_batch, e);
    element.assign_subset(host_vars[e]);
  }
  BatchedVariables<Tags> result{exec, host_batch.number_of_grid_points(),
                                host_batch.number_of_elements()};
  deep_copy(exec, make_not_null(&result), host_batch);
  exec.fence();
  return result;
}

// The variables of element `e` of a device batch, in a copy that owns its data
template <typename Tags>
Variables<Tags> element_on_host(const Kokkos::DefaultExecutionSpace& exec,
                                const BatchedVariables<Tags>& batch,
                                const size_t e) {
  BatchedVariables<Tags, Kokkos::HostSpace> host_batch{
      batch.number_of_grid_points(), batch.number_of_elements()};
  deep_copy(exec, make_not_null(&host_batch), batch);
  exec.fence();
  Variables<Tags> element{};
  set_data_ref_to_element(make_not_null(&element), host_batch, e);
  Variables<Tags> result = element;
  return result;
}

// The primitive and GH variables of the TOV star at the `coords`, with random
// perturbations so that all terms contribute, and the rest mass density
// multiplied by `density_factor`
std::pair<Variables<prim_tags>, Variables<gh_tags>> perturbed_variables(
    const gsl::not_null<std::mt19937*> generator,
    const gh::Solutions::WrappedGr<RelativisticEuler::Solutions::TovStar>& soln,
    const tnsr::I<DataVector, 3>& coords, const double density_factor) {
  const size_t number_of_points = get<0>(coords).size();
  Variables<prim_tags> prims{number_of_points};
  prims.assign_subset(soln.variables(coords, 0.0, prim_tags{}));
  Variables<gh_tags> gh_vars{number_of_points};
  gh_vars.assign_subset(soln.variables(coords, 0.0, gh_tags{}));
  std::uniform_real_distribution<> unit(-1.0, 1.0);
  const auto random = [&generator, &unit, number_of_points]() {
    return make_with_random_values<DataVector>(generator, make_not_null(&unit),
                                               DataVector{number_of_points});
  };
  get(get<hydro::Tags::RestMassDensity<DataVector>>(prims)) *=
      density_factor * (1.0 + 0.05 * random());
  get(get<hydro::Tags::ElectronFraction<DataVector>>(prims)) =
      0.15 + 0.05 * random();
  get(get<hydro::Tags::DivergenceCleaningField<DataVector>>(prims)) =
      1.0e-3 * random();
  auto& velocity = get<hydro::Tags::SpatialVelocity<DataVector, 3>>(prims);
  auto& magnetic_field = get<hydro::Tags::MagneticField<DataVector, 3>>(prims);
  for (size_t i = 0; i < 3; ++i) {
    velocity.get(i) = 0.05 * random();
    magnetic_field.get(i) = 1.0e-3 * random();
  }
  for (auto& component :
       get<gr::Tags::SpacetimeMetric<DataVector, 3>>(gh_vars)) {
    component += 1.0e-4 * random();
  }
  for (auto& component : get<gh::Tags::Pi<DataVector, 3>>(gh_vars)) {
    component += 1.0e-3 * random();
  }
  for (auto& component : get<gh::Tags::Phi<DataVector, 3>>(gh_vars)) {
    component += 1.0e-3 * random();
  }
  const auto spatial_metric = gr::spatial_metric(
      get<gr::Tags::SpacetimeMetric<DataVector, 3>>(gh_vars));
  DataVector v_squared{number_of_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      v_squared += spatial_metric.get(i, j) * velocity.get(i) * velocity.get(j);
    }
  }
  get(get<hydro::Tags::LorentzFactor<DataVector>>(prims)) =
      1.0 / sqrt(1.0 - v_squared);
  return {std::move(prims), std::move(gh_vars)};
}

// The evolved variables from the GH and primitive variables
Variables<evolved_tags> evolved_variables(const Variables<prim_tags>& prims,
                                          const Variables<gh_tags>& gh_vars) {
  Variables<evolved_tags> result{prims.number_of_grid_points()};
  result.assign_subset(gh_vars);
  const auto spatial_metric = gr::spatial_metric(
      get<gr::Tags::SpacetimeMetric<DataVector, 3>>(gh_vars));
  const auto sqrt_det_spatial_metric =
      Scalar<DataVector>{sqrt(get(determinant(spatial_metric)))};
  ValenciaDivClean::ConservativeFromPrimitive::apply(
      make_not_null(&get<ValenciaDivClean::Tags::TildeD>(result)),
      make_not_null(&get<ValenciaDivClean::Tags::TildeYe>(result)),
      make_not_null(&get<ValenciaDivClean::Tags::TildeTau>(result)),
      make_not_null(&get<ValenciaDivClean::Tags::TildeS<>>(result)),
      make_not_null(&get<ValenciaDivClean::Tags::TildeB<>>(result)),
      make_not_null(&get<ValenciaDivClean::Tags::TildePhi>(result)),
      get<hydro::Tags::RestMassDensity<DataVector>>(prims),
      get<hydro::Tags::ElectronFraction<DataVector>>(prims),
      get<hydro::Tags::SpecificInternalEnergy<DataVector>>(prims),
      get<hydro::Tags::Pressure<DataVector>>(prims),
      get<hydro::Tags::SpatialVelocity<DataVector, 3>>(prims),
      get<hydro::Tags::LorentzFactor<DataVector>>(prims),
      get<hydro::Tags::MagneticField<DataVector, 3>>(prims),
      sqrt_det_spatial_metric, spatial_metric,
      get<hydro::Tags::DivergenceCleaningField<DataVector>>(prims));
  return result;
}

// The host DG volume terms of one element
struct HostVolumeTerms {
  Variables<dt_tags> dt_vars;
  Variables<flux_tags> fluxes;
};

HostVolumeTerms host_volume_terms(
    const Mesh<3>& mesh, const Variables<evolved_tags>& evolved,
    const Variables<prim_tags>& prims, const tnsr::I<DataVector, 3>& coords,
    const InverseJacobianType& inverse_jacobian,
    const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity,
    const std::optional<Scalar<DataVector>>& div_mesh_velocity,
    const std::array<std::unique_ptr<DampingFunction>, 3>& damping_functions,
    const double constraint_damping_parameter,
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere) {
  const size_t number_of_points = mesh.number_of_grid_points();
  const double time = 0.0;
  const domain::FunctionsOfTimeMap functions_of_time{};
  // The grid and inertial frames agree in the test
  tnsr::I<DataVector, 3, Frame::Grid> grid_coords{};
  for (size_t i = 0; i < 3; ++i) {
    grid_coords.get(i) = coords.get(i);
  }
  std::array<Scalar<DataVector>, 3> gammas{};
  for (size_t i = 0; i < 3; ++i) {
    (*gsl::at(damping_functions, i))(make_not_null(&gsl::at(gammas, i)),
                                     grid_coords, time, functions_of_time);
  }
  const gh::gauges::Harmonic gauge_condition{};

  using argument_tags = typename TimeDerivativeTerms::argument_tags;
  HostVolumeTerms result{Variables<dt_tags>{number_of_points},
                         Variables<flux_tags>{number_of_points}};
  Variables<deriv_tags> partial_derivs{number_of_points};
  Variables<typename TimeDerivativeTerms::temporary_tags> temporaries{
      number_of_points};
  Variables<db::wrap_tags_in<::Tags::div, flux_tags>> div_fluxes{
      number_of_points};
  const auto argument =
      [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) -> const auto& {
    if constexpr (tmpl::list_contains_v<evolved_tags, Tag>) {
      return get<Tag>(evolved);
    } else if constexpr (tmpl::list_contains_v<prim_tags, Tag>) {
      return get<Tag>(prims);
    } else if constexpr (std::is_same_v<Tag, gh::Tags::ConstraintGamma0>) {
      return gammas[0];
    } else if constexpr (std::is_same_v<Tag, gh::Tags::ConstraintGamma1>) {
      return gammas[1];
    } else if constexpr (std::is_same_v<Tag, gh::Tags::ConstraintGamma2>) {
      return gammas[2];
    } else if constexpr (std::is_same_v<Tag,
                                        gh::gauges::Tags::GaugeCondition>) {
      return static_cast<const gh::gauges::GaugeCondition&>(gauge_condition);
    } else if constexpr (std::is_same_v<Tag, domain::Tags::Mesh<3>>) {
      return mesh;
    } else if constexpr (std::is_same_v<Tag, ::Tags::Time>) {
      return time;
    } else if constexpr (std::is_same_v<Tag, domain::Tags::Coordinates<
                                                 3, Frame::Inertial>>) {
      return coords;
    } else if constexpr (std::is_same_v<Tag, domain::Tags::InverseJacobian<
                                                 3, Frame::ElementLogical,
                                                 Frame::Inertial>>) {
      return inverse_jacobian;
    } else if constexpr (std::is_same_v<Tag, domain::Tags::MeshVelocity<
                                                 3, Frame::Inertial>>) {
      return mesh_velocity;
    } else if constexpr (std::is_same_v<Tag, ValenciaDivClean::Tags::
                                                 ConstraintDampingParameter>) {
      return constraint_damping_parameter;
    } else {
      static_assert(
          std::is_same_v<
              Tag, ::Tags::VariableFixer<VariableFixing::FixToAtmosphere<3>>>,
          "Unexpected argument");
      return fix_to_atmosphere;
    }
  };
  [&]<typename... ArgumentTags>(tmpl::list<ArgumentTags...> /*meta*/) {
    evolution::dg::Actions::detail::volume_terms<TimeDerivativeTerms>(
        make_not_null(&result.dt_vars), make_not_null(&result.fluxes),
        make_not_null(&partial_derivs), make_not_null(&temporaries),
        make_not_null(&div_fluxes), evolved, ::dg::Formulation::StrongInertial,
        mesh, coords, inverse_jacobian, nullptr, mesh_velocity,
        div_mesh_velocity, argument(tmpl::type_<ArgumentTags>{})...);
  }(argument_tags{});
  return result;
}

// The device volume terms of two elements of the `mesh`, one in the star and
// one in the atmosphere, are those of the host
void test(const gsl::not_null<std::mt19937*> generator, const Mesh<3>& mesh,
          const bool moving_mesh) {
  CAPTURE(mesh);
  CAPTURE(moving_mesh);
  const size_t number_of_points = mesh.number_of_grid_points();
  const gh::Solutions::WrappedGr<RelativisticEuler::Solutions::TovStar> soln{
      1.28e-3,
      std::make_unique<EquationsOfState::PolytropicFluid<true>>(100.0, 2.0),
      RelativisticEuler::Solutions::TovCoordinates::Schwarzschild};
  // Points inside the star, from the logical coordinates (spherical ones for
  // spherical shells)
  const auto logical_coords = logical_coordinates(mesh);
  tnsr::I<DataVector, 3> coords{number_of_points};
  if (mesh.basis(1) == Spectral::Basis::SphericalHarmonic) {
    const DataVector radius = 3.0 + 0.5 * get<0>(logical_coords);
    get<0>(coords) =
        radius * sin(get<1>(logical_coords)) * cos(get<2>(logical_coords));
    get<1>(coords) =
        radius * sin(get<1>(logical_coords)) * sin(get<2>(logical_coords));
    get<2>(coords) = radius * cos(get<1>(logical_coords));
  } else {
    for (size_t i = 0; i < 3; ++i) {
      coords.get(i) =
          0.5 * logical_coords.get(i) + 1.0 - 0.5 * static_cast<double>(i);
    }
  }
  // An inverse Jacobian with all components, the same on the host and the
  // device
  std::uniform_real_distribution<> unit(-1.0, 1.0);
  auto inverse_jacobian = make_with_random_values<InverseJacobianType>(
      generator, make_not_null(&unit), DataVector{number_of_points});
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      inverse_jacobian.get(i, j) *= 0.1;
    }
    inverse_jacobian.get(i, i) += 2.0;
  }
  std::optional<tnsr::I<DataVector, 3>> mesh_velocity{};
  std::optional<Scalar<DataVector>> div_mesh_velocity{};
  if (moving_mesh) {
    mesh_velocity = tnsr::I<DataVector, 3>{number_of_points};
    for (size_t i = 0; i < 3; ++i) {
      mesh_velocity->get(i) = 0.5 * coords.get(i);
    }
    div_mesh_velocity = Scalar<DataVector>{1.5 + 0.2 * get<0>(coords)};
  }

  const auto damping_function = [](const double constant,
                                   const double amplitude, const double width) {
    return std::unique_ptr<DampingFunction>(
        std::make_unique<
            ConstraintDamping::GaussianPlusConstant<3, Frame::Grid>>(
            constant, amplitude, width, std::array{0.0, 0.0, 0.0}));
  };
  const std::array<std::unique_ptr<DampingFunction>, 3> damping_functions{
      damping_function(0.01, 0.09 / 1.4, 5.5 * 1.4),
      damping_function(-0.999, 0.999, 100.0),
      damping_function(0.01, 1.35 / 1.4, 5.5 * 1.4)};
  const double constraint_damping_parameter = 1.0;
  // High enough that the stress energy of the fluid in the atmosphere would
  // change d_t Pi noticeably
  const VariableFixing::FixToAtmosphere<3> fix_to_atmosphere{
      1.0e-6, 1.1e-6, std::nullopt, std::nullopt};

  // The star and the atmosphere
  std::vector<Variables<evolved_tags>> evolved{};
  std::vector<Variables<prim_tags>> prims{};
  for (const double density_factor : {1.0, 1.0e-5}) {
    const auto [element_prims, element_gh_vars] =
        perturbed_variables(generator, soln, coords, density_factor);
    evolved.push_back(evolved_variables(element_prims, element_gh_vars));
    prims.push_back(element_prims);
  }

  // The same on the device
  const Kokkos::DefaultExecutionSpace exec{};
  const auto device_evolved =
      to_device_batch<subcell::evolved_tags_on_device>(exec, evolved);
  const auto device_prims =
      to_device_batch<hydro::grmhd_tags<DataVector>>(exec, prims);
  using geometry_tags = tmpl::list<
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>,
      domain::Tags::Coordinates<3, Frame::Grid>, Device::MeshVelocity,
      Device::DivMeshVelocity>;
  std::vector<Variables<geometry_tags>> geometry(
      2, Variables<geometry_tags>{number_of_points, 0.0});
  for (auto& element_geometry : geometry) {
    get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                      Frame::Inertial>>(element_geometry) =
        inverse_jacobian;
    for (size_t i = 0; i < 3; ++i) {
      get<domain::Tags::Coordinates<3, Frame::Grid>>(element_geometry).get(i) =
          coords.get(i);
    }
    if (moving_mesh) {
      get<Device::MeshVelocity>(element_geometry) = *mesh_velocity;
      get<Device::DivMeshVelocity>(element_geometry) = *div_mesh_velocity;
    }
  }
  const auto device_geometry = to_device_batch<geometry_tags>(exec, geometry);
  const auto device_inverse_jacobian =
      to_device_batch<Device::inverse_jacobian_tags>(exec, geometry);
  const Kokkos::View<ConstraintDamping::GaussianSum<3>*> gaussian_sums{
      "gaussian sums", 3};
  const auto host_gaussian_sums = Kokkos::create_mirror_view(gaussian_sums);
  for (size_t i = 0; i < 3; ++i) {
    host_gaussian_sums(i) =
        gsl::at(damping_functions, i)->as_gaussian_sum(0.0, {});
  }
  Kokkos::deep_copy(exec, gaussian_sums, host_gaussian_sums);

  Device volume_terms{exec, 2, mesh};
  BatchedVariables<subcell::dt_tags_on_device> dt_vars{exec, number_of_points,
                                                       2};
  std::optional<Device::Batch<Device::MeshVelocity>> device_mesh_velocity{};
  std::optional<Device::Batch<Device::DivMeshVelocity>>
      device_div_mesh_velocity{};
  if (moving_mesh) {
    device_mesh_velocity =
        get<::Tags::BatchView<Device::MeshVelocity>>(device_geometry);
    device_div_mesh_velocity =
        get<::Tags::BatchView<Device::DivMeshVelocity>>(device_geometry);
  }
  volume_terms.apply(
      exec, make_not_null(&dt_vars), device_evolved, device_prims,
      device_inverse_jacobian,
      get<::Tags::BatchView<domain::Tags::Coordinates<3, Frame::Grid>>>(
          device_geometry),
      device_mesh_velocity, device_div_mesh_velocity, gaussian_sums,
      constraint_damping_parameter,
      atmosphere_density_of_time_derivative(fix_to_atmosphere));
  const auto in_atmosphere = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, volume_terms.in_atmosphere());
  CHECK_FALSE(in_atmosphere(0));
  CHECK(in_atmosphere(1));

  for (size_t e = 0; e < 2; ++e) {
    CAPTURE(e);
    const auto expected =
        host_volume_terms(mesh, evolved[e], prims[e], coords, inverse_jacobian,
                          mesh_velocity, div_mesh_velocity, damping_functions,
                          constraint_damping_parameter, fix_to_atmosphere);
    const auto dt_on_device = element_on_host(exec, dt_vars, e);
    const auto fluxes_on_device =
        element_on_host(exec, volume_terms.fluxes(), e);
    tmpl::for_each<evolved_tags>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
      CAPTURE(pretty_type::short_name<Tag>());
      const auto& expected_dt = get<::Tags::dt<Tag>>(expected.dt_vars);
      double scale = 0.0;
      for (const auto& component : expected_dt) {
        scale = std::max(scale, max(abs(component)));
      }
      CAPTURE(scale);
      const Approx custom_approx =
          Approx::custom().epsilon(1.0e-12).scale(std::max(scale, 1.0e-300));
      CHECK_ITERABLE_CUSTOM_APPROX(get<::Tags::dt<Tag>>(dt_on_device),
                                   expected_dt, custom_approx);
    });
    tmpl::for_each<flux_tags>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
      CAPTURE(pretty_type::short_name<Tag>());
      const auto& expected_flux = get<Tag>(expected.fluxes);
      double scale = 0.0;
      for (const auto& component : expected_flux) {
        scale = std::max(scale, max(abs(component)));
      }
      const Approx custom_approx =
          Approx::custom().epsilon(1.0e-12).scale(std::max(scale, 1.0e-300));
      CHECK_ITERABLE_CUSTOM_APPROX(get<Tag>(fluxes_on_device), expected_flux,
                                   custom_approx);
    });
  }
}
}  // namespace

// [[TimeOut, 20]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.GrMhd.GhValenciaDivClean.VolumeTerms.Kokkos",
    "[Unit][Evolution]") {
  MAKE_GENERATOR(generator);
  for (const bool moving_mesh : {false, true}) {
    test(make_not_null(&generator),
         Mesh<3>{{4, 5, 6},
                 Spectral::Basis::Legendre,
                 Spectral::Quadrature::GaussLobatto},
         moving_mesh);
    test(make_not_null(&generator),
         Mesh<3>{
             {{3, 5, 9}},
             {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
               Spectral::Basis::SphericalHarmonic}},
             {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
               Spectral::Quadrature::Equiangular}}},
         moving_mesh);
  }
}
}  // namespace grmhd::GhValenciaDivClean
