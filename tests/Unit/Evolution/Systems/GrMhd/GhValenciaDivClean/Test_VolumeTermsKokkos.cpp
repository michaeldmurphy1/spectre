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

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/SliceVariables.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/IndexToSliceAt.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/NormalCovectorAndMagnitude.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/PackageDataImpl.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/VolumeTermsImpl.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/VolumeTermsImpl.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Gauges.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Harmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryCorrections/ProductOfCorrections.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/System.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/TimeDerivativeTerms.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/VolumeTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Evolution/Systems/RadiationTransport/NoNeutrinos/System.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "Evolution/VariableFixing/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFlux.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/ProjectToBoundary.hpp"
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
PatchVariables<Tags> to_device_batch(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Variables<HostTags>>& host_vars) {
  ElementMajorPatchVariables<Tags, Kokkos::HostSpace> host_batch{
      host_vars.front().number_of_grid_points(), host_vars.size()};
  for (size_t e = 0; e < host_vars.size(); ++e) {
    Variables<Tags> element{};
    set_data_ref_to_element(make_not_null(&element), host_batch, e);
    element.assign_subset(host_vars[e]);
  }
  PatchVariables<Tags> result{exec, host_batch.number_of_grid_points(),
                              host_batch.number_of_elements()};
  deep_copy(exec, make_not_null(&result), host_batch);
  exec.fence();
  return result;
}

// The variables of element `e` of a device batch, in a copy that owns its data
template <typename Tags>
Variables<Tags> element_on_host(const Kokkos::DefaultExecutionSpace& exec,
                                const PatchVariables<Tags>& batch,
                                const size_t e) {
  ElementMajorPatchVariables<Tags, Kokkos::HostSpace> host_batch{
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

// Compare all tensors of host `Variables` relative to the largest value of
// each tensor
template <typename Tags, typename ExpectedTags>
void check_variables(const Variables<Tags>& result,
                     const Variables<ExpectedTags>& expected,
                     const double epsilon = 1.0e-12) {
  static_assert(tmpl::size<Tags>::value == tmpl::size<ExpectedTags>::value);
  tmpl::for_each<tmpl::make_sequence<tmpl::size_t<0>, tmpl::size<Tags>::value>>(
      [&]<typename Index>(tmpl::type_<Index> /*meta*/) {
        using Tag = tmpl::at<Tags, Index>;
        using ExpectedTag = tmpl::at<ExpectedTags, Index>;
        CAPTURE(pretty_type::short_name<ExpectedTag>());
        const auto& expected_tensor = get<ExpectedTag>(expected);
        double scale = 0.0;
        for (const auto& component : expected_tensor) {
          scale = std::max(scale, max(abs(component)));
        }
        CAPTURE(scale);
        const Approx custom_approx =
            Approx::custom().epsilon(epsilon).scale(std::max(scale, 1.0e-300));
        const auto& result_tensor = get<Tag>(result);
        for (size_t c = 0; c < result_tensor.size(); ++c) {
          CHECK_ITERABLE_CUSTOM_APPROX(result_tensor[c], expected_tensor[c],
                                       custom_approx);
        }
      });
}

// The host DG volume terms of one element
struct HostVolumeTerms {
  Variables<dt_tags> dt_vars;
  Variables<flux_tags> fluxes;
  Variables<typename TimeDerivativeTerms::temporary_tags> temporaries;
};

HostVolumeTerms host_volume_terms(
    const Mesh<3>& mesh, const Variables<evolved_tags>& evolved,
    const Variables<prim_tags>& prims, const tnsr::I<DataVector, 3>& coords,
    const InverseJacobianType& inverse_jacobian,
    const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity,
    const std::optional<Scalar<DataVector>>& div_mesh_velocity,
    const std::array<std::unique_ptr<DampingFunction>, 3>& damping_functions,
    const double constraint_damping_parameter,
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
    const gh::gauges::GaugeCondition& gauge_condition) {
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

  using argument_tags = typename TimeDerivativeTerms::argument_tags;
  HostVolumeTerms result{
      .dt_vars = Variables<dt_tags>{number_of_points},
      .fluxes = Variables<flux_tags>{number_of_points},
      .temporaries = Variables<typename TimeDerivativeTerms::temporary_tags>{
          number_of_points}};
  Variables<deriv_tags> partial_derivs{number_of_points};
  auto& temporaries = result.temporaries;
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
          const bool moving_mesh,
          const gh::gauges::GaugeCondition& gauge_condition) {
  CAPTURE(moving_mesh);
  CAPTURE(gauge_condition.is_harmonic());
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
      domain::Tags::Coordinates<3, Frame::Grid>,
      domain::Tags::Coordinates<3, Frame::Inertial>, Device::MeshVelocity,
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
      get<domain::Tags::Coordinates<3, Frame::Inertial>>(element_geometry)
          .get(i) = coords.get(i);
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

  Device volume_terms{exec, 2, mesh,
                      gh::gauges::gauge_on_device(gauge_condition)};
  PatchVariables<subcell::dt_tags_on_device> dt_vars{exec, number_of_points, 2};
  std::optional<Device::Batch<Device::MeshVelocity>> device_mesh_velocity{};
  std::optional<Device::Batch<Device::DivMeshVelocity>>
      device_div_mesh_velocity{};
  if (moving_mesh) {
    device_mesh_velocity =
        get<::Tags::PatchView<Device::MeshVelocity>>(device_geometry);
    device_div_mesh_velocity =
        get<::Tags::PatchView<Device::DivMeshVelocity>>(device_geometry);
  }
  volume_terms.apply(
      exec, make_not_null(&dt_vars), device_evolved, device_prims,
      device_inverse_jacobian.view(),
      get<::Tags::PatchView<domain::Tags::Coordinates<3, Frame::Grid>>>(
          device_geometry),
      get<::Tags::PatchView<domain::Tags::Coordinates<3, Frame::Inertial>>>(
          device_geometry),
      device_mesh_velocity, device_div_mesh_velocity, gaussian_sums,
      constraint_damping_parameter,
      atmosphere_density_of_time_derivative(fix_to_atmosphere));
  const auto in_atmosphere = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, volume_terms.in_atmosphere());
  CHECK_FALSE(in_atmosphere(0));
  CHECK(in_atmosphere(1));

  std::vector<HostVolumeTerms> expected{};
  for (size_t e = 0; e < 2; ++e) {
    CAPTURE(e);
    expected.push_back(host_volume_terms(
        mesh, evolved[e], prims[e], coords, inverse_jacobian, mesh_velocity,
        div_mesh_velocity, damping_functions, constraint_damping_parameter,
        fix_to_atmosphere, gauge_condition));
    check_variables(element_on_host(exec, dt_vars, e), expected[e].dt_vars);
    check_variables(element_on_host(exec, volume_terms.fluxes(), e),
                    expected[e].fluxes);
  }

  // The packaged data and the boundary terms on the faces. The exterior data
  // of each element is the packaged data of the other on the same face.
  const ValenciaDivClean::BoundaryCorrections::Hll hll{1.0, 1.0e-7};
  const BoundaryCorrectionOnDevice correction{
      gh::BoundaryCorrections::UpwindPenalty<3>{}, hll};
  const auto equation_of_state =
      EquationsOfState::PolytropicFluid<true>{100.0, 2.0}.promote_to_3d_eos();
  using temporary_face_tags = tmpl::remove_duplicates<tmpl::push_back<
      typename BoundaryCorrectionOnDevice::dg_package_data_temporary_tags,
      gr::Tags::InverseSpatialMetric<DataVector, 3>>>;
  using primitive_face_tags =
      typename BoundaryCorrectionOnDevice::dg_package_data_primitive_tags;
  using projected_tags = tmpl::append<
      evolved_tags, flux_tags,
      typename BoundaryCorrectionOnDevice::dg_package_data_temporary_tags,
      primitive_face_tags>;
  using face_tags = tmpl::remove_duplicates<tmpl::append<
      evolved_tags, flux_tags, temporary_face_tags, primitive_face_tags,
      tmpl::list<
          evolution::dg::Actions::detail::NormalVector<3>,
          evolution::dg::Actions::detail::OneOverNormalVectorMagnitude>>>;
  // Both elements have the same mesh
  const evolution::dg::dg_patch::PatchMeshes meshes{
      std::vector<Mesh<3>>(2, mesh)};
  for (size_t d = 0; d < 3; ++d) {
    if (mesh.quadrature(d) != Spectral::Quadrature::GaussLobatto) {
      continue;
    }
    for (const Side side : {Side::Lower, Side::Upper}) {
      const Direction<3> direction{d, side};
      CAPTURE(direction);
      const size_t number_of_face_points =
          mesh.slice_away(d).number_of_grid_points();
      PatchVariables<packaged_data_tags> packaged{exec, number_of_face_points,
                                                  2};
      PatchVariables<face_normal_tags> normals{exec, number_of_face_points, 2};
      Kokkos::View<bool*> use_hydro_speeds_scratch{};
      package_data_on_faces_on_device(
          exec, make_not_null(&packaged), make_not_null(&normals),
          make_not_null(&use_hydro_speeds_scratch), meshes, direction,
          device_evolved, device_prims, volume_terms,
          device_inverse_jacobian.view(), device_mesh_velocity, hll,
          *equation_of_state);

      // The same on the host, as `internal_mortar_data`
      std::vector<Variables<packaged_data_tags>> host_packaged{};
      std::vector<Scalar<DataVector>> host_magnitudes{};
      for (size_t e = 0; e < 2; ++e) {
        CAPTURE(e);
        Variables<face_tags> fields{number_of_face_points};
        ::dg::project_tensors_to_boundary<evolved_tags>(
            make_not_null(&fields), evolved[e], mesh, direction);
        ::dg::project_tensors_to_boundary<flux_tags>(
            make_not_null(&fields), expected[e].fluxes, mesh, direction);
        ::dg::project_tensors_to_boundary<temporary_face_tags>(
            make_not_null(&fields), expected[e].temporaries, mesh, direction);
        ::dg::project_tensors_to_boundary<primitive_face_tags>(
            make_not_null(&fields), prims[e], mesh, direction);
        std::optional<tnsr::I<DataVector, 3>> face_mesh_velocity{};
        if (moving_mesh) {
          face_mesh_velocity =
              ::dg::project_tensor_to_boundary(*mesh_velocity, mesh, direction);
        }
        tnsr::i<DataVector, 3> unnormalized_covector{};
        for (size_t i = 0; i < 3; ++i) {
          unnormalized_covector.get(i) = inverse_jacobian.get(d, i);
        }
        auto covector = ::dg::project_tensor_to_boundary(unnormalized_covector,
                                                         mesh, direction);
        if (side == Side::Lower) {
          for (auto& component : covector) {
            component *= -1.0;
          }
        }
        Scalar<DataVector> magnitude{number_of_face_points};
        evolution::dg::Actions::detail::
            unit_normal_vector_and_covector_and_magnitude_impl<TheSystem>(
                make_not_null(&magnitude), make_not_null(&covector),
                make_not_null(&fields), covector);
        Variables<packaged_data_tags> element_packaged{number_of_face_points};
        evolution::dg::Actions::detail::dg_package_data<TheSystem>(
            make_not_null(&element_packaged), correction, fields, covector,
            face_mesh_velocity, projected_tags{}, *equation_of_state);

        const auto device_normals = element_on_host(exec, normals, e);
        CHECK_ITERABLE_APPROX(
            get<evolution::dg::Tags::MagnitudeOfNormal>(device_normals),
            magnitude);
        CHECK_ITERABLE_APPROX(
            get<evolution::dg::Tags::NormalCovector<3>>(device_normals),
            covector);
        check_variables(element_on_host(exec, packaged, e), element_packaged);
        host_packaged.push_back(std::move(element_packaged));
        host_magnitudes.push_back(std::move(magnitude));
      }

      // The boundary terms, lifted into zero time derivatives
      const std::vector<Variables<packaged_data_tags>> swapped{
          host_packaged[1], host_packaged[0]};
      const auto exterior = to_device_batch<packaged_data_tags>(exec, swapped);
      PatchVariables<subcell::evolved_tags_on_device> corrections{
          exec, number_of_face_points, 2};
      boundary_terms_on_device(exec, make_not_null(&corrections), packaged,
                               exterior);
      PatchVariables<subcell::dt_tags_on_device> lifted{exec, number_of_points,
                                                        2};
      Kokkos::deep_copy(exec, lifted.view(), 0.0);
      ::dg::lift_flux_on_device(
          exec, lifted.view(), 0, mesh, direction, corrections.view(),
          get(get<::Tags::PatchView<evolution::dg::Tags::MagnitudeOfNormal>>(
              normals)));
      for (size_t e = 0; e < 2; ++e) {
        CAPTURE(e);
        Variables<evolved_tags> host_corrections{number_of_face_points};
        [&]<typename... EvolvedTags, typename... PackagedTags>(
            tmpl::list<EvolvedTags...> /*meta*/,
            tmpl::list<PackagedTags...> /*meta*/) {
          correction.dg_boundary_terms(
              make_not_null(&get<EvolvedTags>(host_corrections))...,
              get<PackagedTags>(host_packaged[e])...,
              get<PackagedTags>(host_packaged[1 - e])...,
              ::dg::Formulation::StrongInertial);
        }(evolved_tags{}, packaged_data_tags{});
        ::dg::lift_flux(make_not_null(&host_corrections), mesh.extents(d),
                        host_magnitudes[e], mesh.basis(d));
        Variables<evolved_tags> host_lifted{number_of_points, 0.0};
        add_slice_to_data(make_not_null(&host_lifted), host_corrections,
                          mesh.extents(), d,
                          index_to_slice_at(mesh.extents(), direction));
        check_variables(element_on_host(exec, lifted, e), host_lifted);
      }
    }
  }
}
}  // namespace

// [[TimeOut, 20]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.GrMhd.GhValenciaDivClean.VolumeTerms.Kokkos",
    "[Unit][Evolution][Kokkos]") {
  MAKE_GENERATOR(generator);
  const gh::gauges::Harmonic harmonic{};
  const gh::gauges::DampedHarmonic damped_harmonic{
      5.0, {{1.0, 0.5, 1.5}}, {{2, 3, 4}}};
  for (const bool moving_mesh : {false, true}) {
    for (const gh::gauges::GaugeCondition* gauge_condition :
         {static_cast<const gh::gauges::GaugeCondition*>(&harmonic),
          static_cast<const gh::gauges::GaugeCondition*>(&damped_harmonic)}) {
      test(make_not_null(&generator),
           Mesh<3>{{4, 5, 6},
                   Spectral::Basis::Legendre,
                   Spectral::Quadrature::GaussLobatto},
           moving_mesh, *gauge_condition);
      test(
          make_not_null(&generator),
          Mesh<3>{
              {{3, 5, 9}},
              {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
                Spectral::Basis::SphericalHarmonic}},
              {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
                Spectral::Quadrature::Equiangular}}},
          moving_mesh, *gauge_condition);
    }
  }
}
}  // namespace grmhd::GhValenciaDivClean
