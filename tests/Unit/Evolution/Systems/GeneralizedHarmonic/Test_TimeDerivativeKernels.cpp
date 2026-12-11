// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <optional>
#include <random>
#include <utility>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Gauges.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Harmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivative.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKernels.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Factory.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ConstraintDampingTags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/StdArrayHelpers.hpp"
#include "Utilities/TMPL.hpp"

namespace {
constexpr size_t dim = 3;
namespace kernels = gh::time_derivative_kernels;
using Host = gh::TimeDerivative<gh::Solutions::all_solutions<dim>, dim>;

using spacetime_metric_tag = gr::Tags::SpacetimeMetric<DataVector, dim>;
using pi_tag = gh::Tags::Pi<DataVector, dim>;
using phi_tag = gh::Tags::Phi<DataVector, dim>;
template <typename Tag>
using deriv = ::Tags::deriv<Tag, tmpl::size_t<dim>, Frame::Inertial>;
struct MeshVelocity : db::SimpleTag {
  using type = tnsr::I<DataVector, dim, Frame::Inertial>;
};

using return_tags = tmpl::list<::Tags::dt<spacetime_metric_tag>,
                               ::Tags::dt<pi_tag>, ::Tags::dt<phi_tag>>;
using argument_tags =
    tmpl::list<deriv<spacetime_metric_tag>, deriv<pi_tag>, deriv<phi_tag>,
               spacetime_metric_tag, pi_tag, phi_tag,
               gh::Tags::ConstraintGamma0, gh::Tags::ConstraintGamma1,
               gh::Tags::ConstraintGamma2, MeshVelocity,
               domain::Tags::Coordinates<dim, Frame::Inertial>>;

// Random arguments with a spacetime metric close to Minkowski, so that the
// lapse is real
Variables<argument_tags> make_arguments(
    const gsl::not_null<std::mt19937*> generator, const size_t num_points) {
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  Variables<argument_tags> args{num_points};
  fill_with_random_values(make_not_null(&args), generator,
                          make_not_null(&distribution));
  auto& spacetime_metric = get<spacetime_metric_tag>(args);
  for (size_t a = 0; a < dim + 1; ++a) {
    for (size_t b = a; b < dim + 1; ++b) {
      spacetime_metric.get(a, b) *= 0.1;
    }
    spacetime_metric.get(a, a) += a == 0 ? -1.0 : 1.0;
  }
  for (auto* gamma : {&get(get<gh::Tags::ConstraintGamma0>(args)),
                      &get(get<gh::Tags::ConstraintGamma1>(args)),
                      &get(get<gh::Tags::ConstraintGamma2>(args))}) {
    *gamma = abs(*gamma);
  }
  return args;
}

// `gh::TimeDerivative`, with the advection term that the evolution loop adds
// for a moving mesh, and its temporaries in `temps`
Variables<return_tags> apply_time_derivative(
    const gsl::not_null<Variables<Host::temporary_tags>*> temps,
    const Variables<argument_tags>& args, const bool moving_mesh,
    const gh::gauges::GaugeCondition& gauge_condition) {
  const size_t num_points = args.number_of_grid_points();
  Variables<return_tags> result{num_points};
  temps->initialize(num_points);
  const Mesh<dim> mesh{2, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
  const InverseJacobian<DataVector, dim, Frame::ElementLogical, Frame::Inertial>
      inverse_jacobian{num_points, 0.0};
  [&]<typename... TempTags>(tmpl::list<TempTags...> /*meta*/) {
    Host::apply(
        make_not_null(&get<::Tags::dt<spacetime_metric_tag>>(result)),
        make_not_null(&get<::Tags::dt<pi_tag>>(result)),
        make_not_null(&get<::Tags::dt<phi_tag>>(result)),
        make_not_null(&get<TempTags>(*temps))...,
        get<deriv<spacetime_metric_tag>>(args), get<deriv<pi_tag>>(args),
        get<deriv<phi_tag>>(args), get<spacetime_metric_tag>(args),
        get<pi_tag>(args), get<phi_tag>(args),
        get<gh::Tags::ConstraintGamma0>(args),
        get<gh::Tags::ConstraintGamma1>(args),
        get<gh::Tags::ConstraintGamma2>(args), gauge_condition, mesh, 0.0,
        get<domain::Tags::Coordinates<dim, Frame::Inertial>>(args),
        inverse_jacobian,
        moving_mesh ? std::optional{get<MeshVelocity>(args)} : std::nullopt);
  }(Host::temporary_tags{});
  if (moving_mesh) {
    const auto& mesh_velocity = get<MeshVelocity>(args);
    tmpl::for_each<return_tags>([&](auto dt_tag_v) {
      using DtTag = tmpl::type_from<decltype(dt_tag_v)>;
      auto& dt_var = get<DtTag>(result);
      const auto& d_var = get<deriv<typename DtTag::tag>>(args);
      for (size_t i = 0; i < dt_var.size(); ++i) {
        const auto tensor_index = dt_var.get_tensor_index(i);
        for (size_t j = 0; j < dim; ++j) {
          dt_var[i] +=
              mesh_velocity.get(j) * d_var.get(prepend(tensor_index, j));
        }
      }
    });
  }
  return result;
}

// The kernels with `DataVector`s, with the gauge source function and its
// derivative from `gh::TimeDerivative` (in `time_derivative_temps`) for gauges
// other than the harmonic gauge
template <typename MeshVelocityArgument>
Variables<return_tags> apply_kernels(
    const Variables<argument_tags>& args,
    const MeshVelocityArgument& mesh_velocity,
    const std::optional<Variables<Host::temporary_tags>>&
        time_derivative_temps) {
  using DataType = DataVector;
  const size_t num_points = args.number_of_grid_points();
  Variables<return_tags> result{num_points};
  kernels::Temporaries<DataType> temps{num_points};
  auto& lapse = get<kernels::Tags::Lapse<DataType>>(temps);
  auto& shift = get<kernels::Tags::Shift<DataType>>(temps);
  auto& inverse_spatial_metric =
      get<kernels::Tags::InverseSpatialMetric<DataType>>(temps);
  auto& christoffel_contraction =
      get<kernels::Tags::ChristoffelContraction<DataType>>(temps);
  auto& gauge_constraint = get<kernels::Tags::GaugeConstraint<DataType>>(temps);
  const auto& pi = get<pi_tag>(args);
  const auto& phi = get<phi_tag>(args);
  kernels::metric_kernel<DataType>(
      make_not_null(&temps),
      make_not_null(&get<::Tags::dt<spacetime_metric_tag>>(result)),
      kernels::InTemporaries{}, kernels::InTemporaries{},
      kernels::InTemporaries{}, make_not_null(&christoffel_contraction),
      make_not_null(&gauge_constraint), get<spacetime_metric_tag>(args), pi,
      phi, get<deriv<spacetime_metric_tag>>(args),
      get<gh::Tags::ConstraintGamma1>(args), mesh_velocity);
  const auto dt_pi = [&](const auto& gauge_dt_pi_term) {
    kernels::dt_pi_kernel<DataType>(
        make_not_null(&temps), make_not_null(&get<::Tags::dt<pi_tag>>(result)),
        get<spacetime_metric_tag>(args), pi, phi,
        get<deriv<spacetime_metric_tag>>(args), get<deriv<pi_tag>>(args),
        get<deriv<phi_tag>>(args), get<gh::Tags::ConstraintGamma0>(args),
        get<gh::Tags::ConstraintGamma1>(args),
        get<gh::Tags::ConstraintGamma2>(args), lapse, shift,
        inverse_spatial_metric, christoffel_contraction, gauge_constraint,
        mesh_velocity, gauge_dt_pi_term);
  };
  if (time_derivative_temps.has_value()) {
    tnsr::aa<DataVector, dim> gauge_dt_pi_term{num_points};
    kernels::gauge_kernel<DataType>(
        make_not_null(&temps), make_not_null(&gauge_constraint),
        make_not_null(&gauge_dt_pi_term),
        get<gh::Tags::GaugeH<DataVector, dim>>(*time_derivative_temps),
        get<gh::Tags::SpacetimeDerivGaugeH<DataVector, dim>>(
            *time_derivative_temps),
        pi, phi, lapse, shift, inverse_spatial_metric);
    dt_pi(gauge_dt_pi_term);
  } else {
    dt_pi(kernels::Unused{});
  }
  kernels::dt_phi_kernel<DataType>(
      make_not_null(&temps), make_not_null(&get<::Tags::dt<phi_tag>>(result)),
      pi, phi, get<deriv<spacetime_metric_tag>>(args), get<deriv<pi_tag>>(args),
      get<deriv<phi_tag>>(args), get<gh::Tags::ConstraintGamma2>(args), lapse,
      shift, inverse_spatial_metric, mesh_velocity);
  return result;
}

// The kernels with `DataVector`s agree with `gh::TimeDerivative` with the
// `gauge_condition`
void test_same_as_time_derivative(
    const gsl::not_null<std::mt19937*> generator, const bool moving_mesh,
    const gh::gauges::GaugeCondition& gauge_condition) {
  CAPTURE(moving_mesh);
  CAPTURE(gauge_condition.is_harmonic());
  const auto args = make_arguments(generator, 20);
  Variables<Host::temporary_tags> time_derivative_temps{};
  const auto expected =
      apply_time_derivative(make_not_null(&time_derivative_temps), args,
                            moving_mesh, gauge_condition);
  const auto gauge = gauge_condition.is_harmonic()
                         ? std::nullopt
                         : std::optional{std::move(time_derivative_temps)};
  const auto result = moving_mesh
                          ? apply_kernels(args, get<MeshVelocity>(args), gauge)
                          : apply_kernels(args, kernels::Unused{}, gauge);
  // The tensor expressions sum the terms in a different order
  const Approx custom_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(result, expected, custom_approx);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Systems.Gh.TimeDerivativeKernels",
                  "[Unit][Evolution]") {
  MAKE_GENERATOR(generator);
  const gh::gauges::DampedHarmonic damped_harmonic{
      2.0, {{1.0, 0.5, 1.5}}, {{2, 3, 4}}};
  for (const bool moving_mesh : {false, true}) {
    test_same_as_time_derivative(make_not_null(&generator), moving_mesh,
                                 gh::gauges::Harmonic{});
    test_same_as_time_derivative(make_not_null(&generator), moving_mesh,
                                 damped_harmonic);
  }
}
