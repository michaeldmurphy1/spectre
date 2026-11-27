// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <tuple>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/System.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/Evolution/DiscontinuousGalerkin/BoundaryCorrections.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Gsl.hpp"

namespace {
// The tensor at the grid point `point`
template <typename T>
auto at_point(const T& tensor, const size_t point) {
  Tensor<double, typename T::symmetry, typename T::index_list> result{};
  for (size_t c = 0; c < tensor.size(); ++c) {
    result[c] = tensor[c][point];
  }
  return result;
}

// The packaged data and the boundary terms at each grid point (as device
// kernels compute them) are those of `DataVector`s, up to roundoff from fused
// multiply-adds
template <size_t Dim>
void test_pointwise(const gsl::not_null<std::mt19937*> gen,
                    const size_t num_pts) {
  using UpwindPenalty = gh::BoundaryCorrections::UpwindPenalty<Dim>;
  std::uniform_real_distribution<> dist(-1.0, 1.0);
  const auto random = [&]<typename T>(tmpl::type_<T> /*meta*/) {
    return make_with_random_values<T>(gen, make_not_null(&dist),
                                      DataVector{num_pts});
  };
  using aa = tnsr::aa<DataVector, Dim, Frame::Inertial>;
  using iaa = tnsr::iaa<DataVector, Dim, Frame::Inertial>;
  using a3 = tnsr::a<DataVector, 3, Frame::Inertial>;
  const auto spacetime_metric = random(tmpl::type_<aa>{});
  const auto pi = random(tmpl::type_<aa>{});
  const auto phi = random(tmpl::type_<iaa>{});
  const auto gamma1 = random(tmpl::type_<Scalar<DataVector>>{});
  const auto gamma2 = random(tmpl::type_<Scalar<DataVector>>{});
  const auto lapse = random(tmpl::type_<Scalar<DataVector>>{});
  const auto shift =
      random(tmpl::type_<tnsr::I<DataVector, Dim, Frame::Inertial>>{});
  const auto normal_covector =
      random(tmpl::type_<tnsr::i<DataVector, Dim, Frame::Inertial>>{});
  const auto normal_vector =
      random(tmpl::type_<tnsr::I<DataVector, Dim, Frame::Inertial>>{});
  const auto normal_dot_mesh_velocity =
      random(tmpl::type_<Scalar<DataVector>>{});

  for (const bool moving : {false, true}) {
    // Packaged data on both sides, from the DataVector version
    std::array<std::tuple<aa, iaa, aa, aa, iaa, iaa, aa, a3>, 2> packaged{};
    for (size_t side = 0; side < 2; ++side) {
      auto& [v_g, v_0, v_plus, v_minus, n_v_plus, n_v_minus, gamma2_v_g,
             speeds] = gsl::at(packaged, side);
      for (auto* tensor : {&v_g, &v_plus, &v_minus, &gamma2_v_g}) {
        *tensor = aa{num_pts};
      }
      for (auto* tensor : {&v_0, &n_v_plus, &n_v_minus}) {
        *tensor = iaa{num_pts};
      }
      speeds = a3{num_pts};
      const double sign = side == 0 ? 1.0 : -1.0;
      auto side_covector = normal_covector;
      auto side_vector = normal_vector;
      for (size_t i = 0; i < Dim; ++i) {
        side_covector.get(i) *= sign;
        side_vector.get(i) *= sign;
      }
      UpwindPenalty::dg_package_data_impl(
          make_not_null(&v_g), make_not_null(&v_0), make_not_null(&v_plus),
          make_not_null(&v_minus), make_not_null(&n_v_plus),
          make_not_null(&n_v_minus), make_not_null(&gamma2_v_g),
          make_not_null(&speeds), spacetime_metric, pi, phi, gamma1, gamma2,
          lapse, shift, side_covector, side_vector,
          moving ? &normal_dot_mesh_velocity : nullptr);

      for (size_t p = 0; p < num_pts; ++p) {
        auto v_g_p = at_point(v_g, p);
        auto v_0_p = at_point(v_0, p);
        auto v_plus_p = at_point(v_plus, p);
        auto v_minus_p = at_point(v_minus, p);
        auto n_v_plus_p = at_point(n_v_plus, p);
        auto n_v_minus_p = at_point(n_v_minus, p);
        auto gamma2_v_g_p = at_point(gamma2_v_g, p);
        auto speeds_p = at_point(speeds, p);
        const auto normal_dot_mesh_velocity_p =
            at_point(normal_dot_mesh_velocity, p);
        UpwindPenalty::dg_package_data_impl(
            make_not_null(&v_g_p), make_not_null(&v_0_p),
            make_not_null(&v_plus_p), make_not_null(&v_minus_p),
            make_not_null(&n_v_plus_p), make_not_null(&n_v_minus_p),
            make_not_null(&gamma2_v_g_p), make_not_null(&speeds_p),
            at_point(spacetime_metric, p), at_point(pi, p), at_point(phi, p),
            at_point(gamma1, p), at_point(gamma2, p), at_point(lapse, p),
            at_point(shift, p), at_point(side_covector, p),
            at_point(side_vector, p),
            moving ? &normal_dot_mesh_velocity_p : nullptr);
        CHECK_ITERABLE_APPROX(v_g_p, at_point(v_g, p));
        CHECK_ITERABLE_APPROX(v_0_p, at_point(v_0, p));
        CHECK_ITERABLE_APPROX(v_plus_p, at_point(v_plus, p));
        CHECK_ITERABLE_APPROX(v_minus_p, at_point(v_minus, p));
        CHECK_ITERABLE_APPROX(n_v_plus_p, at_point(n_v_plus, p));
        CHECK_ITERABLE_APPROX(n_v_minus_p, at_point(n_v_minus, p));
        CHECK_ITERABLE_APPROX(gamma2_v_g_p, at_point(gamma2_v_g, p));
        CHECK_ITERABLE_APPROX(speeds_p, at_point(speeds, p));
      }
    }

    const auto boundary_terms = [&packaged](auto... corrections) {
      std::apply(
          [&](const auto&... interior) {
            std::apply(
                [&](const auto&... exterior) {
                  UpwindPenalty::dg_boundary_terms_impl(
                      corrections..., interior..., exterior...);
                },
                packaged[1]);
          },
          packaged[0]);
    };
    aa correction_spacetime_metric{num_pts};
    aa correction_pi{num_pts};
    iaa correction_phi{num_pts};
    boundary_terms(make_not_null(&correction_spacetime_metric),
                   make_not_null(&correction_pi),
                   make_not_null(&correction_phi));
    for (size_t p = 0; p < num_pts; ++p) {
      auto correction_spacetime_metric_p =
          at_point(correction_spacetime_metric, p);
      auto correction_pi_p = at_point(correction_pi, p);
      auto correction_phi_p = at_point(correction_phi, p);
      std::apply(
          [&](const auto&... interior) {
            std::apply(
                [&](const auto&... exterior) {
                  UpwindPenalty::dg_boundary_terms_impl(
                      make_not_null(&correction_spacetime_metric_p),
                      make_not_null(&correction_pi_p),
                      make_not_null(&correction_phi_p),
                      at_point(interior, p)..., at_point(exterior, p)...);
                },
                packaged[1]);
          },
          packaged[0]);
      CHECK_ITERABLE_APPROX(correction_spacetime_metric_p,
                            at_point(correction_spacetime_metric, p));
      CHECK_ITERABLE_APPROX(correction_pi_p, at_point(correction_pi, p));
      CHECK_ITERABLE_APPROX(correction_phi_p, at_point(correction_phi, p));
    }
  }
}

template <size_t Dim>
void test(const gsl::not_null<std::mt19937*> gen, const size_t num_pts) {
  PUPable_reg(gh::BoundaryCorrections::UpwindPenalty<Dim>);

  TestHelpers::evolution::dg::test_boundary_correction_conservation<
      gh::System<Dim>>(gen, gh::BoundaryCorrections::UpwindPenalty<Dim>{},
                       Mesh<Dim - 1>{num_pts, Spectral::Basis::Legendre,
                                     Spectral::Quadrature::Gauss},
                       {}, {});

  TestHelpers::evolution::dg::test_boundary_correction_with_python<
      gh::System<Dim>>(gen, "UpwindPenalty", "dg_package_data",
                       "dg_boundary_terms",
                       gh::BoundaryCorrections::UpwindPenalty<Dim>{},
                       Mesh<Dim - 1>{num_pts, Spectral::Basis::Legendre,
                                     Spectral::Quadrature::Gauss},
                       {}, {});

  const auto upwind_penalty = TestHelpers::test_factory_creation<
      evolution::BoundaryCorrection,
      gh::BoundaryCorrections::UpwindPenalty<Dim>>("UpwindPenalty:");

  TestHelpers::evolution::dg::test_boundary_correction_with_python<
      gh::System<Dim>>(
      gen, "UpwindPenalty", "dg_package_data", "dg_boundary_terms",
      dynamic_cast<const gh::BoundaryCorrections::UpwindPenalty<Dim>&>(
          *upwind_penalty),
      Mesh<Dim - 1>{num_pts, Spectral::Basis::Legendre,
                    Spectral::Quadrature::Gauss},
      {}, {});

  CHECK_FALSE(gh::BoundaryCorrections::UpwindPenalty<Dim>{} !=
              gh::BoundaryCorrections::UpwindPenalty<Dim>{});

  test_pointwise<Dim>(gen, num_pts);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GeneralizedHarmonic.BoundaryCorrections.UpwindPenalty",
                  "[Unit][Evolution]") {
  const pypp::SetupLocalPythonEnvironment local_python_env{
      "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections"};
  MAKE_GENERATOR(gen);

  test<1>(make_not_null(&gen), 1);
  test<2>(make_not_null(&gen), 5);
  test<3>(make_not_null(&gen), 5);
}
