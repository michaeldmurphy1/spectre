// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/LinearOperators/Divergence.hpp"
#include "NumericalAlgorithms/LinearOperators/Divergence.tpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.tpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using variables_tags =
    tmpl::list<::Tags::TempScalar<0>, ::Tags::Tempi<1, 3, Frame::Inertial>>;
// The derivatives are taken of the first two tags only
using derivative_variables_tags =
    tmpl::list<::Tags::Tempi<0, 3, Frame::Inertial>,
               ::Tags::Tempaa<1, 3, Frame::Inertial>, ::Tags::TempScalar<2>>;
using derivative_tags = tmpl::list<::Tags::Tempi<0, 3, Frame::Inertial>,
                                   ::Tags::Tempaa<1, 3, Frame::Inertial>>;
// The divergence is taken of the first two tags only
using flux_variables_tags =
    tmpl::list<::Tags::TempI<0, 3, Frame::Inertial>,
               ::Tags::TempIaa<1, 3, Frame::Inertial>, ::Tags::TempScalar<2>>;
using flux_tags = tmpl::list<::Tags::TempI<0, 3, Frame::Inertial>,
                             ::Tags::TempIaa<1, 3, Frame::Inertial>>;
using InverseJacobianType =
    InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>;

// The `variables` of each element in a device batch
// The values of `variables` in their storage order
template <typename Tags>
std::span<const double> values(const Variables<Tags>& variables) {
  return {variables.data(), variables.size()};
}

template <typename Tags>
Kokkos::View<double***, Kokkos::LayoutLeft> to_device(
    const std::vector<Variables<Tags>>& variables) {
  const size_t number_of_points = variables.front().number_of_grid_points();
  const size_t number_of_components =
      Variables<Tags>::number_of_independent_components;
  const Kokkos::View<double***, Kokkos::LayoutLeft> result{
      "batch", number_of_points, number_of_components, variables.size()};
  const auto host_result = Kokkos::create_mirror_view(result);
  for (size_t e = 0; e < variables.size(); ++e) {
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < number_of_points; ++p) {
        host_result(p, c, e) = values(variables[e])[c * number_of_points + p];
      }
    }
  }
  Kokkos::deep_copy(result, host_result);
  return result;
}

// Compare the element `e` of the device `batch` with the host `expected`,
// relative to the largest value
template <typename Tags>
void check_element(const Kokkos::View<double***, Kokkos::LayoutLeft>& batch,
                   const size_t e, const Variables<Tags>& expected) {
  const auto host_batch =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, batch);
  REQUIRE(host_batch.extent(1) ==
          Variables<Tags>::number_of_independent_components);
  DataVector expected_values{expected.size()};
  std::ranges::copy(values(expected), expected_values.begin());
  DataVector result{expected.size()};
  const size_t number_of_points = expected.number_of_grid_points();
  for (size_t c = 0; c < host_batch.extent(1); ++c) {
    for (size_t p = 0; p < number_of_points; ++p) {
      result[c * number_of_points + p] = host_batch(p, c, e);
    }
  }
  const Approx custom_approx =
      Approx::custom().epsilon(1.0e-13).scale(max(abs(expected_values)));
  CHECK_ITERABLE_CUSTOM_APPROX(result, expected_values, custom_approx);
}

// Compare the device partial derivatives and divergences of random data with
// random inverse Jacobians with the host's
void check_partial_derivatives_and_divergence(
    const gsl::not_null<std::mt19937*> generator, const Mesh<3>& mesh,
    const DerivativeScratch scratch) {
  CAPTURE(mesh);
  constexpr size_t number_of_elements = 2;
  const size_t number_of_points = mesh.number_of_grid_points();
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  std::vector<Variables<derivative_variables_tags>> u{};
  std::vector<Variables<flux_variables_tags>> fluxes{};
  std::vector<Variables<tmpl::list<::Tags::TempTensor<0, InverseJacobianType>>>>
      inverse_jacobians{};
  for (size_t e = 0; e < number_of_elements; ++e) {
    u.push_back(make_with_random_values<Variables<derivative_variables_tags>>(
        generator, make_not_null(&distribution), number_of_points));
    fluxes.push_back(make_with_random_values<Variables<flux_variables_tags>>(
        generator, make_not_null(&distribution), number_of_points));
    inverse_jacobians.push_back(
        make_with_random_values<
            Variables<tmpl::list<::Tags::TempTensor<0, InverseJacobianType>>>>(
            generator, make_not_null(&distribution), number_of_points));
  }
  const auto device_u = to_device(u);
  const auto device_fluxes = to_device(fluxes);
  const auto device_inverse_jacobians = to_device(inverse_jacobians);
  const Kokkos::DefaultExecutionSpace exec{};

  const auto components =
      partial_derivative_components<derivative_tags, Frame::Inertial>();
  const Kokkos::View<double***, Kokkos::LayoutLeft> derivatives{
      "derivatives", number_of_points, components.size(), number_of_elements};
  DevicePartialDerivatives partial_derivatives_on_device{mesh, components,
                                                         scratch};
  // Twice, to check that the operator can be reused
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    partial_derivatives_on_device.apply(exec, derivatives, device_u,
                                        device_inverse_jacobians);
  }

  const auto flux_components = divergence_components<flux_tags>();
  const Kokkos::View<double***, Kokkos::LayoutLeft> divergences{
      "divergences", number_of_points, flux_components.size(),
      number_of_elements};
  DeviceDivergence divergence_on_device{mesh, flux_components, scratch};
  divergence_on_device.apply(exec, divergences, device_fluxes,
                             device_inverse_jacobians);

  for (size_t e = 0; e < number_of_elements; ++e) {
    const auto& inverse_jacobian =
        get<::Tags::TempTensor<0, InverseJacobianType>>(inverse_jacobians[e]);
    check_element(
        derivatives, e,
        partial_derivatives<derivative_tags>(u[e], mesh, inverse_jacobian));
    Variables<flux_tags> element_fluxes{number_of_points};
    tmpl::for_each<flux_tags>([&]<typename Tag>(tmpl::type_<Tag>) {
      get<Tag>(element_fluxes) = get<Tag>(fluxes[e]);
    });
    check_element(divergences, e,
                  divergence(element_fluxes, mesh, inverse_jacobian));
  }
}

// Compare the device derivatives of random data of several elements with the
// host's `logical_partial_derivatives` of each element, and (for small meshes)
// the partial derivatives and divergences
void check(const gsl::not_null<std::mt19937*> generator, const Mesh<3>& mesh,
           const DerivativeScratch scratch) {
  CAPTURE(mesh);
  CAPTURE(scratch == DerivativeScratch::Global);
  constexpr size_t number_of_elements = 3;
  constexpr size_t number_of_components =
      Variables<variables_tags>::number_of_independent_components;
  const size_t number_of_points = mesh.number_of_grid_points();
  std::uniform_real_distribution<double> distribution{-1.0, 1.0};
  std::vector<Variables<variables_tags>> u{};
  const Kokkos::View<double***, Kokkos::LayoutLeft> device_u{
      "u", number_of_points, number_of_components, number_of_elements};
  const auto host_u = Kokkos::create_mirror_view(device_u);
  for (size_t e = 0; e < number_of_elements; ++e) {
    u.push_back(make_with_random_values<Variables<variables_tags>>(
        generator, make_not_null(&distribution), number_of_points));
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t p = 0; p < number_of_points; ++p) {
        host_u(p, c, e) = values(u[e])[c * number_of_points + p];
      }
    }
  }
  Kokkos::deep_copy(device_u, host_u);
  const Kokkos::View<double***, Kokkos::LayoutLeft> device_derivatives{
      "logical derivatives", number_of_points, 3 * number_of_components,
      number_of_elements};

  DeviceLogicalDerivatives derivatives{mesh, scratch};
  CHECK(derivatives.mesh() == mesh);
  const Kokkos::DefaultExecutionSpace exec{};
  derivatives.apply(exec, device_derivatives, device_u);
  const auto host_derivatives = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, device_derivatives);

  for (size_t e = 0; e < number_of_elements; ++e) {
    const auto expected =
        logical_partial_derivatives<variables_tags>(u[e], mesh);
    for (size_t d = 0; d < 3; ++d) {
      CAPTURE(d);
      DataVector expected_d{gsl::at(expected, d).size()};
      std::ranges::copy(values(gsl::at(expected, d)), expected_d.begin());
      DataVector result{expected_d.size()};
      for (size_t c = 0; c < number_of_components; ++c) {
        for (size_t p = 0; p < number_of_points; ++p) {
          result[c * number_of_points + p] =
              host_derivatives(p, d * number_of_components + c, e);
        }
      }
      // Relative to the largest derivative, since the derivatives of random
      // data vary a lot
      const Approx custom_approx =
          Approx::custom().epsilon(1.0e-13).scale(max(abs(expected_d)));
      CHECK_ITERABLE_CUSTOM_APPROX(result, expected_d, custom_approx);
    }
  }
  if (number_of_points < 200) {
    check_partial_derivatives_and_divergence(generator, mesh, scratch);
  }
}

// As `check`, with the buffers in shared and in global scratch memory
void check(const gsl::not_null<std::mt19937*> generator, const Mesh<3>& mesh) {
  for (const auto scratch :
       {DerivativeScratch::Automatic, DerivativeScratch::Global}) {
    check(generator, mesh, scratch);
  }
}
}  // namespace

// [[TimeOut, 10]]
SPECTRE_TEST_CASE("Unit.LinearOperators.PartialDerivatives.Kokkos",
                  "[NumericalAlgorithms][LinearOperators][Unit][Kokkos]") {
  MAKE_GENERATOR(generator);
  // Hexahedra
  check(make_not_null(&generator), Mesh<3>{{4, 5, 6},
                                           Spectral::Basis::Legendre,
                                           Spectral::Quadrature::GaussLobatto});
  check(
      make_not_null(&generator),
      Mesh<3>{{{3, 4, 5}},
              {{Spectral::Basis::Legendre, Spectral::Basis::Chebyshev,
                Spectral::Basis::Legendre}},
              {{Spectral::Quadrature::Gauss, Spectral::Quadrature::GaussLobatto,
                Spectral::Quadrature::GaussLobatto}}});
  // Hollow cylinders
  check(make_not_null(&generator),
        Mesh<3>{{{4, 7, 3}},
                {{Spectral::Basis::Legendre, Spectral::Basis::Fourier,
                  Spectral::Basis::Legendre}},
                {{Spectral::Quadrature::GaussLobatto,
                  Spectral::Quadrature::Equiangular,
                  Spectral::Quadrature::GaussLobatto}}});
  // Filled cylinders, also with the BNS angular resolution
  for (const auto& [n_r, n_phi] : std::array{std::array<size_t, 2>{{4, 7}},
                                             std::array<size_t, 2>{{15, 55}}}) {
    check(make_not_null(&generator),
          Mesh<3>{{{n_r, n_phi, 3}},
                  {{Spectral::Basis::ZernikeB2, Spectral::Basis::ZernikeB2,
                    Spectral::Basis::Legendre}},
                  {{Spectral::Quadrature::GaussRadauUpper,
                    Spectral::Quadrature::Equiangular,
                    Spectral::Quadrature::GaussLobatto}}});
  }
  // Spherical shells, also with the BNS angular resolution
  for (const size_t l_max : {4_st, 18_st}) {
    check(make_not_null(&generator),
          Mesh<3>{
              {{3, l_max + 1, 2 * l_max + 1}},
              {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
                Spectral::Basis::SphericalHarmonic}},
              {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
                Spectral::Quadrature::Equiangular}}});
  }

  CHECK_THROWS_WITH(
      (DeviceLogicalDerivatives{Mesh<3>{4, Spectral::Basis::FiniteDifference,
                                        Spectral::Quadrature::CellCentered}}),
      Catch::Matchers::ContainsSubstring(
          "Logical derivatives on the device don't support the mesh"));
}
