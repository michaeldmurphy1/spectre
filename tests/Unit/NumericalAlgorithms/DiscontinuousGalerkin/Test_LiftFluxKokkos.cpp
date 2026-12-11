// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <random>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/SliceVariables.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesKokkos.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/IndexToSliceAt.hpp"
#include "Domain/Structure/Side.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFlux.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

namespace {
struct ScalarTag : db::SimpleTag {
  using type = Scalar<DataVector>;
};
struct VectorTag : db::SimpleTag {
  using type = tnsr::I<DataVector, 3>;
};
using tags = tmpl::list<ScalarTag, VectorTag>;
constexpr size_t number_of_components = 4;
constexpr size_t number_of_elements = 2;

// The device lift factor is the factor of `lift_flux` for a unit normal
void check_factor(const Mesh<3>& mesh, const Direction<3>& direction) {
  CAPTURE(mesh);
  CAPTURE(direction);
  const size_t dimension = direction.dimension();
  Variables<tmpl::list<ScalarTag>> correction{1, 1.0};
  ::dg::lift_flux(make_not_null(&correction), mesh.extents(dimension),
                  Scalar<DataVector>{DataVector{1, 1.0}},
                  mesh.basis(dimension));
  CHECK(::dg::lift_flux_factor(mesh, direction) ==
        approx(get(get<ScalarTag>(correction))[0]));
}

// Lifting the corrections of a batch of elements on the device matches
// `lift_flux` and `add_slice_to_data` on the host
void check_lift(const gsl::not_null<std::mt19937*> generator,
                const Mesh<3>& mesh, const Direction<3>& direction) {
  CAPTURE(mesh);
  CAPTURE(direction);
  const size_t dimension = direction.dimension();
  const size_t number_of_points = mesh.number_of_grid_points();
  const size_t number_of_face_points =
      mesh.slice_away(dimension).number_of_grid_points();
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  std::uniform_real_distribution<> positive(0.5, 2.0);

  const Kokkos::View<double***, Kokkos::LayoutLeft, Kokkos::HostSpace>
      host_dt_vars{"dt_vars", number_of_points, number_of_components,
                   number_of_elements};
  const Kokkos::View<double***, Kokkos::LayoutLeft, Kokkos::HostSpace>
      host_corrections{"corrections", number_of_face_points,
                       number_of_components, number_of_elements};
  const Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>
      host_magnitudes{"magnitudes", number_of_face_points, number_of_elements};
  std::array<Variables<tags>, number_of_elements> expected{};
  for (size_t e = 0; e < number_of_elements; ++e) {
    expected[e] = make_with_random_values<Variables<tags>>(
        generator, distribution, DataVector{number_of_points});
    auto corrections = make_with_random_values<Variables<tags>>(
        generator, distribution, DataVector{number_of_face_points});
    const auto magnitude = make_with_random_values<Scalar<DataVector>>(
        generator, positive, DataVector{number_of_face_points});
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t i = 0; i < number_of_points; ++i) {
        host_dt_vars(i, c, e) = expected[e].data()[i + c * number_of_points];
      }
      for (size_t i = 0; i < number_of_face_points; ++i) {
        host_corrections(i, c, e) =
            corrections.data()[i + c * number_of_face_points];
      }
    }
    for (size_t i = 0; i < number_of_face_points; ++i) {
      host_magnitudes(i, e) = get(magnitude)[i];
    }
    ::dg::lift_flux(make_not_null(&corrections), mesh.extents(dimension),
                    magnitude, mesh.basis(dimension));
    add_slice_to_data(make_not_null(&expected[e]), corrections, mesh.extents(),
                      dimension, index_to_slice_at(mesh.extents(), direction));
  }

  const Kokkos::DefaultExecutionSpace exec{};
  const auto dt_vars = Kokkos::create_mirror_view_and_copy(exec, host_dt_vars);
  const auto corrections =
      Kokkos::create_mirror_view_and_copy(exec, host_corrections);
  const auto magnitudes =
      Kokkos::create_mirror_view_and_copy(exec, host_magnitudes);
  ::dg::lift_flux_on_device(
      exec, Kokkos::View<double***, Kokkos::LayoutStride>{dt_vars}, 0, mesh,
      direction,
      Kokkos::View<const double***, Kokkos::LayoutStride>{corrections},
      Kokkos::View<const double**, Kokkos::LayoutStride>{magnitudes});
  Kokkos::deep_copy(exec, host_dt_vars, dt_vars);
  exec.fence();
  for (size_t e = 0; e < number_of_elements; ++e) {
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t i = 0; i < number_of_points; ++i) {
        CHECK(host_dt_vars(i, c, e) ==
              approx(expected[e].data()[i + c * number_of_points]));
      }
    }
  }
}

void test_lift_flux_on_device() {
  MAKE_GENERATOR(generator);
  const Mesh<3> legendre{{{4, 5, 3}},
                         Spectral::Basis::Legendre,
                         Spectral::Quadrature::GaussLobatto};
  const Mesh<3> chebyshev{{{4, 5, 3}},
                          Spectral::Basis::Chebyshev,
                          Spectral::Quadrature::GaussLobatto};
  for (const auto& mesh : {legendre, chebyshev}) {
    for (const auto& direction : Direction<3>::all_directions()) {
      check_factor(mesh, direction);
      check_lift(make_not_null(&generator), mesh, direction);
    }
  }
  // Zernike bases have their boundary at the upper end of the radial
  // dimension (GaussRadauUpper)
  for (const auto basis :
       {Spectral::Basis::ZernikeB1, Spectral::Basis::ZernikeB2,
        Spectral::Basis::ZernikeB3}) {
    const Mesh<3> mesh{
        {{5, 4, 3}},
        {{basis, Spectral::Basis::Legendre, Spectral::Basis::Legendre}},
        {{Spectral::Quadrature::GaussRadauUpper,
          Spectral::Quadrature::GaussLobatto,
          Spectral::Quadrature::GaussLobatto}}};
    check_factor(mesh, Direction<3>::upper_xi());
    check_lift(make_not_null(&generator), mesh, Direction<3>::upper_xi());
    CHECK_THROWS_WITH(
        ::dg::lift_flux_factor(mesh, Direction<3>::lower_xi()),
        Catch::Matchers::ContainsSubstring(
            "Lifting on the device needs a quadrature that includes the "
            "boundary"));
  }
  CHECK_THROWS_WITH(
      ::dg::lift_flux_factor(
          Mesh<3>{4, Spectral::Basis::Legendre, Spectral::Quadrature::Gauss},
          Direction<3>::upper_eta()),
      Catch::Matchers::ContainsSubstring(
          "Lifting on the device needs a quadrature that includes the "
          "boundary"));
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.NumericalAlgorithms.DiscontinuousGalerkin.LiftFluxKokkos",
    "[Unit][NumericalAlgorithms][Kokkos]") {
  test_lift_flux_on_device();
}
