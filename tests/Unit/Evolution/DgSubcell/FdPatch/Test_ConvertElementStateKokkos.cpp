// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DgSubcell/FdPatch/ConvertElementStateKokkos.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Projection.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Time/History.hpp"
#include "Time/Slab.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"

namespace {
void test_convert() {
  using evolution::dg::subcell::fd_patch::convert_element_state;
  using evolution::patches::Method;
  const Mesh<3> dg_mesh{4, Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
      dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
  const size_t dg_points = dg_mesh.number_of_grid_points();
  const auto x = logical_coordinates(dg_mesh);
  // Polynomials of the DG degree, which the projection and reconstruction
  // preserve
  const DataVector u0 = 1.0 + get<0>(x) * square(get<1>(x)) - get<2>(x);
  const DataVector u1 = cube(get<2>(x)) * get<0>(x) + 2.0;
  const DataVector u2 = get<1>(x) * get<2>(x);
  const auto concatenate = [](const std::vector<DataVector>& components) {
    std::vector<double> result{};
    for (const auto& component : components) {
      result.insert(result.end(), component.begin(), component.end());
    }
    return result;
  };
  evolution::patches::ElementState<3> state{};
  state.id = ElementId<3>{0};
  // Two batches (2 components and 1) and three history slots, of which the
  // bookkeeping uses the first two
  state.state = {concatenate({u0, u1}), concatenate({u2})};
  state.history = {concatenate({u1, u2}), concatenate({u0, u0}),
                   std::vector<double>(2 * dg_points, 3.0)};
  TimeSteppers::History<double> bookkeeping{2};
  const Slab slab(0.0, 1.0);
  bookkeeping.insert(TimeStepId(true, 0, slab.start()), 0.0, 1.0);
  const auto original = state;

  // DG to FD: the projection of each component
  CHECK(convert_element_state(
      make_not_null(&state), bookkeeping, Method::DiscontinuousGalerkin,
      Method::FiniteDifference, dg_mesh,
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim));
  const auto project = [&dg_mesh, &subcell_mesh](const DataVector& u) {
    return evolution::dg::subcell::fd::project(u, dg_mesh,
                                               subcell_mesh.extents());
  };
  CHECK_ITERABLE_APPROX(state.state[0],
                        concatenate({project(u0), project(u1)}));
  CHECK_ITERABLE_APPROX(state.state[1], concatenate({project(u2)}));
  CHECK_ITERABLE_APPROX(state.history[0],
                        concatenate({project(u1), project(u2)}));
  CHECK_ITERABLE_APPROX(state.history[1],
                        concatenate({project(u0), project(u0)}));
  // The unused slot has no data
  CHECK(state.history[2] ==
        std::vector<double>(2 * subcell_mesh.number_of_grid_points(), 0.0));

  // FD to DG: back to the DG polynomials
  CHECK(convert_element_state(
      make_not_null(&state), bookkeeping, Method::FiniteDifference,
      Method::DiscontinuousGalerkin, dg_mesh,
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim));
  for (size_t batch = 0; batch < 2; ++batch) {
    CHECK_ITERABLE_APPROX(state.state[batch], original.state[batch]);
  }
  for (size_t slot = 0; slot < 2; ++slot) {
    CHECK_ITERABLE_APPROX(state.history[slot], original.history[slot]);
  }
  CHECK(state.history[2] == std::vector<double>(2 * dg_points, 0.0));

  // Nothing to convert
  const auto unchanged = state;
  CHECK_FALSE(convert_element_state(
      make_not_null(&state), bookkeeping, Method::DiscontinuousGalerkin,
      Method::DiscontinuousGalerkin, dg_mesh,
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim));
  CHECK(state.state == unchanged.state);
  CHECK(state.history == unchanged.history);

  // A state on the FD grid of an element in a DG patch
  auto on_fd_grid = original;
  on_fd_grid.state = {concatenate({project(u0), project(u1)}),
                      concatenate({project(u2)})};
  on_fd_grid.state_on_other_grid = true;
  // To FD: only the history is converted
  auto to_fd = on_fd_grid;
  CHECK_FALSE(convert_element_state(
      make_not_null(&to_fd), bookkeeping, Method::DiscontinuousGalerkin,
      Method::FiniteDifference, dg_mesh,
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim));
  CHECK_FALSE(to_fd.state_on_other_grid);
  CHECK(to_fd.state == on_fd_grid.state);
  CHECK_ITERABLE_APPROX(to_fd.history[0],
                        concatenate({project(u1), project(u2)}));
  CHECK(to_fd.history[2] ==
        std::vector<double>(2 * subcell_mesh.number_of_grid_points(), 0.0));
  // Staying on DG: only the state is converted
  auto to_dg = on_fd_grid;
  CHECK(convert_element_state(
      make_not_null(&to_dg), bookkeeping, Method::DiscontinuousGalerkin,
      Method::DiscontinuousGalerkin, dg_mesh,
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim));
  CHECK_FALSE(to_dg.state_on_other_grid);
  for (size_t batch = 0; batch < 2; ++batch) {
    CHECK_ITERABLE_APPROX(to_dg.state[batch], original.state[batch]);
  }
  CHECK(to_dg.history == original.history);

  CHECK_THROWS_WITH(
      ([&state, &bookkeeping, &dg_mesh]() {
        auto bad = state;
        bad.state[0].pop_back();
        convert_element_state(
            make_not_null(&bad), bookkeeping, Method::DiscontinuousGalerkin,
            Method::FiniteDifference, dg_mesh,
            evolution::dg::subcell::fd::ReconstructionMethod::DimByDim);
      }()),
      Catch::Matchers::ContainsSubstring("not a multiple of 64 grid points"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Subcell.FdPatch.ConvertElementStateKokkos",
                  "[Evolution][Unit][Kokkos]") {
  test_convert();
}
