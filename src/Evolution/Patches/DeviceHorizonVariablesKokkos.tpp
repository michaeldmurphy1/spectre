// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Patches/DeviceHorizonVariablesKokkos.hpp"

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Patches/DeviceComputeTagsKokkos.tpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/Christoffel.tpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ExtrinsicCurvature.tpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/Ricci.tpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/ThreePlusOneKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#include <Kokkos_Profiling_ScopedRegion.hpp>

#ifdef SPECTRE_KOKKOS
namespace evolution::patches::device_compute {
namespace DeviceHorizonVariables_detail {
// The components of the horizon variables, in the order of their tags (as a
// `Variables` stores them)
constexpr size_t number_of_components =
    horizon_variables::number_of_independent_components;

// The horizon variables at the grid points of a chunk of elements, as
// `ah::inertial_vars_to_interpolate_to_target`, into the columns of `result`
// (indexed by the point of the chunk, the points of each element in turn)
struct HorizonVariablesKernel {
  using Columns = Kokkos::View<double**, Kokkos::LayoutLeft>;

  Columns result;
  View spacetime_metric;
  View pi;
  View phi;
  View deriv_phi;
  size_t number_of_grid_points;

  KOKKOS_FUNCTION void operator()(const size_t index) const {
    const size_t i = index % number_of_grid_points;
    const size_t e = index / number_of_grid_points;
    tnsr::aa<double, 3> g{};
    tnsr::aa<double, 3> local_pi{};
    tnsr::iaa<double, 3> local_phi{};
    tnsr::ijaa<double, 3> local_deriv_phi{};
    for (size_t c = 0; c < g.size(); ++c) {
      g[c] = spacetime_metric(i, c, e);
      local_pi[c] = pi(i, c, e);
    }
    for (size_t c = 0; c < local_phi.size(); ++c) {
      local_phi[c] = phi(i, c, e);
    }
    for (size_t c = 0; c < local_deriv_phi.size(); ++c) {
      local_deriv_phi[c] = deriv_phi(i, c, e);
    }

    // As `ah::inertial_vars_to_interpolate_to_target`
    const tnsr::ii<double, 3> spatial_metric = gr::device::spatial_metric(g);
    const auto [determinant, inverse_spatial_metric] =
        gr::device::determinant_and_inverse(spatial_metric);
    (void)determinant;
    const tnsr::I<double, 3> shift =
        gr::device::shift(g, inverse_spatial_metric);
    const double lapse = gr::device::lapse(g, shift);
    const tnsr::A<double, 3> normal =
        gr::device::spacetime_normal_vector(lapse, shift);
    tnsr::ii<double, 3> extrinsic_curvature{};
    gh::extrinsic_curvature(make_not_null(&extrinsic_curvature), normal,
                            local_pi, local_phi);
    tnsr::ii<double, 3> spatial_ricci{};
    gh::spatial_ricci_tensor(make_not_null(&spatial_ricci), local_phi,
                             local_deriv_phi, inverse_spatial_metric);
    tnsr::Ijj<double, 3> christoffel{};
    gh::christoffel_second_kind(make_not_null(&christoffel), local_phi,
                                inverse_spatial_metric);

    // In the order of `ah::vars_to_interpolate_to_target`
    const size_t point = e * number_of_grid_points + i;
    size_t column = 0;
    const auto store = [&](const auto& tensor) {
      for (size_t c = 0; c < tensor.size(); ++c) {
        result(point, column) = tensor[c];
        ++column;
      }
    };
    store(spatial_metric);
    store(inverse_spatial_metric);
    store(extrinsic_curvature);
    store(christoffel);
    store(spatial_ricci);
  }
};
}  // namespace DeviceHorizonVariables_detail

template <typename Metavariables, typename Sources>
std::vector<horizon_variables> device_horizon_variables(
    const Kokkos::DefaultExecutionSpace& exec, const Sources& sources,
    const std::vector<size_t>& slots, const size_t elements_per_chunk) {
  static_assert(
      std::is_same_v<
          ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>,
          tmpl::list<gr::Tags::SpatialMetric<DataVector, 3>,
                     gr::Tags::InverseSpatialMetric<DataVector, 3>,
                     gr::Tags::ExtrinsicCurvature<DataVector, 3>,
                     gr::Tags::SpatialChristoffelSecondKind<DataVector, 3>,
                     gr::Tags::SpatialRicci<DataVector, 3>>>,
      "The kernel stores the horizon variables in this order");
  using namespace DeviceHorizonVariables_detail;
  const Kokkos::Profiling::ScopedRegion region{
      "device_compute::device_horizon_variables"};
  using Universe = universe<Metavariables, Sources>;
  using spacetime_metric_tag = gr::Tags::SpacetimeMetric<DataVector, 3>;
  using pi_tag = gh::Tags::Pi<DataVector, 3>;
  using phi_tag = gh::Tags::Phi<DataVector, 3>;
  using deriv_phi_tag =
      ::Tags::deriv<phi_tag, tmpl::size_t<3>, ::Frame::Inertial>;

  std::vector<horizon_variables> result(slots.size());
  // The position of each requested slot in `slots`
  const auto positions_of = [&slots](const size_t first_slot,
                                     const size_t number_of_elements) {
    std::vector<std::pair<size_t, size_t>> positions{};
    for (size_t k = 0; k < slots.size(); ++k) {
      if (slots[k] >= first_slot and
          slots[k] < first_slot + number_of_elements) {
        positions.emplace_back(k, slots[k] - first_slot);
      }
    }
    return positions;
  };
  for (const auto& [part, first_slot] : detail::parts_of(sources)) {
    const size_t number_of_elements = part->number_of_elements();
    const size_t number_of_grid_points = part->number_of_grid_points();
    for (size_t first = 0; first < number_of_elements;
         first += elements_per_chunk) {
      const ElementRange range{
          first, std::min(elements_per_chunk, number_of_elements - first)};
      // The requested slots in this chunk: their positions in `slots` and
      // their elements in the chunk
      const auto positions = positions_of(first_slot + first, range.size);
      if (positions.empty()) {
        continue;
      }
      detail::Evaluator<Sources, Universe> evaluator{exec, *part, range};
      const View spacetime_metric =
          evaluator.template get<spacetime_metric_tag>();
      const View pi = evaluator.template get<pi_tag>();
      const View phi = evaluator.template get<phi_tag>();
      const View deriv_phi = evaluator.template get<deriv_phi_tag>();
      const size_t chunk_points = number_of_grid_points * range.size;
      const HorizonVariablesKernel::Columns columns{
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                             "device_compute::device_horizon_variables"),
          chunk_points, number_of_components};
      Kokkos::parallel_for(
          "device_compute::device_horizon_variables",
          Kokkos::RangePolicy<>(exec, 0, chunk_points),
          HorizonVariablesKernel{columns, spacetime_metric, pi, phi, deriv_phi,
                                 number_of_grid_points});
      const auto host_columns =
          Kokkos::create_mirror_view(Kokkos::HostSpace{}, columns);
      Kokkos::deep_copy(exec, host_columns, columns);
      exec.fence("device_compute::device_horizon_variables");
      for (const auto& [position, element] : positions) {
        auto& variables = result[position];
        variables.initialize(number_of_grid_points);
        for (size_t c = 0; c < number_of_components; ++c) {
          for (size_t i = 0; i < number_of_grid_points; ++i) {
            variables.data()[c * number_of_grid_points + i] =
                host_columns(element * number_of_grid_points + i, c);
          }
        }
      }
    }
  }
  return result;
}
}  // namespace evolution::patches::device_compute
#endif  // SPECTRE_KOKKOS
