// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/Index.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
// The work of one team of threads of the device derivatives (see
// `DeviceLogicalDerivatives`), shared with code that applies the stages of
// different meshes in one launch (e.g. the benchmark of variable meshes)
namespace PartialDerivativesKokkos_detail {
using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
using Member = TeamPolicy::member_type;

// A buffer of a team in scratch memory
using ScratchView =
    Kokkos::View<double*, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// The storage indices of the components (logical index, spatial index) of the
// inverse Jacobian, at `logical * 3 + spatial`
Kokkos::Array<size_t, 9> inverse_jacobian_components();

// A team policy of `league_size` teams, each with `number_of_buffers` scratch
// buffers of `buffer_points` points, in level 0 scratch (the GPU's shared
// memory) if they and `extra_shared_bytes` fit, otherwise in level 1 (global
// memory). Each team also gets `extra_shared_bytes` of level 0 scratch before
// its buffers. Returns the policy and the level of the buffers.
std::pair<TeamPolicy, int> team_policy(
    const Kokkos::DefaultExecutionSpace& exec, size_t league_size,
    uint32_t buffer_points, DerivativeScratch scratch, size_t number_of_buffers,
    size_t extra_shared_bytes = 0);

// The `stages` applied in order to data with the `extents` (which they must
// keep), as the stages of direction 0 of a `MeshStages` (e.g. for
// `logical_derivative` in direction 0), with their matrices and scales
// appended to `data`
MeshStages stage_sequence(const std::vector<DeviceMatrixStages::Stage>& stages,
                          const Index<3>& extents,
                          gsl::not_null<std::vector<double>*> data);

// A scratch buffer of `points` points of the team
KOKKOS_INLINE_FUNCTION ScratchView scratch_buffer(const Member& team,
                                                  const int level,
                                                  const uint32_t points) {
  return ScratchView{team.team_scratch(level), points};
}

// Apply the `stage` (with its matrices and scale in `data`) to `in` (with
// `extents`, updated to those of `out`), writing `out`, with the threads of
// the `team`
KOKKOS_INLINE_FUNCTION void apply_stage(const Member& team,
                                        const StageDescription& stage,
                                        const Kokkos::View<const double*>& data,
                                        const ScratchView& in,
                                        const ScratchView& out,
                                        Kokkos::Array<uint32_t, 3>& extents) {
  Kokkos::Array<uint32_t, 3> out_extents = extents;
  out_extents[stage.dimension] = stage.rows;
  const uint32_t number_of_points =
      out_extents[0] * out_extents[1] * out_extents[2];
  uint32_t stride = 1;
  if (stage.dimension == 1) {
    stride = extents[0];
  } else if (stage.dimension == 2) {
    stride = extents[0] * extents[1];
  }
  const uint32_t in_extent_0 = extents[0];
  const uint32_t in_extent_1 = extents[1];
  Kokkos::parallel_for(
      Kokkos::TeamThreadRange(team, number_of_points), [&](const uint32_t p) {
        Kokkos::Array<uint32_t, 3> index{p % out_extents[0],
                                         (p / out_extents[0]) % out_extents[1],
                                         p / (out_extents[0] * out_extents[1])};
        const uint32_t row = index[stage.dimension];
        const uint32_t matrix =
            stage.number_of_matrices == 1 ? 0 : index[stage.mode_dimension];
        const uint32_t scale_index = index[stage.scale_dimension];
        // The input point with index 0 in the stage's dimension
        index[stage.dimension] = 0;
        const uint32_t first =
            index[0] + in_extent_0 * (index[1] + in_extent_1 * index[2]);
        const size_t matrix_row =
            stage.matrix_offset +
            static_cast<size_t>(matrix * stage.rows + row) * stage.columns;
        double result = 0.0;
        for (uint32_t column = 0; column < stage.columns; ++column) {
          result += data(matrix_row + column) * in(first + column * stride);
        }
        if (stage.scale_offset >= 0) {
          result *= data(static_cast<size_t>(stage.scale_offset) + scale_index);
        }
        out(p) = result;
      });
  team.team_barrier();
  extents = out_extents;
}

// The logical derivative in direction `d` of `source` into `result` (both
// with all points), with the two `buffers` for intermediate results
KOKKOS_INLINE_FUNCTION void logical_derivative(
    const Member& team, const MeshStages& stages,
    const Kokkos::View<const double*>& data, const size_t d,
    const ScratchView& source, const ScratchView& buffer_0,
    const ScratchView& buffer_1, const ScratchView& result) {
  Kokkos::Array<uint32_t, 3> extents = stages.extents;
  const uint32_t number_of_stages = stages.number_of_stages[d];
  ScratchView in = source;
  for (uint32_t s = 0; s < number_of_stages; ++s) {
    ScratchView out = result;
    if (s + 1 < number_of_stages) {
      out = s % 2 == 0 ? buffer_0 : buffer_1;
    }
    apply_stage(team, stages.stages[stages.first_stage[d] + s], data, in, out,
                extents);
    in = out;
  }
}

// The number of scratch buffers of `partial_derivatives_of_source`
constexpr size_t partial_derivatives_buffers = 6;

// The partial derivatives of the component `source` of one element on the
// mesh of the `stages` (with their matrices in `data`) by the `team`, as
// `DevicePartialDerivatives` computes them: `u(p)` is the component at point
// `p`, `inverse_jacobian(p, j)` the storage component `j` of the inverse
// Jacobian, and `store(p, c, value)` stores component `c` of the result.
// `results_of_source(source, d)` is the result component of the derivative in
// direction `d`, or -1. The buffers are in scratch `level`.
template <typename ResultsOfSource, typename Source, typename InverseJacobian,
          typename Store>
KOKKOS_INLINE_FUNCTION void partial_derivatives_of_source(
    const Member& team, const MeshStages& stages,
    const Kokkos::View<const double*>& data, const int level,
    const size_t source, const ResultsOfSource& results_of_source,
    const Kokkos::Array<size_t, 9>& jacobian_components, const Source& u,
    const InverseJacobian& inverse_jacobian, const Store& store) {
  const uint32_t points = stages.number_of_points;
  const ScratchView u_of_source = scratch_buffer(team, level, points);
  const ScratchView buffer_0 =
      scratch_buffer(team, level, stages.buffer_points);
  const ScratchView buffer_1 =
      scratch_buffer(team, level, stages.buffer_points);
  Kokkos::Array<ScratchView, 3> logical{};
  for (size_t d = 0; d < 3; ++d) {
    logical[d] = scratch_buffer(team, level, points);
  }
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, points),
                       [&](const uint32_t p) { u_of_source(p) = u(p); });
  team.team_barrier();
  for (size_t d = 0; d < 3; ++d) {
    logical_derivative(team, stages, data, d, u_of_source, buffer_0, buffer_1,
                       logical[d]);
  }
  Kokkos::parallel_for(
      Kokkos::TeamThreadRange(team, points), [&](const uint32_t p) {
        for (size_t d = 0; d < 3; ++d) {
          const int c = results_of_source(source, d);
          if (c < 0) {
            continue;
          }
          // As `partial_derivatives_impl` on the host
          double result =
              inverse_jacobian(p, jacobian_components[d]) * logical[0](p);
          for (size_t logical_index = 1; logical_index < 3; ++logical_index) {
            result += inverse_jacobian(
                          p, jacobian_components[logical_index * 3 + d]) *
                      logical[logical_index](p);
          }
          store(p, static_cast<size_t>(c), result);
        }
      });
}

// The number of scratch buffers of `divergence_of_component`
constexpr size_t divergence_buffers = 5;

// The divergence of the component `c` of the fluxes of one element on the
// mesh of the `stages` (with their matrices in `data`) by the `team`, as
// `DeviceDivergence` computes it (in the order of the host's terms):
// `flux(p, source)` is the flux component `source` at point `p`, `components(c,
// i)` the flux component of `F^i` of the result, `inverse_jacobian(p, j)` the
// storage component `j` of the inverse Jacobian, and `store(p, value)`
// stores the result. The buffers are in scratch `level`.
template <typename Components, typename Flux, typename InverseJacobian,
          typename Store>
KOKKOS_INLINE_FUNCTION void divergence_of_component(
    const Member& team, const MeshStages& stages,
    const Kokkos::View<const double*>& data, const int level, const size_t c,
    const Components& components,
    const Kokkos::Array<size_t, 9>& jacobian_components, const Flux& fluxes,
    const InverseJacobian& inverse_jacobian, const Store& store) {
  const uint32_t points = stages.number_of_points;
  const ScratchView flux = scratch_buffer(team, level, points);
  const ScratchView buffer_0 =
      scratch_buffer(team, level, stages.buffer_points);
  const ScratchView buffer_1 =
      scratch_buffer(team, level, stages.buffer_points);
  const ScratchView logical = scratch_buffer(team, level, points);
  const ScratchView result = scratch_buffer(team, level, points);
  // As `divergence` on the host, in its order of the terms
  for (size_t flux_index = 0; flux_index < 3; ++flux_index) {
    const size_t source = components(c, flux_index);
    Kokkos::parallel_for(
        Kokkos::TeamThreadRange(team, points),
        [&](const uint32_t p) { flux(p) = fluxes(p, source); });
    team.team_barrier();
    for (size_t d = 0; d < 3; ++d) {
      logical_derivative(team, stages, data, d, flux, buffer_0, buffer_1,
                         logical);
      const bool first = flux_index == 0 and d == 0;
      Kokkos::parallel_for(
          Kokkos::TeamThreadRange(team, points), [&](const uint32_t p) {
            const double term =
                inverse_jacobian(p, jacobian_components[d * 3 + flux_index]) *
                logical(p);
            result(p) = first ? 0.0 + term : result(p) + term;
          });
      team.team_barrier();
    }
  }
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, points),
                       [&](const uint32_t p) { store(p, result(p)); });
}
}  // namespace PartialDerivativesKokkos_detail
/// \endcond
#endif  // SPECTRE_KOKKOS
