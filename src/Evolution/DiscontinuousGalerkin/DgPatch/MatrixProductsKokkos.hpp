// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <type_traits>

#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/// \cond
namespace MatrixProducts_detail {
// The rows, columns and components of a tile of the products
constexpr size_t tile = 32;
// The threads of a team: `tile` rows times `groups` groups of components
constexpr size_t groups = 4;
constexpr size_t threads = tile * groups;
// Each thread's components of a tile
constexpr size_t components_per_thread = tile / groups;
// A tile in shared memory, padded against bank conflicts
using Tile = Kokkos::View<double[tile][tile + 1],
                          Kokkos::DefaultExecutionSpace::scratch_memory_space,
                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
}  // namespace MatrixProducts_detail
/// \endcond

/*!
 * \brief Enqueue the matrix products \f$y_p = M_p x_p\f$ of each
 * \f$p < \f$ `number_of_products` on `exec`, where \f$x_p\f$ holds the
 * `number_of_components` components of some data (a column for each
 * component), e.g. to interpolate the data of faces.
 *
 * \details The `products` (copied to the device) provide the device-callable
 * member functions `rows(p)` and `columns(p)` (with `rows(p) <= max_rows`),
 * `matrix(p, i, k)`, `x(p, k, c)` and `store(p, i, c, value)`, which stores
 * the result \f$y_p(i, c)\f$.
 *
 * Each team computes a tile of 32 rows and 32 components of a product from
 * tiles of 32 columns of the matrix and the data in shared memory, so each
 * entry of a matrix is read from global memory once for each 32 components
 * (rather than once for each component). Consecutive threads read consecutive
 * rows of the matrix and columns of the data, so the matrices and the data
 * should be contiguous in those indices (e.g. column-major matrices), and they
 * store consecutive rows. Each result is summed over the columns in order,
 * starting from zero, as a loop over them does.
 */
template <typename Products>
void apply_matrix_products(const Kokkos::DefaultExecutionSpace& exec,
                           const char* const label,
                           const size_t number_of_products,
                           const size_t max_rows,
                           const size_t number_of_components,
                           const Products& products) {
  namespace detail = MatrixProducts_detail;
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using Member = TeamPolicy::member_type;
  if (number_of_products == 0 or max_rows == 0 or number_of_components == 0) {
    return;
  }
  const size_t row_tiles = (max_rows + detail::tile - 1) / detail::tile;
  const size_t component_tiles =
      (number_of_components + detail::tile - 1) / detail::tile;
  // A team for each tile of rows and components of each product, with
  // `detail::threads` threads on devices (and one on host backends, which then
  // processes the threads' work in turn)
  constexpr bool on_host =
      std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space,
                     Kokkos::HostSpace>;
  TeamPolicy policy{
      exec, static_cast<int>(number_of_products * row_tiles * component_tiles),
      on_host ? 1 : static_cast<int>(detail::threads)};
  policy.set_scratch_size(0, Kokkos::PerTeam(3 * detail::Tile::shmem_size()));
  Kokkos::parallel_for(
      label, policy, KOKKOS_LAMBDA(const Member& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t row_tile = league_rank % row_tiles;
        const size_t component_tile =
            (league_rank / row_tiles) % component_tiles;
        const size_t p = league_rank / (row_tiles * component_tiles);
        const size_t rows = products.rows(p);
        const size_t first_row = row_tile * detail::tile;
        // The same for all threads of the team, so no barrier is skipped
        if (first_row >= rows) {
          return;
        }
        const size_t columns = products.columns(p);
        const size_t first_component = component_tile * detail::tile;
        const detail::Tile matrix_tile{team.team_scratch(0)};
        const detail::Tile x_tile{team.team_scratch(0)};
        // The sums, which each thread keeps in registers while it adds the
        // products of a tile of columns
        const detail::Tile sums{team.team_scratch(0)};
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, detail::threads),
                             [&](const size_t t) {
                               const size_t row = t % detail::tile;
                               for (size_t q = t / detail::tile;
                                    q < detail::tile; q += detail::groups) {
                                 sums(row, q) = 0.0;
                               }
                             });
        for (size_t first_column = 0; first_column < columns;
             first_column += detail::tile) {
          // Not `Kokkos::min`, whose reference arguments would odr-use the
          // constant in device code
          const size_t tile_columns = columns - first_column < detail::tile
                                          ? columns - first_column
                                          : detail::tile;
          team.team_barrier();
          // The tiles of the matrix (consecutive threads with consecutive
          // rows) and the data (consecutive threads with consecutive columns)
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, detail::threads),
              [&](const size_t t) {
                const size_t lane = t % detail::tile;
                const size_t i = first_row + lane;
                const size_t k = first_column + lane;
                for (size_t q = t / detail::tile; q < detail::tile;
                     q += detail::groups) {
                  matrix_tile(lane, q) =
                      i < rows and q < tile_columns
                          ? products.matrix(p, i, first_column + q)
                          : 0.0;
                  const size_t c = first_component + q;
                  x_tile(lane, q) =
                      lane < tile_columns and c < number_of_components
                          ? products.x(p, k, c)
                          : 0.0;
                }
              });
          team.team_barrier();
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, detail::threads),
              [&](const size_t t) {
                const size_t row = t % detail::tile;
                const size_t group = t / detail::tile;
                double sum[detail::components_per_thread];
                for (size_t q = 0; q < detail::components_per_thread; ++q) {
                  sum[q] = sums(row, group + q * detail::groups);
                }
                for (size_t kk = 0; kk < tile_columns; ++kk) {
                  const double m = matrix_tile(row, kk);
                  for (size_t q = 0; q < detail::components_per_thread; ++q) {
                    sum[q] += m * x_tile(kk, group + q * detail::groups);
                  }
                }
                for (size_t q = 0; q < detail::components_per_thread; ++q) {
                  sums(row, group + q * detail::groups) = sum[q];
                }
              });
        }
        team.team_barrier();
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, detail::threads),
                             [&](const size_t t) {
                               const size_t row = t % detail::tile;
                               const size_t i = first_row + row;
                               for (size_t q = t / detail::tile;
                                    q < detail::tile; q += detail::groups) {
                                 const size_t c = first_component + q;
                                 if (i < rows and c < number_of_components) {
                                   products.store(p, i, c, sums(row, q));
                                 }
                               }
                             });
      });
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
