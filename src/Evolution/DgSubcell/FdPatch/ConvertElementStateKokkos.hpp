// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <set>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Projection.hpp"
#include "Evolution/DgSubcell/Reconstruction.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Time/History.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::subcell::fd_patch {
/*!
 * \brief Convert the state of an element (see
 * `evolution::patches::ElementState`) from the grid of the method `from` to
 * that of `to`: project the data of its DG grid (with `dg_mesh`) to its subcell
 * grid, or reconstruct the DG data from the subcell data, as an element that
 * switches between DG and FD does (`fd::project`, `fd::reconstruct` with the
 * `reconstruction_method`).
 *
 * \details Every batch of the state and every slot of the time stepper
 * history that a record of the `history_bookkeeping` uses is converted, each
 * component on its own. The slots that no record uses don't hold data, so they
 * are set to zero. If the state is on the grid of the other method than
 * `from` (`ElementState::state_on_other_grid`), its batches are converted
 * from that grid (if it isn't the grid of `to`), and afterwards they are on
 * the grid of `to`. Returns whether the batches of the state were converted.
 */
template <size_t Dim>
bool convert_element_state(
    const gsl::not_null<evolution::patches::ElementState<Dim>*> state,
    const TimeSteppers::History<double>& history_bookkeeping,
    const evolution::patches::Method from, const evolution::patches::Method to,
    const Mesh<Dim>& dg_mesh,
    const fd::ReconstructionMethod reconstruction_method) {
  using evolution::patches::Method;
  const auto other = [](const Method method) {
    return method == Method::FiniteDifference ? Method::DiscontinuousGalerkin
                                              : Method::FiniteDifference;
  };
  const Method state_from = state->state_on_other_grid ? other(from) : from;
  state->state_on_other_grid = false;
  const Mesh<Dim> subcell_mesh = fd::mesh(
      dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
  const auto number_of_points = [&subcell_mesh, &dg_mesh](const Method method) {
    return method == Method::FiniteDifference
               ? subcell_mesh.number_of_grid_points()
               : dg_mesh.number_of_grid_points();
  };
  const size_t to_points = number_of_points(to);
  const auto convert = [&](const std::vector<double>& data,
                           const Method data_from) {
    const size_t from_points = number_of_points(data_from);
    if (data.size() % from_points != 0) {
      ERROR("The data of the element " << state->id << " has " << data.size()
                                       << " values, not a multiple of "
                                       << from_points << " grid points");
    }
    const size_t components = data.size() / from_points;
    std::vector<double> result(components * to_points);
    const gsl::span<const double> values{data.data(), data.size()};
    DataVector converted{};
    for (size_t c = 0; c < components; ++c) {
      // A non-owning view of the component
      const DataVector component(
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<double*>(values.subspan(c * from_points).data()),
          from_points);
      if (to == Method::FiniteDifference) {
        fd::project(make_not_null(&converted), component, dg_mesh,
                    subcell_mesh.extents());
      } else {
        fd::reconstruct(make_not_null(&converted), component, dg_mesh,
                        subcell_mesh.extents(), reconstruction_method);
      }
      std::ranges::copy(converted,
                        std::next(result.begin(),
                                  static_cast<std::ptrdiff_t>(c * to_points)));
    }
    return result;
  };
  if (state_from != to) {
    for (auto& data : state->state) {
      data = convert(data, state_from);
    }
  }
  if (from == to) {
    return state_from != to;
  }
  // The slots that hold data
  std::set<size_t> used{};
  const auto mark = [&used](const TimeSteppers::StepRecord<double>& record) {
    if (record.value.has_value()) {
      used.insert(static_cast<size_t>(*record.value));
    }
    used.insert(static_cast<size_t>(record.derivative));
  };
  for (const auto& record : history_bookkeeping) {
    mark(record);
  }
  for (const auto& record : history_bookkeeping.substeps()) {
    mark(record);
  }
  for (size_t slot = 0; slot < state->history.size(); ++slot) {
    auto& data = state->history[slot];
    if (used.contains(slot)) {
      data = convert(data, from);
    } else {
      data.assign(data.size() / number_of_points(from) * to_points, 0.0);
    }
  }
  return state_from != to;
}
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
