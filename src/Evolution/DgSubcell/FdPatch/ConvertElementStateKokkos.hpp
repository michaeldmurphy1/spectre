// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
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
 * are set to zero.
 */
template <size_t Dim>
void convert_element_state(
    const gsl::not_null<evolution::patches::ElementState<Dim>*> state,
    const TimeSteppers::History<double>& history_bookkeeping,
    const evolution::patches::Method from, const evolution::patches::Method to,
    const Mesh<Dim>& dg_mesh,
    const fd::ReconstructionMethod reconstruction_method) {
  using evolution::patches::Method;
  if (from == to) {
    return;
  }
  const Mesh<Dim> subcell_mesh = fd::mesh(
      dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
  const size_t from_points = from == Method::FiniteDifference
                                 ? subcell_mesh.number_of_grid_points()
                                 : dg_mesh.number_of_grid_points();
  const size_t to_points = to == Method::FiniteDifference
                               ? subcell_mesh.number_of_grid_points()
                               : dg_mesh.number_of_grid_points();
  const auto convert = [&](const std::vector<double>& data) {
    if (data.size() % from_points != 0) {
      ERROR("The data of the element " << state->id << " has " << data.size()
                                       << " values, not a multiple of "
                                       << from_points << " grid points");
    }
    const size_t components = data.size() / from_points;
    std::vector<double> result(components * to_points);
    DataVector converted{};
    for (size_t c = 0; c < components; ++c) {
      // A non-owning view of the component
      const DataVector component(
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<double*>(data.data() + c * from_points), from_points);
      if (to == Method::FiniteDifference) {
        fd::project(make_not_null(&converted), component, dg_mesh,
                    subcell_mesh.extents());
      } else {
        fd::reconstruct(make_not_null(&converted), component, dg_mesh,
                        subcell_mesh.extents(), reconstruction_method);
      }
      std::copy(converted.begin(), converted.end(),
                result.begin() + static_cast<std::ptrdiff_t>(c * to_points));
    }
    return result;
  };
  for (auto& data : state->state) {
    data = convert(data);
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
      data = convert(data);
    } else {
      data.assign(data.size() / from_points * to_points, 0.0);
    }
  }
}
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
