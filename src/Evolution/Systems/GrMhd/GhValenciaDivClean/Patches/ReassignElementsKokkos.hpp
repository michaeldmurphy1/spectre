// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Patches/PatchTable.hpp"
#include "Evolution/DgSubcell/RdmpTciData.hpp"
#include "Evolution/DgSubcell/SubcellOptions.hpp"
#include "Evolution/DgSubcell/Tags/SubcellOptions.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
#include "Evolution/Patches/PatchGroups.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/RepatchKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Patches/InitializePatchKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TciOnDgGrid.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TciOnFdGrid.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Subcell/SetInitialRdmpData.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Subcell/TciOptions.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace grmhd::GhValenciaDivClean::patches::Actions {
/*!
 * \brief The elements of a GhValenciaDivClean patch that the troubled-cell
 * indicator marks, as the elements on the host evaluate it: on the DG grid
 * (`grmhd::ValenciaDivClean::subcell::TciOnDgGrid`, with the Persson exponent
 * of the subcell options) for the elements of DG patches, and on the FD grid
 * (`grmhd::ValenciaDivClean::subcell::TciOnFdGrid`, with the exponent plus 1)
 * for those of FD patches. Only the elements that may use subcell (those in
 * FD patches initially) are evaluated. An element whose state the patch keeps
 * on the grid of the other method is evaluated there (see
 * `evolution::patches::Tags::StatesOnOtherGrid`, e.g. the initial data on the
 * FD grid of an element that starts on DG, see `InitializePatch`).
 *
 * \details A prototype for rebuilding the patches as elements change between
 * DG and FD (see `evolution::patches::Actions::SendTroubledElements`). The
 * RDMP check uses the element's own data in place of that of the last step,
 * so it doesn't mark anything: the Persson and the other checks decide.
 */
template <typename OrderedListOfPrimitiveRecoverySchemes>
struct TroubledCellIndicator {
  using patch_tag = Tags::Patch<OrderedListOfPrimitiveRecoverySchemes>;

  template <typename DbTagsList, typename Metavariables>
  static std::vector<ElementId<3>> apply(
      const db::DataBox<DbTagsList>& box,
      const Parallel::GlobalCache<Metavariables>& cache,
      const int array_index) {
    using evolution::patches::Method;
    const auto patch = static_cast<size_t>(array_index);
    const auto& table =
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(box);
    // Only the elements that may use subcell (those of FD patches initially)
    const auto& initial_table =
        db::get<evolution::dg::subcell::patches::Tags::PatchTable<3>>(box);
    const auto may_use_subcell = [&initial_table](const ElementId<3>& id) {
      return detail::may_use_subcell(initial_table, id);
    };
    if (not alg::any_of(table.element_ids(patch), may_use_subcell)) {
      return {};
    }
    const Method patch_method = table.method(patch);
    const Mesh<3>& dg_mesh = table.dg_mesh(patch);
    const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
        dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
    const auto& states_on_other_grid =
        db::get<evolution::patches::Tags::StatesOnOtherGrid<3>>(box);
    Parallel::device_execution_space().fence();
    // The indicator only needs the state, not the time stepper history
    const auto states = evolution::patches::with_state<patch_tag>(
        box, [&](const auto&... state) {
          return evolution::patches::export_element_batches<3>(
              table.element_ids(patch), state...);
        });
    const auto& eos = db::get<hydro::Tags::GrmhdEquationOfState>(box);
    const auto& tci_options =
        Parallel::get<grmhd::ValenciaDivClean::subcell::Tags::TciOptions>(
            cache);
    const auto& subcell_options =
        db::get<evolution::dg::subcell::Tags::SubcellOptions<3>>(box);
    const auto& primitive_options =
        db::get<ValenciaDivClean::Tags::PrimitiveFromConservativeOptions>(box);
    std::vector<ElementId<3>> result{};
    // The number of troubled elements by the status of the indicator
    std::map<int, size_t> statuses{};
    for (const auto& state : states) {
      if (not may_use_subcell(state.id)) {
        continue;
      }
      const auto on_other_grid = states_on_other_grid.find(state.id);
      const bool other_grid = on_other_grid != states_on_other_grid.end();
      Method method = patch_method;
      if (other_grid) {
        method = patch_method == Method::FiniteDifference
                     ? Method::DiscontinuousGalerkin
                     : Method::FiniteDifference;
      }
      const auto& data = other_grid ? on_other_grid->second : state.state;
      const size_t points = evolution::patches::PatchTable<3>::number_of_points(
          {.method = method, .dg_mesh = dg_mesh});
      Variables<subcell::evolved_tags_on_device> vars(points);
      typename System::primitive_variables_tag::type prims(points);
      if (data.at(0).size() != vars.size() or
          data.at(1).size() != prims.size()) {
        ERROR("The state of the element "
              << state.id << " has " << data.at(0).size() << " and "
              << data.at(1).size() << " values instead of " << vars.size()
              << " and " << prims.size());
      }
      std::copy(data.at(0).begin(), data.at(0).end(), vars.data());
      std::copy(data.at(1).begin(), data.at(1).end(), prims.data());
      const auto& tilde_d = get<ValenciaDivClean::Tags::TildeD>(vars);
      const auto& tilde_ye = get<ValenciaDivClean::Tags::TildeYe>(vars);
      const auto& tilde_tau = get<ValenciaDivClean::Tags::TildeTau>(vars);
      const auto& tilde_b = get<ValenciaDivClean::Tags::TildeB<>>(vars);
      evolution::dg::subcell::RdmpTciData own_rdmp_data{};
      ValenciaDivClean::subcell::SetInitialRdmpData::apply(
          make_not_null(&own_rdmp_data), tilde_d, tilde_ye, tilde_tau, tilde_b,
          method == Method::FiniteDifference
              ? evolution::dg::subcell::ActiveGrid::Subcell
              : evolution::dg::subcell::ActiveGrid::Dg,
          dg_mesh, subcell_mesh);
      int tci_status = 0;
      if (method == Method::DiscontinuousGalerkin) {
        const auto spatial_metric = gr::spatial_metric(
            get<gr::Tags::SpacetimeMetric<DataVector, 3>>(vars));
        const auto [det_spatial_metric, inverse_spatial_metric] =
            determinant_and_inverse(spatial_metric);
        const Scalar<DataVector> sqrt_det_spatial_metric{
            sqrt(get(det_spatial_metric))};
        tci_status = std::get<0>(
            subcell::TciOnDgGrid<
                tmpl::front<OrderedListOfPrimitiveRecoverySchemes>>::
                apply(make_not_null(&prims), tilde_d, tilde_ye, tilde_tau,
                      get<ValenciaDivClean::Tags::TildeS<>>(vars), tilde_b,
                      get<ValenciaDivClean::Tags::TildePhi>(vars),
                      spatial_metric, inverse_spatial_metric,
                      sqrt_det_spatial_metric, eos, dg_mesh, subcell_mesh,
                      own_rdmp_data, tci_options, subcell_options,
                      primitive_options, subcell_options.persson_exponent(),
                      false));
      } else {
        tci_status = std::get<0>(subcell::TciOnFdGrid::apply(
            tilde_d, tilde_ye, tilde_tau, tilde_b,
            get<hydro::Tags::RestMassDensity<DataVector>>(prims),
            get<hydro::Tags::Pressure<DataVector>>(prims), false, dg_mesh,
            subcell_mesh, own_rdmp_data, tci_options, subcell_options,
            subcell_options.persson_exponent() + 1.0, false));
      }
      if (tci_status != 0) {
        result.push_back(state.id);
        ++statuses[tci_status];
      }
    }
    if (not statuses.empty()) {
      std::stringstream counts{};
      for (const auto& [status, count] : statuses) {
        counts << " " << status << ": " << count;
      }
      Parallel::printf("TCI of patch %zu (%s): troubled by status%s\n", patch,
                       get_output(patch_method), counts.str());
    }
    return result;
  }
};

/*!
 * \brief The patch table after the patches are rebuilt (a prototype), with
 * the troubled-cell decisions of the elements that may use subcell as the
 * elements on the host make them (see `evolution::dg::subcell::Actions::
 * TciAndRollback` and `TciAndSwitchToDg`):
 *
 * - An element on DG is troubled if the indicator marks it.
 * - An element on FD keeps the decision with which it went to FD
 *   (`Tags::FdElementDecisions`) until `MinTciCallsAfterRollback` times
 *   `NumberOfStepsBetweenTciCalls` slabs have passed since then (one step
 *   per slab), as an element on the host only evaluates the indicator on the
 *   FD grid after as many steps. Then it is troubled if the indicator marks
 *   it.
 * - The elements within `SPECTRE_REPATCH_HALO` (default 2) layers of
 *   neighbors of a troubled element are FD (on the host, `UseHalo` is one
 *   layer), as are the elements on FD that don't evaluate the indicator yet.
 *   The others are DG, as far as DG patches support them (see
 *   `evolution::dg::subcell::patches::reassign`).
 *
 * Before the evolution (the first rebuild) all elements evaluate the
 * indicator. The elements that start in FD patches without it went to FD at
 * slab 0 with a nonzero decision. With `SPECTRE_REPATCH_TOGGLE_RADIUS`,
 * `ToggleFdElementsOutsideRadius` decides instead (a test).
 */
struct ReassignElements {
  template <typename DbTagsList, typename Metavariables>
  static evolution::patches::PatchTable<3> apply(
      const gsl::not_null<db::DataBox<DbTagsList>*> box,
      const Parallel::GlobalCache<Metavariables>& cache,
      const int array_index) {
    if (evolution::patches::group_dg_patches()) {
      ERROR(
          "Groups of patches (SPECTRE_GROUP_DG_PATCHES) don't support "
          "repatching yet");
    }
    using evolution::patches::Method;
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (std::getenv("SPECTRE_REPATCH_TOGGLE_RADIUS") != nullptr) {
      return ToggleFdElementsOutsideRadius::apply(*box, cache, array_index);
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* const halo_text = std::getenv("SPECTRE_REPATCH_HALO");
    const size_t halo =
        halo_text == nullptr
            ? 2
            : static_cast<size_t>(std::strtol(halo_text, nullptr, 10));
    const auto& initial_table =
        db::get<evolution::dg::subcell::patches::Tags::PatchTable<3>>(*box);
    const auto& current_table =
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(*box);
    const auto& domain = Parallel::get<domain::Tags::Domain<3>>(cache);
    const auto& refinement =
        db::get<domain::Tags::InitialRefinementLevels<3>>(*box);
    const auto& subcell_options =
        db::get<evolution::dg::subcell::Tags::SubcellOptions<3>>(*box);
    const auto& marked =
        db::get<evolution::patches::Tags::TroubledElements<3>>(*box);
    const auto& decisions = db::get<Tags::FdElementDecisions>(*box);
    // The slab of the rebuild (the time step isn't set before the evolution).
    // Before the evolution, all elements evaluate the indicator, as the
    // elements on the host evaluate it on their initial grid (see
    // `evolution::dg::subcell::Actions::ComputeAndSendTciOnInitialGrid`).
    const bool initial =
        db::get<evolution::patches::Tags::NumberOfRepatches>(*box) == 0;
    const int64_t slab =
        initial ? 0 : db::get<::Tags::TimeStepId>(*box).slab_number();
    const auto steps_before_fd_tci = static_cast<int64_t>(
        subcell_options.min_tci_calls_after_rollback() *
        subcell_options.number_of_steps_between_tci_calls());
    // The decision of each element that may use subcell, and the elements on
    // FD that don't evaluate the indicator yet
    std::unordered_map<ElementId<3>, int> decision{};
    std::unordered_set<ElementId<3>> held_on_fd{};
    size_t may_use_subcell = 0;
    for (size_t patch = 0; patch < initial_table.number_of_patches(); ++patch) {
      if (initial_table.method(patch) != Method::FiniteDifference) {
        continue;
      }
      for (const auto& id : initial_table.element_ids(patch)) {
        ++may_use_subcell;
        const bool on_fd =
            current_table.method(current_table.location(id).patch) ==
            Method::FiniteDifference;
        const int marked_decision = marked.contains(id) ? 1 : 0;
        if (not on_fd) {
          decision[id] = marked_decision;
          continue;
        }
        const auto record = decisions.find(id);
        const auto [fd_since, fd_decision] = record == decisions.end()
                                                 ? std::pair<int64_t, int>{0, 1}
                                                 : record->second;
        if (initial or slab - fd_since >= steps_before_fd_tci) {
          decision[id] = marked_decision;
        } else {
          decision[id] = fd_decision;
          held_on_fd.insert(id);
        }
      }
    }
    // The troubled elements and their halo
    std::unordered_set<ElementId<3>> fd_elements = held_on_fd;
    std::unordered_set<ElementId<3>> layer{};
    for (const auto& [id, element_decision] : decision) {
      if (element_decision != 0) {
        fd_elements.insert(id);
        layer.insert(id);
      }
    }
    const size_t troubled = layer.size();
    for (size_t i = 0; i < halo; ++i) {
      std::unordered_set<ElementId<3>> next_layer{};
      for (const auto& id : layer) {
        const Element<3> element =
            domain::create_initial_element(id, domain.blocks(), refinement);
        for (const auto& [direction, neighbors] : element.neighbors()) {
          for (const auto& neighbor : neighbors.ids()) {
            if (fd_elements.insert(neighbor).second) {
              next_layer.insert(neighbor);
            }
          }
        }
      }
      layer = std::move(next_layer);
    }
    std::unordered_set<ElementId<3>> dg_elements{};
    for (const auto& [id, element_decision] : decision) {
      if (not fd_elements.contains(id)) {
        dg_elements.insert(id);
      }
    }
    auto result = evolution::dg::subcell::patches::reassign(
        initial_table, domain.blocks(), refinement, dg_elements);
    // The elements that go to FD keep their decision from now on
    size_t on_dg = 0;
    db::mutate<Tags::FdElementDecisions>(
        [&](const auto fd_element_decisions) {
          std::unordered_map<ElementId<3>, std::pair<int64_t, int>> updated{};
          for (const auto& [id, element_decision] : decision) {
            if (result.method(result.location(id).patch) !=
                Method::FiniteDifference) {
              ++on_dg;
              continue;
            }
            const auto record = fd_element_decisions->find(id);
            const bool was_on_fd =
                current_table.method(current_table.location(id).patch) ==
                Method::FiniteDifference;
            if (was_on_fd and record != fd_element_decisions->end()) {
              updated[id] = {record->second.first, element_decision};
            } else {
              updated[id] = {was_on_fd ? 0 : slab, element_decision};
            }
          }
          *fd_element_decisions = std::move(updated);
        },
        box);
    if (array_index == 0) {
      Parallel::printf(
          "Repatching at slab %lld: %zu troubled elements (%zu on FD not "
          "evaluating the indicator before slab %lld after they went to FD), "
          "halo %zu; of the %zu elements that may use subcell, %zu requested "
          "on DG, %zu on DG\n",
          static_cast<long long>(slab), troubled, held_on_fd.size(),
          static_cast<long long>(steps_before_fd_tci), halo, may_use_subcell,
          dg_elements.size(), on_dg);
    }
    return result;
  }
};

/*!
 * \brief How the GhValenciaDivClean patches are rebuilt as elements change
 * between DG and FD (a prototype, see
 * `evolution::patches::Actions::SendTroubledElements`): the elements that
 * `TroubledCellIndicator` marks, and the table of `ReassignElements`.
 *
 * \details With the environment variable `SPECTRE_REPATCH_INITIAL` the
 * patches are rebuilt from the troubled-cell indicator of the initial data
 * before the evolution, as the elements on the host start (see
 * `detail::repatches_initially()`). With `SPECTRE_REPATCH_START_ON_DG` the
 * elements that may use subcell start on DG instead of FD (see
 * `detail::starts_on_dg()`).
 */
template <typename OrderedListOfPrimitiveRecoverySchemes>
struct Repatching {
  static bool repatch_initially() { return detail::repatches_initially(); }

  template <typename DbTagsList, typename Metavariables>
  static std::vector<ElementId<3>> troubled_elements(
      const db::DataBox<DbTagsList>& box,
      const Parallel::GlobalCache<Metavariables>& cache,
      const int array_index) {
    return TroubledCellIndicator<OrderedListOfPrimitiveRecoverySchemes>::apply(
        box, cache, array_index);
  }

  template <typename DbTagsList, typename Metavariables>
  static evolution::patches::PatchTable<3> next_table(
      const gsl::not_null<db::DataBox<DbTagsList>*> box,
      const Parallel::GlobalCache<Metavariables>& cache,
      const int array_index) {
    return ReassignElements::apply(box, cache, array_index);
  }
};
}  // namespace grmhd::GhValenciaDivClean::patches::Actions
#endif  // SPECTRE_KOKKOS
