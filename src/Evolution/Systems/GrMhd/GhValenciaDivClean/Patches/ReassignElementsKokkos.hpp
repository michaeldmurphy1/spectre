// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdlib>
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
#include "Evolution/DgSubcell/FdPatch/PatchTable.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/RdmpTciData.hpp"
#include "Evolution/DgSubcell/Tags/SubcellOptions.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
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
 * FD patches initially) are evaluated.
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
        db::get<evolution::dg::subcell::fd_patch::Tags::PatchTable<3>>(box);
    const auto may_use_subcell = [&initial_table](const ElementId<3>& id) {
      const auto location = initial_table.location(id);
      return location.has_value() and
             initial_table.method(location->patch) == Method::FiniteDifference;
    };
    if (not alg::any_of(table.element_ids(patch), may_use_subcell)) {
      return {};
    }
    const Method method = table.method(patch);
    const Mesh<3>& dg_mesh = table.dg_mesh(patch);
    const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
        dg_mesh, evolution::dg::auto_number_of_subcell_points_coefficients);
    const size_t points =
        evolution::patches::PatchTable<3>::number_of_points({method, dg_mesh});
    Parallel::device_execution_space().fence();
    const auto states = evolution::patches::with_state<patch_tag>(
        box, [&](const auto&... state) {
          return evolution::patches::export_element_states<3>(
              table.element_ids(patch),
              db::get<evolution::patches::history_tag<DbTagsList>>(box),
              state...);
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
    for (const auto& state : states) {
      if (not may_use_subcell(state.id)) {
        continue;
      }
      Variables<subcell::evolved_tags_on_device> vars(points);
      std::copy(state.state.at(0).begin(), state.state.at(0).end(),
                vars.data());
      typename System::primitive_variables_tag::type prims(points);
      std::copy(state.state.at(1).begin(), state.state.at(1).end(),
                prims.data());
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
      }
    }
    return result;
  }
};

/*!
 * \brief The patch table after the patches are rebuilt (a prototype): the
 * elements that may use subcell are FD if the troubled-cell indicator marks
 * them or one within `SPECTRE_REPATCH_HALO` (default 2) layers of neighbors,
 * and DG otherwise, as far as DG patches support them (see
 * `evolution::dg::subcell::fd_patch::reassign`). With
 * `SPECTRE_REPATCH_TOGGLE_RADIUS`, `ToggleFdElementsOutsideRadius` decides
 * instead (a test).
 */
struct ReassignElements {
  template <typename DbTagsList, typename Metavariables>
  static evolution::patches::PatchTable<3> apply(
      const db::DataBox<DbTagsList>& box,
      const Parallel::GlobalCache<Metavariables>& cache,
      const int array_index) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (std::getenv("SPECTRE_REPATCH_TOGGLE_RADIUS") != nullptr) {
      return ToggleFdElementsOutsideRadius::apply(box, cache, array_index);
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* const halo_text = std::getenv("SPECTRE_REPATCH_HALO");
    const size_t halo =
        halo_text == nullptr ? 2 : static_cast<size_t>(std::atoi(halo_text));
    const auto& initial_table =
        db::get<evolution::dg::subcell::fd_patch::Tags::PatchTable<3>>(box);
    const auto& domain = Parallel::get<domain::Tags::Domain<3>>(cache);
    const auto& refinement =
        db::get<domain::Tags::InitialRefinementLevels<3>>(box);
    // The troubled elements and their halo
    std::unordered_set<ElementId<3>> fd_elements =
        db::get<evolution::patches::Tags::TroubledElements<3>>(box);
    const size_t troubled = fd_elements.size();
    std::unordered_set<ElementId<3>> layer = fd_elements;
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
    // The other elements that may use subcell are held on DG
    std::unordered_set<ElementId<3>> dg_elements{};
    size_t may_use_subcell = 0;
    for (size_t patch = 0; patch < initial_table.number_of_patches(); ++patch) {
      if (initial_table.method(patch) !=
          evolution::patches::Method::FiniteDifference) {
        continue;
      }
      for (const auto& id : initial_table.element_ids(patch)) {
        ++may_use_subcell;
        if (not fd_elements.contains(id)) {
          dg_elements.insert(id);
        }
      }
    }
    auto result = evolution::dg::subcell::fd_patch::reassign(
        initial_table, domain.blocks(), refinement, dg_elements);
    if (array_index == 0) {
      size_t on_dg = 0;
      for (const auto& id : dg_elements) {
        on_dg += result.method(result.location(id)->patch) ==
                         evolution::patches::Method::DiscontinuousGalerkin
                     ? 1
                     : 0;
      }
      Parallel::printf(
          "Repatching: %zu troubled elements, halo %zu; of the %zu elements "
          "that may use subcell, %zu requested on DG, %zu on DG\n",
          troubled, halo, may_use_subcell, dg_elements.size(), on_dg);
    }
    return result;
  }
};
}  // namespace grmhd::GhValenciaDivClean::patches::Actions
#endif  // SPECTRE_KOKKOS
