// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Block.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Creators/Tags/ExternalBoundaryConditions.hpp"
#include "Domain/Creators/Tags/InitialExtents.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Domain.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/BoundaryCorrectionTags.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Patches/CheckOptions.hpp"
#include "Evolution/DgSubcell/Patches/ConvertElementStateKokkos.hpp"
#include "Evolution/DgSubcell/Patches/PatchTable.hpp"
#include "Evolution/DgSubcell/Tags/Coordinates.hpp"
#include "Evolution/DgSubcell/Tags/Jacobians.hpp"
#include "Evolution/DgSubcell/Tags/SubcellOptions.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/SpectralFilters.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Initialization/InitialData.hpp"
#include "Evolution/Patches/ChangeFixedLtsRatio.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/ElementStatesKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/LocalTimeStepping.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/PatchVariantKokkos.hpp"
#include "Evolution/Patches/PrepareExchangeKokkos.hpp"
#include "Evolution/Patches/RepatchKokkos.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Actions/SetInitialData.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Gauges.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/SetPiAndPhiFromConstraints.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Tags/GaugeCondition.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Actions/SetInitialData.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/AllSolutions.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/PatchKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FdPatch/PatchKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Tag.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Patches/ElementVariablesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FixConservatives.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PrimitiveFromConservative.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PrimitiveFromConservativeOptions.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Evolution/TypeTraits.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "Evolution/VariableFixing/LimitLorentzFactor.hpp"
#include "Evolution/VariableFixing/Tags.hpp"
#include "IO/Importers/Actions/ReadVolumeData.hpp"
#include "IO/Importers/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Tags/Formulation.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Tag.hpp"
#include "NumericalAlgorithms/Spectral/CollocationPoints.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Info.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ConstraintDampingTags.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Time/LtsMode.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/Tags/DeviceHistoryEvolvedVariablesKokkos.hpp"
#include "Time/Tags/FixedLtsRatio.hpp"
#include "Time/Tags/LtsMode.hpp"
#include "Time/Tags/StepperErrorEstimatesEnabled.hpp"
#include "Time/Tags/StepperErrorTolerancesCompute.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Tags/VariableOrderAlgorithm.hpp"
#include "Time/Time.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/FileSystem.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// The GhValenciaDivClean system in patches of either method (see
/// `evolution::patches`)
namespace grmhd::GhValenciaDivClean::patches {
/// A GhValenciaDivClean patch of FD elements (`fd_patch::Patch`) or of DG
/// elements (`dg_patch::Patch`), depending on the method of the patch in the
/// patch table
template <typename OrderedListOfPrimitiveRecoverySchemes>
using Patch = evolution::patches::PatchVariant<
    fd_patch::Patch<OrderedListOfPrimitiveRecoverySchemes>,
    dg_patch::Patch<OrderedListOfPrimitiveRecoverySchemes>>;

namespace Tags {
/// The GhValenciaDivClean patch of an `evolution::patches::PatchElementArray`
/// member
template <typename OrderedListOfPrimitiveRecoverySchemes>
struct Patch : db::SimpleTag {
  using type = patches::Patch<OrderedListOfPrimitiveRecoverySchemes>;
};

/// The processor (PE) of each patch, as `evolution::patches::PatchElementArray`
/// placed them (see `evolution::patches::PatchTable::procs()`), which decides
/// which neighbor patches exchange data in device memory. Kept in the DataBox
/// for restarts from checkpoints, which don't restore the
/// `Parallel::ResourceInfo` that placed the patches.
struct PatchProcs : db::SimpleTag {
  using type = std::vector<size_t>;
};

/// For each element that may use subcell and is in an FD patch, the slab at
/// which it went to FD and the troubled-cell decision it has since (nonzero if
/// the indicator marked it, zero if it is FD as a neighbor of a troubled
/// element), as an element on the host keeps its `TciDecision` until it
/// evaluates the indicator on the FD grid again (see
/// `Actions::ReassignElements`). The same in every patch.
struct FdElementDecisions : db::SimpleTag {
  using type = std::unordered_map<ElementId<3>, std::pair<int64_t, int>>;
};
}  // namespace Tags

namespace detail {
// ERRORs if the options ask for something that patches of either method don't
// support
template <typename DbTagsList, typename Metavariables>
void check_options(const db::DataBox<DbTagsList>& box,
                   const Parallel::GlobalCache<Metavariables>& cache) {
  evolution::dg::subcell::patches::check_options(box, cache);
  // ERRORs for gauges the device doesn't support
  (void)gh::gauges::gauge_on_device(
      db::get<gh::gauges::Tags::GaugeCondition>(box));
  // With control systems, the DG elements shorten their steps for the
  // measurements if the time stepper isn't monotonic
  // (`control_system::Actions::LimitTimeStep`), which the patches don't, so
  // they would step differently
  if constexpr (Metavariables::use_control_systems) {
    if (not db::get<::Tags::TimeStepper<TimeStepper>>(box).monotonic()) {
      ERROR(
          "Patches with control systems need a monotonic time stepper "
          "(e.g. AdamsMoultonPcMonotonic), but got "
          << pretty_type::get_runtime_type_name(
                 db::get<::Tags::TimeStepper<TimeStepper>>(box)));
    }
  }
}

// ERRORs if the options ask for something that DG patches don't support
template <typename DbTagsList>
void check_dg_options(const db::DataBox<DbTagsList>& box) {
  if (db::get<::dg::Tags::Formulation>(box) !=
      ::dg::Formulation::StrongInertial) {
    ERROR("DG patches only support the StrongInertial formulation, but got "
          << db::get<::dg::Tags::Formulation>(box));
  }
}

// The spectral filter of each element of the DG patch `patch` (in slot order),
// as `evolution::dg::Initialization::SpectralFilters` chooses it
template <typename DbTagsList>
std::vector<std::unique_ptr<
    Filters::Filter<3, typename System::variables_tag::tags_list>>>
element_filters(const db::DataBox<DbTagsList>& box,
                const evolution::patches::PatchTable<3>& patch_table,
                const size_t patch) {
  const auto& domain = db::get<domain::Tags::Domain<3>>(box);
  std::vector<std::unique_ptr<
      Filters::Filter<3, typename System::variables_tag::tags_list>>>
      result{};
  const auto& element_ids = patch_table.element_ids(patch);
  for (size_t slot = 0; slot < element_ids.size(); ++slot) {
    evolution::dg::Initialization::
        SpectralFilters<3, typename System::variables_tag::tags_list>::apply(
            make_not_null(&result.emplace_back()),
            db::get<Filters::Tags::SpectralFilters<
                3, typename System::variables_tag::tags_list>>(box),
            domain::create_initial_element(
                element_ids[slot], domain.blocks(),
                db::get<domain::Tags::InitialRefinementLevels<3>>(box)),
            patch_table.dg_mesh(patch, slot));
  }
  return result;
}

// The tolerances of the error estimates of the time stepper that the step
// choosers of the events at slabs need, as
// `::Tags::StepperErrorTolerancesCompute` gives them to an element (patches
// have no `::Tags::LtsStepChoosers`, see
// `evolution::patches::ChangeStepSizeCacheTag`)
// (The variables tag is a template parameter: nvcc's front end garbles
// `typeid` of the non-dependent tag in the template.)
template <typename DbTagsList,
          typename VariablesTag = typename System::variables_tag>
StepperErrorTolerances stepper_error_tolerances(
    const db::DataBox<DbTagsList>& box) {
  using events_tag =
      ::Tags::EventsAndTriggers<::Triggers::WhenToCheck::AtSlabs>;
  StepperErrorTolerances result{};
  ::Tags::StepperErrorTolerancesCompute_detail::function(
      make_not_null(&result), db::get<events_tag>(box), {},
      db::get<::Tags::TimeStepper<TimeStepper>>(box),
      db::get<::Tags::VariableOrderAlgorithm>(box), typeid(VariablesTag));
  return result;
}

// The patch of the `evolution::patches::PatchElementArray` member `array_index`
// in the `patch_table`, of the method of the patch there, with the geometry at
// `::Tags::Time`, which estimates the errors of the time stepper that the step
// choosers need (see `stepper_error_tolerances()`)
template <typename OrderedListOfPrimitiveRecoverySchemes, typename DbTagsList,
          typename Metavariables>
Patch<OrderedListOfPrimitiveRecoverySchemes> make_patch(
    const db::DataBox<DbTagsList>& box,
    const Parallel::GlobalCache<Metavariables>& cache, const int array_index,
    const evolution::patches::PatchTable<3>& patch_table) {
  check_options(box, cache);
  evolution::patches::check_local_time_stepping(
      db::get<::Tags::LtsMode>(box),
      db::get<::Tags::TimeStepper<TimeStepper>>(box), patch_table);
  const auto patch = static_cast<size_t>(array_index);
  const auto& procs = db::get<Tags::PatchProcs>(box);
  if (procs.size() != patch_table.number_of_patches()) {
    ERROR("There are processors of " << procs.size() << " patches instead of "
                                     << patch_table.number_of_patches());
  }
  if (procs[patch] != Parallel::my_proc<size_t>(cache)) {
    ERROR("Patch " << patch << " is on processor "
                   << Parallel::my_proc<size_t>(cache) << " instead of "
                   << procs[patch]
                   << ". Restarts from checkpoints must use the same "
                      "processors and nodes.");
  }
  // E.g. after `RebuildFromElementStates`
  evolution::patches::prepare_exchange(patch, procs, cache);
  const std::array<const ConstraintDamping::DampingFunction<3, Frame::Grid>*, 3>
      damping_functions{
          &db::get<gh::Tags::DampingFunctionGamma0<3, Frame::Grid>>(box),
          &db::get<gh::Tags::DampingFunctionGamma1<3, Frame::Grid>>(box),
          &db::get<gh::Tags::DampingFunctionGamma2<3, Frame::Grid>>(box)};
  const auto gauge = gh::gauges::gauge_on_device(
      db::get<gh::gauges::Tags::GaugeCondition>(box));
  const auto with_tolerances =
      [&box](Patch<OrderedListOfPrimitiveRecoverySchemes> result) {
        result.set_stepper_error_tolerances(stepper_error_tolerances(box));
        return result;
      };
  if (patch_table.method(patch) ==
      evolution::patches::Method::DiscontinuousGalerkin) {
    check_dg_options(box);
    return with_tolerances(Patch<OrderedListOfPrimitiveRecoverySchemes>{
        dg_patch::Patch<OrderedListOfPrimitiveRecoverySchemes>{
            Parallel::device_execution_space(),
            db::get<domain::Tags::Domain<3>>(box),
            patch_table,
            patch,
            db::get<domain::Tags::InitialRefinementLevels<3>>(box),
            db::get<domain::Tags::InitialExtents<3>>(box),
            db::get<evolution::dg::Tags::Quadrature>(box),
            db::get<::Tags::Time>(box),
            Parallel::get<domain::Tags::FunctionsOfTime>(cache),
            db::get<fd::Tags::Reconstructor<System>>(box),
            db::get<evolution::dg::subcell::Tags::SubcellOptions<3>>(box)
                .reconstruction_method(),
            db::get<evolution::Tags::BoundaryCorrection>(box),
            db::get<hydro::Tags::GrmhdEquationOfState>(box),
            db::get<::Tags::VariableFixer<VariableFixing::FixToAtmosphere<3>>>(
                box),
            db::get<::Tags::VariableFixer<VariableFixing::LimitLorentzFactor>>(
                box),
            db::get<::Tags::VariableFixer<ValenciaDivClean::FixConservatives>>(
                box),
            db::get<ValenciaDivClean::Tags::PrimitiveFromConservativeOptions>(
                box),
            db::get<ValenciaDivClean::Tags::ConstraintDampingParameter>(box),
            damping_functions,
            gauge,
            element_filters(box, patch_table, patch),
            Parallel::get<domain::Tags::ExternalBoundaryConditions<3>>(
                cache)}});
  }
  return with_tolerances(Patch<OrderedListOfPrimitiveRecoverySchemes>{
      fd_patch::Patch<OrderedListOfPrimitiveRecoverySchemes>{
          Parallel::device_execution_space(),
          db::get<domain::Tags::Domain<3>>(box), patch_table, patch,
          db::get<domain::Tags::InitialRefinementLevels<3>>(box),
          db::get<::Tags::Time>(box),
          Parallel::get<domain::Tags::FunctionsOfTime>(cache),
          db::get<fd::Tags::Reconstructor<System>>(box),
          db::get<evolution::Tags::BoundaryCorrection>(box),
          db::get<hydro::Tags::GrmhdEquationOfState>(box),
          db::get<::Tags::VariableFixer<VariableFixing::FixToAtmosphere<3>>>(
              box),
          db::get<::Tags::VariableFixer<VariableFixing::LimitLorentzFactor>>(
              box),
          db::get<::Tags::VariableFixer<ValenciaDivClean::FixConservatives>>(
              box),
          db::get<ValenciaDivClean::Tags::PrimitiveFromConservativeOptions>(
              box),
          db::get<ValenciaDivClean::Tags::ConstraintDampingParameter>(box),
          damping_functions, gauge,
          db::get<fd::Tags::FilterOptions>(box).spacetime_dissipation}});
}

// Recovers the primitive variables of an element that changed between DG and
// FD (see `RebuildFromElementStates`) from its converted conserved variables,
// with the converted pressure as the initial guess, as an element on the host
// does after it switches (`subcell::ResizeAndComputePrims`,
// `subcell::PrimsAfterRollback`)
template <typename OrderedListOfPrimitiveRecoverySchemes>
void recover_primitives(
    const gsl::not_null<evolution::patches::ElementState<3>*> state,
    const size_t number_of_grid_points,
    const EquationsOfState::EquationOfState<true, 3>& eos,
    const ValenciaDivClean::PrimitiveFromConservativeOptions& options) {
  using EvolvedVariables = typename System::variables_tag::type;
  using PrimitiveVariables = typename System::primitive_variables_tag::type;
  auto& evolved_data = state->state.at(0);
  auto& primitive_data = state->state.at(1);
  if (evolved_data.size() !=
          number_of_grid_points *
              EvolvedVariables::number_of_independent_components or
      primitive_data.size() !=
          number_of_grid_points *
              PrimitiveVariables::number_of_independent_components) {
    ERROR("The state of the element " << state->id << " doesn't have "
                                      << number_of_grid_points
                                      << " grid points");
  }
  // Non-owning views of the data
  const EvolvedVariables vars(evolved_data.data(), evolved_data.size());
  PrimitiveVariables prims(primitive_data.data(), primitive_data.size());
  const auto spatial_metric =
      gr::spatial_metric(get<gr::Tags::SpacetimeMetric<DataVector, 3>>(vars));
  const auto [det_spatial_metric, inverse_spatial_metric] =
      determinant_and_inverse(spatial_metric);
  const Scalar<DataVector> sqrt_det_spatial_metric{
      sqrt(get(det_spatial_metric))};
  ValenciaDivClean::PrimitiveFromConservative<
      OrderedListOfPrimitiveRecoverySchemes>::
      template apply<true>(
          make_not_null(&get<hydro::Tags::RestMassDensity<DataVector>>(prims)),
          make_not_null(&get<hydro::Tags::ElectronFraction<DataVector>>(prims)),
          make_not_null(
              &get<hydro::Tags::SpecificInternalEnergy<DataVector>>(prims)),
          make_not_null(
              &get<hydro::Tags::SpatialVelocity<DataVector, 3>>(prims)),
          make_not_null(&get<hydro::Tags::MagneticField<DataVector, 3>>(prims)),
          make_not_null(
              &get<hydro::Tags::DivergenceCleaningField<DataVector>>(prims)),
          make_not_null(&get<hydro::Tags::LorentzFactor<DataVector>>(prims)),
          make_not_null(&get<hydro::Tags::Pressure<DataVector>>(prims)),
          make_not_null(&get<hydro::Tags::Temperature<DataVector>>(prims)),
          get<ValenciaDivClean::Tags::TildeD>(vars),
          get<ValenciaDivClean::Tags::TildeYe>(vars),
          get<ValenciaDivClean::Tags::TildeTau>(vars),
          get<ValenciaDivClean::Tags::TildeS<>>(vars),
          get<ValenciaDivClean::Tags::TildeB<>>(vars),
          get<ValenciaDivClean::Tags::TildePhi>(vars), spatial_metric,
          inverse_spatial_metric, sqrt_det_spatial_metric, eos, options);
}

// Whether the elements that may use subcell start in DG patches, to be rebuilt
// as the troubled-cell indicator decides before the evolution (a prototype,
// see `Actions::Repatching`): with the environment variable
// `SPECTRE_REPATCH_START_ON_DG`. As the elements on the host, they start from
// the initial data on the FD grid (see `fd_initial_state`), which the host
// keeps until the rebuild: the indicator evaluates it, and the elements that
// stay on DG get its reconstruction. This saves the device memory of starting
// them all on FD.
inline bool starts_on_dg() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  return std::getenv("SPECTRE_REPATCH_START_ON_DG") != nullptr;
}

// Whether the patches are rebuilt as the troubled-cell indicator decides
// before the evolution (a prototype, see `Actions::Repatching`): with the
// environment variable `SPECTRE_REPATCH_INITIAL`, the elements that may use
// subcell start on FD and those that the indicator doesn't mark (or their
// neighbors) move to DG, as the elements on the host do initially (see
// `evolution::dg::subcell::Actions::SetInitialGridFromTciData`), or if they
// start on DG (see `starts_on_dg()`)
inline bool repatches_initially() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  return std::getenv("SPECTRE_REPATCH_INITIAL") != nullptr or starts_on_dg();
}

// The patch table at the start: the `initial_table` (with the elements that
// may use subcell in FD patches), or with them on DG as far as DG patches
// support them (see `evolution::dg::subcell::patches::reassign`) if they
// start on DG (see `starts_on_dg()`)
inline evolution::patches::PatchTable<3> starting_table(
    const evolution::patches::PatchTable<3>& initial_table,
    const Domain<3>& domain,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const bool print) {
  if (not starts_on_dg()) {
    return initial_table;
  }
  std::unordered_set<ElementId<3>> dg_elements{};
  for (size_t patch = 0; patch < initial_table.number_of_patches(); ++patch) {
    if (initial_table.method(patch) ==
        evolution::patches::Method::FiniteDifference) {
      dg_elements.insert(initial_table.element_ids(patch).begin(),
                         initial_table.element_ids(patch).end());
    }
  }
  auto result = evolution::dg::subcell::patches::reassign(
      initial_table, domain.blocks(), initial_refinement_levels, dg_elements);
  if (print) {
    size_t on_dg = 0;
    for (const auto& id : dg_elements) {
      on_dg += result.method(result.location(id).patch) ==
                       evolution::patches::Method::DiscontinuousGalerkin
                   ? 1
                   : 0;
    }
    Parallel::printf(
        "Starting on DG: %zu of the %zu elements that may use subcell\n", on_dg,
        dg_elements.size());
  }
  return result;
}

// Whether the element `id` may use subcell, i.e. is in an FD patch of the
// `initial_table` (see `evolution::dg::subcell::patches::Tags::PatchTable`)
inline bool may_use_subcell(
    const evolution::patches::PatchTable<3>& initial_table,
    const ElementId<3>& id) {
  return initial_table.method(initial_table.location(id).patch) ==
         evolution::patches::Method::FiniteDifference;
}

// Prints the kind, size, cost, partition and place of the patch, with the
// thread of its processor (whose CUDA calls profilers attribute to it, e.g.
// to tell the kernels of the patches apart)
template <typename Metavariables>
void print_patch(const evolution::patches::PatchTable<3>& patch_table,
                 const Parallel::GlobalCache<Metavariables>& cache,
                 const int array_index) {
  using Kind = evolution::patches::PatchTable<3>::Kind;
  const auto patch = static_cast<size_t>(array_index);
  const size_t number_of_elements = patch_table.element_ids(patch).size();
  if (patch_table.has_several_meshes(patch)) {
    size_t points = 0;
    std::vector<Mesh<3>> meshes{};
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      const Mesh<3>& mesh = patch_table.dg_mesh(patch, slot);
      points += mesh.number_of_grid_points();
      if (meshes.empty() or meshes.back() != mesh) {
        meshes.push_back(mesh);
      }
    }
    Parallel::printf(
        "Patch %zu: %s, %zu DG meshes, %zu elements, %zu points, partition "
        "%zu, proc %zu, node %zu\n",
        patch, get_output(patch_table.method(patch)), meshes.size(),
        number_of_elements, points, patch_table.partition(patch),
        Parallel::my_proc<size_t>(cache), Parallel::my_node<size_t>(cache));
    return;
  }
  const Kind kind{patch_table.method(patch), patch_table.dg_mesh(patch)};
  const auto& extents = kind.dg_mesh.extents();
#ifdef __linux__
  const long thread = static_cast<long>(gettid());
#else
  const long thread = -1;
#endif
  Parallel::printf(
      "Patch %zu: %s, DG mesh %zux%zux%zu, %zu elements, %zu points, cost "
      "%.4g, partition %zu, proc %zu, node %zu, thread %ld\n",
      patch, get_output(kind.method), extents[0], extents[1], extents[2],
      number_of_elements,
      number_of_elements *
          evolution::patches::PatchTable<3>::number_of_points(kind),
      static_cast<double>(number_of_elements) *
          evolution::patches::PatchTable<3>::cost(kind),
      patch_table.partition(patch), Parallel::my_proc<size_t>(cache),
      Parallel::my_node<size_t>(cache), thread);
}

// The points at which the host sets the initial data of (some of) the
// elements of a patch, as an element on the host sets it on its active grid:
// the cell centers of FD patches and the DG grid of DG patches (or the cell
// centers of elements that start on DG, see `starts_on_dg()`). For each
// element, its slot in the patch, the inertial coordinates and the logical to
// inertial inverse Jacobian.
using initial_data_geometry_tags = tmpl::list<
    domain::Tags::Coordinates<3, Frame::Inertial>,
    domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>>;
struct InitialDataGrid {
  Mesh<3> mesh;
  std::vector<size_t> slots;
  std::vector<Variables<initial_data_geometry_tags>> geometry;
};

// The cell centers, with the geometry that the subcell compute tags of an
// element give (evaluated on the device if the mesh moves)
template <typename OrderedListOfPrimitiveRecoverySchemes>
InitialDataGrid initial_data_grid(
    const fd_patch::Patch<OrderedListOfPrimitiveRecoverySchemes>& patch,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time) {
  const auto& patch_elements = patch.patch_elements();
  patch.prepare_element_boxes(Parallel::device_execution_space(), time,
                              functions_of_time);
  InitialDataGrid result{
      .mesh = patch_elements.subcell_mesh(), .slots = {}, .geometry = {}};
  for (size_t slot = 0; slot < patch_elements.number_of_elements(); ++slot) {
    result.slots.push_back(slot);
    const auto cell_geometry = patch_elements.host_inertial_cell_geometry(slot);
    auto& geometry =
        result.geometry.emplace_back(result.mesh.number_of_grid_points());
    get<domain::Tags::Coordinates<3, Frame::Inertial>>(geometry) =
        get<evolution::dg::subcell::Tags::Coordinates<3, Frame::Inertial>>(
            cell_geometry);
    get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                      Frame::Inertial>>(geometry) =
        get<evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToInertial<
            3>>(cell_geometry);
  }
  return result;
}

// The `mesh` (the DG grid, or the cell centers of the subcell mesh) of the
// elements in the `slots` of a DG patch, with the geometry that the compute
// tags of an element give
template <typename OrderedListOfPrimitiveRecoverySchemes>
InitialDataGrid initial_data_grid(
    const dg_patch::Patch<OrderedListOfPrimitiveRecoverySchemes>& patch,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time,
    const Mesh<3>& mesh, std::vector<size_t> slots) {
  const auto& patch_elements = patch.patch_elements();
  InitialDataGrid result{
      .mesh = mesh, .slots = std::move(slots), .geometry = {}};
  for (const size_t slot : result.slots) {
    result.geometry.push_back(patch_elements.host_inertial_geometry(
        slot, time, functions_of_time, mesh));
  }
  return result;
}

// Set Pi and Phi of the element in `slot` of the patch with the
// `patch_elements` from the constraints if `set_pi_and_phi`, as
// `SetPiAndPhiFromConstraints` on the mesh of the `grid`
template <typename Metavariables, typename DbTagsList>
void set_pi_and_phi_from_constraints(
    const gsl::not_null<Variables<initial_data_tags>*> vars,
    const db::DataBox<DbTagsList>& box,
    const Parallel::GlobalCache<Metavariables>& cache,
    const evolution::patches::PatchElements& patch_elements,
    const InitialDataGrid& grid, const size_t slot, const bool set_pi_and_phi) {
  gh::gauges::SetPiAndPhiFromConstraints<
      ghmhd::GhValenciaDivClean::InitialData::analytic_solutions_and_data_list,
      3>::impl(make_not_null(&get<gh::Tags::Pi<DataVector, 3>>(*vars)),
               make_not_null(&get<gh::Tags::Phi<DataVector, 3>>(*vars)),
               db::get<::Tags::Time>(box), grid.mesh,
               patch_elements.element_maps()[slot],
               patch_elements.grid_to_inertial_map(slot),
               Parallel::get<domain::Tags::FunctionsOfTime>(cache),
               logical_coordinates(grid.mesh),
               get<gr::Tags::SpacetimeMetric<DataVector, 3>>(*vars),
               db::get<gh::gauges::Tags::GaugeCondition>(box), set_pi_and_phi);
}

// The GH and primitive variables of the element `index` of the `grid` of the
// patch with the `patch_elements`, as an element on the host sets them from
// initial data evaluated at the points of its active grid
// (`Actions::SetInitialData`) and the constraints
// (`SetPiAndPhiFromConstraints`)
template <typename Metavariables, typename DbTagsList>
Variables<initial_data_tags> initial_data_of_element(
    const db::DataBox<DbTagsList>& box,
    const Parallel::GlobalCache<Metavariables>& cache,
    const evolution::patches::PatchElements& patch_elements,
    const InitialDataGrid& grid, const size_t index) {
  const Mesh<3>& mesh = grid.mesh;
  const double time = db::get<::Tags::Time>(box);
  const auto& inertial_coords =
      get<domain::Tags::Coordinates<3, Frame::Inertial>>(grid.geometry[index]);
  const auto& inverse_jacobian = get<
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>>(
      grid.geometry[index]);

  using initial_data_classes =
      tmpl::at<typename Metavariables::factory_creation::factory_classes,
               evolution::initial_data::InitialData>;
  using adm_and_hydro_tags = tmpl::append<
      tmpl::list<gr::Tags::SpatialMetric<DataVector, 3>,
                 gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
                 gr::Tags::ExtrinsicCurvature<DataVector, 3>>,
      hydro::grmhd_tags<DataVector>>;
  Variables<adm_and_hydro_tags> adm_and_hydro{mesh.number_of_grid_points()};
  call_with_dynamic_type<void, initial_data_classes>(
      &db::get<evolution::initial_data::Tags::InitialData>(box),
      [&](const auto* const initial_data) {
        using DataType = std::decay_t<decltype(*initial_data)>;
        // As `Actions::SetInitialData`: everything but the numeric initial
        // data that the importer reads from volume data files is evaluated
        // at the grid points, e.g. analytic data and solutions and the
        // initial data interpolated from SpEC or FUKA
        if constexpr (std::is_same_v<
                          DataType,
                          grmhd::GhValenciaDivClean::NumericInitialData>) {
          ERROR(
              "Numeric initial data is set by "
              "numeric_initial_data_of_elements.");
        } else {
          adm_and_hydro.assign_subset(evolution::Initialization::initial_data(
              *initial_data, inertial_coords, time, adm_and_hydro_tags{}));
        }
      });

  Variables<initial_data_tags> result{mesh.number_of_grid_points()};
  result.assign_subset(adm_and_hydro);
  // As `Actions::SetInitialData` for analytic data
  gh::initial_gh_variables_from_adm<3>(
      make_not_null(&get<gr::Tags::SpacetimeMetric<DataVector, 3>>(result)),
      make_not_null(&get<gh::Tags::Pi<DataVector, 3>>(result)),
      make_not_null(&get<gh::Tags::Phi<DataVector, 3>>(result)),
      get<gr::Tags::SpatialMetric<DataVector, 3>>(adm_and_hydro),
      get<gr::Tags::Lapse<DataVector>>(adm_and_hydro),
      get<gr::Tags::Shift<DataVector, 3>>(adm_and_hydro),
      get<gr::Tags::ExtrinsicCurvature<DataVector, 3>>(adm_and_hydro), mesh,
      inverse_jacobian, inertial_coords);
  set_pi_and_phi_from_constraints(
      make_not_null(&result), box, cache, patch_elements, grid,
      grid.slots[index],
      Parallel::get<gh::Tags::SetPiAndPhiFromConstraints>(cache));
  return result;
}

// The GH and primitive variables of the elements of the `grid` of the patch
// with the `patch_elements` from numeric initial data, as the elements of the
// `DgElementArray` import them (`Actions::SetInitialData` and
// `Actions::ReceiveNumericInitialData`) and set Pi and Phi from the
// constraints. The volume data is interpolated to the points of the `grid` of
// all elements at once, as the importer does
// (`importers::Actions::ReadAllVolumeDataAndDistribute`); the patch always
// interpolates, also if the importer copies the data of identical elements.
template <typename Metavariables, typename DbTagsList>
std::vector<Variables<initial_data_tags>> numeric_initial_data_of_elements(
    const db::DataBox<DbTagsList>& box,
    Parallel::GlobalCache<Metavariables>& cache,
    const evolution::patches::PatchElements& patch_elements,
    const InitialDataGrid& grid, const NumericInitialData& initial_data) {
  using all_vars = NumericInitialData::all_vars;
  const size_t number_of_elements = grid.slots.size();
  const Mesh<3>& mesh = grid.mesh;

  std::vector<const tnsr::I<DataVector, 3, Frame::Inertial>*> target_coords{};
  target_coords.reserve(number_of_elements);
  for (const auto& geometry : grid.geometry) {
    target_coords.push_back(
        &get<domain::Tags::Coordinates<3, Frame::Inertial>>(geometry));
  }

  // The data the importer would send to the elements
  tuples::tagged_tuple_from_typelist<
      db::wrap_tags_in<importers::Tags::Selected, all_vars>>
      selected_fields{};
  initial_data.select_for_import(make_not_null(&selected_fields));
  const auto& options = initial_data.importer_options();
  const std::string& file_glob = get<importers::OptionTags::FileGlob>(options);
  const std::vector<std::string> file_paths = file_system::glob(file_glob);
  if (file_paths.empty()) {
    ERROR_NO_TRACE("The file glob '" << file_glob << "' matches no files.");
  }
  std::vector<tuples::tagged_tuple_from_typelist<all_vars>> numeric_data(
      number_of_elements);
  {
    // HDF5 isn't thread-safe, and the patches of a process may be set up
    // concurrently
    static std::mutex hdf5_mutex{};
    const std::lock_guard lock{hdf5_mutex};
    importers::detail::interpolate_to_targets<3, all_vars>(
        file_paths, get<importers::OptionTags::Subgroup>(options),
        importers::detail::observation_variant(
            get<importers::OptionTags::ObservationValue>(options),
            get<importers::OptionTags::ObservationValueEpsilon>(options)),
        get<importers::OptionTags::ExtrapolateIntoExcisions>(options),
        get<importers::OptionTags::NumThreads>(options), target_coords,
        selected_fields, [&numeric_data](const size_t slot, auto data) {
          numeric_data[slot] = std::move(data);
        });
  }

  // With the GH variables from the file, Pi and Phi aren't set from the
  // constraints: as the zeroth element of a `DgElementArray` turns this off
  // for all elements, the patch does if it holds the zeroth element
  const bool gh_variables_imported =
      std::holds_alternative<gh::NumericInitialData::GhVars>(
          initial_data.gh_numeric_id().selected_variables());
  if (gh_variables_imported and
      alg::any_of(patch_elements.element_ids(), [](const ElementId<3>& id) {
        return is_zeroth_element(id);
      })) {
    Parallel::mutate<gh::Tags::SetPiAndPhiFromConstraints,
                     gh::gauges::SetPiAndPhiFromConstraintsCacheMutator>(cache,
                                                                         false);
  }

  const auto& equation_of_state =
      db::get<hydro::Tags::GrmhdEquationOfState>(box);
  std::vector<Variables<initial_data_tags>> result{};
  result.reserve(number_of_elements);
  for (size_t index = 0; index < number_of_elements; ++index) {
    const auto& geometry = grid.geometry[index];
    auto& vars = result.emplace_back(mesh.number_of_grid_points());
    initial_data.set_initial_data(
        make_not_null(&get<gr::Tags::SpacetimeMetric<DataVector, 3>>(vars)),
        make_not_null(&get<gh::Tags::Pi<DataVector, 3>>(vars)),
        make_not_null(&get<gh::Tags::Phi<DataVector, 3>>(vars)),
        make_not_null(&get<hydro::Tags::RestMassDensity<DataVector>>(vars)),
        make_not_null(&get<hydro::Tags::ElectronFraction<DataVector>>(vars)),
        make_not_null(
            &get<hydro::Tags::SpecificInternalEnergy<DataVector>>(vars)),
        make_not_null(&get<hydro::Tags::SpatialVelocity<DataVector, 3>>(vars)),
        make_not_null(&get<hydro::Tags::MagneticField<DataVector, 3>>(vars)),
        make_not_null(
            &get<hydro::Tags::DivergenceCleaningField<DataVector>>(vars)),
        make_not_null(&get<hydro::Tags::LorentzFactor<DataVector>>(vars)),
        make_not_null(&get<hydro::Tags::Pressure<DataVector>>(vars)),
        make_not_null(&get<hydro::Tags::Temperature<DataVector>>(vars)),
        make_not_null(&numeric_data[index]), mesh,
        get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                          Frame::Inertial>>(geometry),
        get<domain::Tags::Coordinates<3, Frame::Inertial>>(geometry),
        equation_of_state);
    set_pi_and_phi_from_constraints(
        make_not_null(&vars), box, cache, patch_elements, grid,
        grid.slots[index],
        not gh_variables_imported and
            Parallel::get<gh::Tags::SetPiAndPhiFromConstraints>(cache));
  }
  return result;
}

// The GH and primitive variables of the elements of the `grid` of the patch
// with the `patch_elements` from the initial data (see
// `numeric_initial_data_of_elements` and `initial_data_of_element`)
template <typename DbTagsList, typename Metavariables>
std::vector<Variables<initial_data_tags>> initial_data_on_grid(
    const db::DataBox<DbTagsList>& box,
    Parallel::GlobalCache<Metavariables>& cache,
    const evolution::patches::PatchElements& patch_elements,
    const InitialDataGrid& grid) {
  if (grid.slots.empty()) {
    return {};
  }
  if (const auto* const numeric_initial_data =
          dynamic_cast<const NumericInitialData*>(
              &db::get<evolution::initial_data::Tags::InitialData>(box));
      numeric_initial_data != nullptr) {
    return numeric_initial_data_of_elements(box, cache, patch_elements, grid,
                                            *numeric_initial_data);
  }
  std::vector<Variables<initial_data_tags>> result{};
  result.reserve(grid.slots.size());
  for (size_t index = 0; index < grid.slots.size(); ++index) {
    result.push_back(initial_data_of_element<Metavariables>(
        box, cache, patch_elements, grid, index));
  }
  return result;
}

// The state (evolved and primitive variables) on the FD grid of the element
// `id` from its `initial_data` at the cell centers, as an FD patch computes it
// on the device (see `fd_patch::Patch::initial_state`) and an element on the
// host on its initial FD grid: the primitive variables are fixed to the
// atmosphere, their Lorentz factor is limited and the conserved variables are
// computed, twice
template <typename DbTagsList>
evolution::patches::ElementState<3> fd_initial_state(
    const ElementId<3>& id, const Variables<initial_data_tags>& initial_data,
    const db::DataBox<DbTagsList>& box) {
  using EvolvedVariables = typename System::variables_tag::type;
  using PrimitiveVariables = typename System::primitive_variables_tag::type;
  const size_t number_of_cells = initial_data.number_of_grid_points();
  EvolvedVariables vars(number_of_cells);
  PrimitiveVariables prims(number_of_cells);
  tmpl::for_each<subcell::gh_tags_on_device>(
      [&vars, &initial_data]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        get<Tag>(vars) = get<Tag>(initial_data);
      });
  prims.assign_subset(initial_data);
  const auto spatial_metric =
      gr::spatial_metric(get<gr::Tags::SpacetimeMetric<DataVector, 3>>(vars));
  const Scalar<DataVector> sqrt_det_spatial_metric{
      sqrt(get(determinant_and_inverse(spatial_metric).first))};
  const auto& fix_to_atmosphere =
      db::get<::Tags::VariableFixer<VariableFixing::FixToAtmosphere<3>>>(box);
  const auto& limit_lorentz_factor =
      db::get<::Tags::VariableFixer<VariableFixing::LimitLorentzFactor>>(box);
  const auto& eos = db::get<hydro::Tags::GrmhdEquationOfState>(box);
  auto& rest_mass_density =
      get<hydro::Tags::RestMassDensity<DataVector>>(prims);
  auto& lorentz_factor = get<hydro::Tags::LorentzFactor<DataVector>>(prims);
  auto& spatial_velocity =
      get<hydro::Tags::SpatialVelocity<DataVector, 3>>(prims);
  // As `initialize_initial_data_dependent_quantities_actions` of the
  // executable: before and after the initial TCI
  for (size_t i = 0; i < 2; ++i) {
    fix_to_atmosphere(
        make_not_null(&rest_mass_density),
        make_not_null(
            &get<hydro::Tags::SpecificInternalEnergy<DataVector>>(prims)),
        make_not_null(&spatial_velocity), make_not_null(&lorentz_factor),
        make_not_null(&get<hydro::Tags::Pressure<DataVector>>(prims)),
        make_not_null(&get<hydro::Tags::Temperature<DataVector>>(prims)),
        get<hydro::Tags::ElectronFraction<DataVector>>(prims), spatial_metric,
        eos);
    limit_lorentz_factor(make_not_null(&lorentz_factor),
                         make_not_null(&spatial_velocity), rest_mass_density);
    ValenciaDivClean::ConservativeFromPrimitive::apply(
        make_not_null(&get<ValenciaDivClean::Tags::TildeD>(vars)),
        make_not_null(&get<ValenciaDivClean::Tags::TildeYe>(vars)),
        make_not_null(&get<ValenciaDivClean::Tags::TildeTau>(vars)),
        make_not_null(&get<ValenciaDivClean::Tags::TildeS<>>(vars)),
        make_not_null(&get<ValenciaDivClean::Tags::TildeB<>>(vars)),
        make_not_null(&get<ValenciaDivClean::Tags::TildePhi>(vars)),
        rest_mass_density,
        get<hydro::Tags::ElectronFraction<DataVector>>(prims),
        get<hydro::Tags::SpecificInternalEnergy<DataVector>>(prims),
        get<hydro::Tags::Pressure<DataVector>>(prims), spatial_velocity,
        lorentz_factor, get<hydro::Tags::MagneticField<DataVector, 3>>(prims),
        sqrt_det_spatial_metric, spatial_metric,
        get<hydro::Tags::DivergenceCleaningField<DataVector>>(prims));
  }
  evolution::patches::ElementState<3> result{};
  result.id = id;
  result.state.emplace_back(
      vars.data(),
      std::next(vars.data(), static_cast<std::ptrdiff_t>(vars.size())));
  result.state.emplace_back(
      prims.data(),
      std::next(prims.data(), static_cast<std::ptrdiff_t>(prims.size())));
  return result;
}

// The GH and primitive variables of an element from its `state` (see
// `fd_initial_state`)
inline Variables<initial_data_tags> initial_data_from_state(
    const evolution::patches::ElementState<3>& state,
    const size_t number_of_grid_points) {
  using EvolvedVariables = typename System::variables_tag::type;
  using PrimitiveVariables = typename System::primitive_variables_tag::type;
  EvolvedVariables vars(number_of_grid_points);
  PrimitiveVariables prims(number_of_grid_points);
  if (state.state.at(0).size() != vars.size() or
      state.state.at(1).size() != prims.size()) {
    ERROR("The state of the element " << state.id << " doesn't have "
                                      << number_of_grid_points
                                      << " grid points");
  }
  std::copy(state.state[0].begin(), state.state[0].end(), vars.data());
  std::copy(state.state[1].begin(), state.state[1].end(), prims.data());
  Variables<initial_data_tags> result(number_of_grid_points);
  tmpl::for_each<subcell::gh_tags_on_device>(
      [&vars, &result]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        get<Tag>(result) = get<Tag>(vars);
      });
  result.assign_subset(prims);
  return result;
}

// The `data` on the FD grid of an element (with the `subcell_mesh`) at the
// points of its `dg_mesh`, each from the cell that holds it. Unlike
// `fd::reconstruct`, this takes only values that the data has, e.g. valid
// primitive variables.
inline Variables<initial_data_tags> values_of_cells_at_dg_points(
    const Variables<initial_data_tags>& data, const Mesh<3>& dg_mesh,
    const Mesh<3>& subcell_mesh) {
  std::array<std::vector<size_t>, 3> cells{};
  for (size_t d = 0; d < 3; ++d) {
    const size_t number_of_cells = subcell_mesh.extents(d);
    for (const double x :
         Spectral::collocation_points(dg_mesh.slice_through(d))) {
      // The cells are uniform in [-1, 1]
      const auto cell = static_cast<size_t>(
          std::floor(0.5 * (x + 1.0) * static_cast<double>(number_of_cells)));
      gsl::at(cells, d).push_back(std::min(cell, number_of_cells - 1));
    }
  }
  Variables<initial_data_tags> result(dg_mesh.number_of_grid_points());
  const size_t number_of_cells = subcell_mesh.number_of_grid_points();
  const size_t number_of_points = dg_mesh.number_of_grid_points();
  const gsl::span<const double> cell_values{data.data(), data.size()};
  const gsl::span<double> point_values{result.data(), result.size()};
  for (size_t k = 0; k < dg_mesh.extents(2); ++k) {
    for (size_t j = 0; j < dg_mesh.extents(1); ++j) {
      for (size_t i = 0; i < dg_mesh.extents(0); ++i) {
        const size_t point =
            i + dg_mesh.extents(0) * (j + dg_mesh.extents(1) * k);
        const size_t cell =
            cells[0][i] +
            subcell_mesh.extents(0) *
                (cells[1][j] + subcell_mesh.extents(1) * cells[2][k]);
        for (size_t component = 0;
             component < result.number_of_independent_components; ++component) {
          point_values[component * number_of_points + point] =
              cell_values[component * number_of_cells + cell];
        }
      }
    }
  }
  return result;
}
}  // namespace detail

namespace Actions {
/*!
 * \brief Set up the GhValenciaDivClean patch of an
 * `evolution::patches::PatchElementArray` member and the initial state of its
 * elements (see `fd_patch::Patch` and `dg_patch::Patch`, of the method of the
 * patch in the patch table).
 *
 * The initial data is evaluated at `::Tags::Time` on the host at the cell
 * centers of FD patches and the DG grid points of DG patches, as
 * `EvolveGhValenciaDivClean` sets it on FD and DG elements (see
 * `fd_patch::Patch::initial_state` and `dg_patch::Patch::initial_state`):
 * analytic data and solutions, and the initial data that SpEC or FUKA
 * interpolate to the grid points. The `NumericInitialData` from volume data
 * files is interpolated to the points as the importer does it for the elements
 * of the `DgElementArray` (see `detail::numeric_initial_data_of_elements`).
 * With `SPECTRE_REPATCH_START_ON_DG` (see `detail::starts_on_dg()`), the
 * elements that may use subcell start in DG patches from the initial data at
 * their cell centers, as on the host: their state on the FD grid
 * (`detail::fd_initial_state`) is kept on the host
 * (`evolution::patches::Tags::StatesOnOtherGrid`) until the patches are
 * rebuilt before the evolution, which evaluates the troubled-cell indicator on
 * it and converts it to DG for the elements that stay on DG (see
 * `RebuildFromElementStates`). Until then their state on the DG grid holds
 * the place (see `detail::values_of_cells_at_dg_points`). The time stepper
 * history of the elements is
 * `::Tags::DeviceHistoryEvolvedVariables`. The time stepping tags must be
 * initialized before, e.g. by `Initialization::TimeStepping`. The patch
 * estimates the errors of the time stepper if the step choosers of the events
 * at slabs need them (e.g. `StepChoosers::ErrorControl` in
 * `dg::Events::ChangeFixedLtsRatio`), as `::Tags::StepperErrorEstimatesEnabled`
 * says.
 *
 * \note The geometry at the points of FD patches is evaluated on the device
 * if the mesh moves (see `FdPatchElements::host_inertial_cell_geometry`), and
 * that of DG patches on the host as the compute tags of an element evaluate
 * it (see `DgPatchElements::host_inertial_geometry`), so that the initial data
 * of DG patches is that of the host.
 */
template <typename OrderedListOfPrimitiveRecoverySchemes>
struct InitializePatch {
  using patch_tag = Tags::Patch<OrderedListOfPrimitiveRecoverySchemes>;
  using history_tag =
      ::Tags::DeviceHistoryEvolvedVariables<typename System::variables_tag>;
  using simple_tags = tmpl::push_back<
      evolution::patches::initial_patch_tags<patch_tag, history_tag>,
      Tags::PatchProcs, evolution::patches::Tags::CurrentPatchTable<3>,
      evolution::patches::Tags::NextPatchTable<3>,
      evolution::patches::Tags::TroubledElements<3>,
      evolution::patches::Tags::PatchesChange,
      evolution::patches::Tags::NumberOfRepatches,
      evolution::patches::Tags::RepatchTiming,
      evolution::patches::Tags::OwnElementStates<3>,
      evolution::patches::Tags::StatesOnOtherGrid<3>,
      evolution::patches::Tags::RepatchPending, Tags::FdElementDecisions,
      ::Tags::FixedLtsRatio, evolution::patches::Tags::FixedLtsRatioRequests>;
  // The dense triggers of the patch (see
  // `evolution::patches::Actions::RunEventsAndDenseTriggers`)
  using simple_tags_from_options = tmpl::list<
      domain::Tags::InitialRefinementLevels<3>, domain::Tags::InitialExtents<3>,
      evolution::dg::Tags::Quadrature, ::Tags::Time,
      ::Tags::EventsAndDenseTriggers, evolution::patches::Tags::ProcsToIgnore>;
  using const_global_cache_tags = tmpl::list<
      domain::Tags::Domain<3>, domain::Tags::ExternalBoundaryConditions<3>,
      fd::Tags::Reconstructor<System>, fd::Tags::FilterOptions,
      evolution::Tags::BoundaryCorrection, hydro::Tags::GrmhdEquationOfState,
      ::Tags::VariableFixer<VariableFixing::FixToAtmosphere<3>>,
      ::Tags::VariableFixer<VariableFixing::LimitLorentzFactor>,
      ::Tags::VariableFixer<ValenciaDivClean::FixConservatives>,
      ValenciaDivClean::Tags::PrimitiveFromConservativeOptions,
      ValenciaDivClean::Tags::ConstraintDampingParameter,
      gh::Tags::DampingFunctionGamma0<3, Frame::Grid>,
      gh::Tags::DampingFunctionGamma1<3, Frame::Grid>,
      gh::Tags::DampingFunctionGamma2<3, Frame::Grid>,
      gh::gauges::Tags::GaugeCondition,
      evolution::initial_data::Tags::InitialData,
      evolution::dg::subcell::Tags::SubcellOptions<3>,
      evolution::dg::Tags::NumberOfSubcellPointsCoefficients,
      ::dg::Tags::Formulation,
      Filters::Tags::SpectralFilters<
          3, typename System::variables_tag::tags_list>>;
  // Whether Pi and Phi are set from the constraints, which the patch with the
  // zeroth element turns off for numeric initial data with the GH variables
  // (see `set_pi_and_phi_from_constraints`)
  using mutable_global_cache_tags =
      tmpl::list<gh::Tags::SetPiAndPhiFromConstraints>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    const auto& exec = Parallel::device_execution_space();
    auto procs =
        db::get<evolution::dg::subcell::patches::Tags::PatchTable<3>>(box)
            .procs(cache,
                   db::get<evolution::patches::Tags::ProcsToIgnore>(box));
    db::mutate<Tags::PatchProcs>(
        [&procs](const gsl::not_null<std::vector<size_t>*> patch_procs) {
          *patch_procs = std::move(procs);
        },
        make_not_null(&box));
    db::mutate<evolution::patches::Tags::CurrentPatchTable<3>,
               evolution::patches::Tags::PatchesChange,
               evolution::patches::Tags::NumberOfRepatches,
               evolution::patches::Tags::RepatchPending>(
        [&cache, &array_index](
            const auto current_table, const gsl::not_null<bool*> patches_change,
            const gsl::not_null<size_t*> number_of_repatches,
            const gsl::not_null<bool*> repatch_pending,
            const auto& initial_table, const auto& refinement) {
          *current_table = detail::starting_table(
              initial_table, Parallel::get<domain::Tags::Domain<3>>(cache),
              refinement, array_index == 0);
          *patches_change = false;
          *number_of_repatches = 0;
          *repatch_pending = false;
        },
        make_not_null(&box),
        db::get<evolution::dg::subcell::patches::Tags::PatchTable<3>>(box),
        db::get<domain::Tags::InitialRefinementLevels<3>>(box));
    const auto& patch_table =
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(box);
    detail::print_patch(patch_table, cache, array_index);
    auto new_patch = detail::make_patch<OrderedListOfPrimitiveRecoverySchemes>(
        box, cache, array_index, patch_table);
    if (db::get<::Tags::LtsMode>(box) != LtsMode::Off) {
      // The elements of the patch's equal-rate region step together at the
      // initial step, as `evolution::dg::Initialization::
      // SetupLocalEqualRateRegion` sets up the elements of a region on the
      // host
      db::mutate<::Tags::FixedLtsRatio>(
          [](const gsl::not_null<std::optional<size_t>*> fixed_lts_ratio,
             const TimeDelta& time_step) {
            fixed_lts_ratio->emplace(time_step.fraction().denominator());
          },
          make_not_null(&box), db::get<::Tags::TimeStep>(box));
    }
    const double time = db::get<::Tags::Time>(box);
    const auto& functions_of_time =
        Parallel::get<domain::Tags::FunctionsOfTime>(cache);
    // The states on the FD grid of the elements that start on DG
    std::vector<evolution::patches::ElementState<3>> fd_states{};
    auto state = std::visit(
        [&]<typename PatchType>(PatchType& patch) {
          const auto& patch_elements = patch.patch_elements();
          if constexpr (std::is_same_v<
                            PatchType,
                            fd_patch::Patch<
                                OrderedListOfPrimitiveRecoverySchemes>>) {
            return patch.initial_state(
                exec,
                detail::initial_data_on_grid(
                    box, cache, patch_elements,
                    detail::initial_data_grid(patch, time, functions_of_time)));
          } else {
            const auto& initial_table =
                db::get<evolution::dg::subcell::patches::Tags::PatchTable<3>>(
                    box);
            const size_t number_of_elements =
                patch_elements.number_of_elements();
            // The slots of the elements that start from the initial data on
            // the FD grid, and of the others
            std::vector<size_t> fd_slots{};
            std::vector<size_t> dg_slots{};
            for (size_t slot = 0; slot < number_of_elements; ++slot) {
              if (detail::starts_on_dg() and
                  detail::may_use_subcell(initial_table,
                                          patch_elements.element_ids()[slot])) {
                fd_slots.push_back(slot);
              } else {
                dg_slots.push_back(slot);
              }
            }
            std::vector<Variables<initial_data_tags>> initial_data(
                number_of_elements);
            if (patch_elements.has_several_meshes()) {
              // The initial data on the grid of each mesh (patches with
              // several meshes have only elements that start on DG)
              if (not fd_slots.empty()) {
                ERROR(
                    "Patches with several meshes don't support elements "
                    "that start on the FD grid.");
              }
              const auto& meshes = patch_elements.meshes();
              for (size_t m = 0; m < meshes.number_of_meshes(); ++m) {
                std::vector<size_t> slots(meshes.number_of_slots(m));
                std::iota(slots.begin(), slots.end(), meshes.first_slot(m));
                auto data = detail::initial_data_on_grid(
                    box, cache, patch_elements,
                    detail::initial_data_grid(patch, time, functions_of_time,
                                              meshes.mesh(m), slots));
                for (size_t i = 0; i < slots.size(); ++i) {
                  initial_data[slots[i]] = std::move(data[i]);
                }
              }
              return patch.initial_state(exec, initial_data);
            }
            const Mesh<3>& dg_mesh = patch_elements.dg_mesh();
            auto dg_data = detail::initial_data_on_grid(
                box, cache, patch_elements,
                detail::initial_data_grid(patch, time, functions_of_time,
                                          dg_mesh, dg_slots));
            for (size_t i = 0; i < dg_slots.size(); ++i) {
              initial_data[dg_slots[i]] = std::move(dg_data[i]);
            }
            const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
                dg_mesh,
                evolution::dg::auto_number_of_subcell_points_coefficients);
            const auto fd_data = detail::initial_data_on_grid(
                box, cache, patch_elements,
                detail::initial_data_grid(patch, time, functions_of_time,
                                          subcell_mesh, fd_slots));
            // Until the patches are rebuilt before the evolution, which
            // converts the state on the FD grid to DG as on the host (see
            // `RebuildFromElementStates`), the state on the DG grid only holds
            // the place, from valid data on the FD grid
            for (size_t i = 0; i < fd_slots.size(); ++i) {
              fd_states.push_back(detail::fd_initial_state(
                  patch_elements.element_ids()[fd_slots[i]], fd_data[i], box));
              initial_data[fd_slots[i]] = detail::values_of_cells_at_dg_points(
                  detail::initial_data_from_state(
                      fd_states.back(), subcell_mesh.number_of_grid_points()),
                  dg_mesh, subcell_mesh);
            }
            return patch.initial_state(exec, initial_data);
          }
        },
        new_patch.variant());
    db::mutate<evolution::patches::Tags::StatesOnOtherGrid<3>>(
        [&fd_states](const auto states_on_other_grid) {
          states_on_other_grid->clear();
          for (auto& fd_state : fd_states) {
            states_on_other_grid->emplace(fd_state.id,
                                          std::move(fd_state.state));
          }
        },
        make_not_null(&box));
    auto history = new_patch.initial_history(
        db::get<::Tags::TimeStepper<TimeStepper>>(box));
    evolution::patches::store_initial_patch<patch_tag, history_tag>(
        make_not_null(&box), std::move(new_patch), std::move(state),
        std::move(history));
    // As `::Tags::StepperErrorEstimatesEnabledCompute` for an element
    db::mutate<::Tags::StepperErrorEstimatesEnabled>(
        [](const gsl::not_null<bool*> enabled, const bool estimates) {
          *enabled = estimates;
        },
        make_not_null(&box),
        detail::stepper_error_tolerances(box).estimates !=
            StepperErrorTolerances::Estimates::None);
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Rebuild the GhValenciaDivClean patch of an
 * `evolution::patches::PatchElementArray` member after a restart from a
 * checkpoint.
 *
 * \details Checkpoints hold the state of the elements of the patch, which is
 * in the DataBox (see `fd_patch::Patch`), but not the patch itself, which only
 * holds operations and scratch data. This builds the patch again from the
 * options, as `InitializePatch` does, with the geometry at `::Tags::Time`, and
 * gives it the state that the checkpointed patch kept (see
 * `evolution::patches::PatchVariant::restore()`), e.g. the histories of the
 * faces of DG patches with neighbors of other equal-rate regions (local time
 * stepping).
 */
template <typename OrderedListOfPrimitiveRecoverySchemes>
struct RebuildPatch {
  using patch_tag = Tags::Patch<OrderedListOfPrimitiveRecoverySchemes>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& inboxes,
      const Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    // The data of neighbors of other equal-rate regions that a patch hasn't
    // read refers to their outboxes in device memory, which a restart doesn't
    // keep. Patches checkpoint at slab boundaries, where they have read all of
    // it.
    tmpl::for_each<tmpl::list<evolution::patches::Tags::LtsDataInbox,
                              evolution::patches::Tags::LtsRemoteDataInbox>>(
        [&]<typename Inbox>(tmpl::type_<Inbox> /*meta*/) {
          if constexpr (tmpl::list_contains_v<tmpl::list<InboxTags...>,
                                              Inbox>) {
            if (not tuples::get<Inbox>(inboxes).empty()) {
              ERROR("Patch " << array_index
                             << " restarts from a checkpoint with data of "
                                "neighbors of other equal-rate regions that it "
                                "hasn't read, which isn't supported.");
            }
          }
        });
    if (db::get<evolution::patches::Tags::RepatchPending>(box)) {
      ERROR("Patch " << array_index
                     << " restarts from a checkpoint written between "
                        "EvaluateAmrCriteria and AdjustDomain, i.e. while the "
                        "patches were being rebuilt, which isn't supported.");
    }
    auto new_patch = detail::make_patch<OrderedListOfPrimitiveRecoverySchemes>(
        box, cache, array_index,
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(box));
    db::mutate<patch_tag>(
        [&new_patch](const auto patch_ptr) {
          // The state that the checkpointed patch kept, e.g. the histories of
          // local time stepping
          new_patch.restore(std::move(*patch_ptr));
          *patch_ptr = std::move(new_patch);
        },
        make_not_null(&box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Rebuild the GhValenciaDivClean patch of an
 * `evolution::patches::PatchElementArray` member from the states of its
 * elements that patches sent it (see
 * `evolution::patches::Actions::ReceiveElementStates`), as `RebuildPatch` does
 * after a restart, with the geometry at
 * `::Tags::Time`.
 */
template <typename OrderedListOfPrimitiveRecoverySchemes>
struct RebuildFromElementStates {
  using patch_tag = Tags::Patch<OrderedListOfPrimitiveRecoverySchemes>;

  template <typename DbTagsList, typename Metavariables>
  static void apply(
      db::DataBox<DbTagsList>& box,
      const Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      std::vector<evolution::patches::ElementStates<3>> received) {
    const auto patch = static_cast<size_t>(array_index);
    const auto& old_table =
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(box);
    const auto& new_table =
        db::get<evolution::patches::Tags::NextPatchTable<3>>(box);
    double start = sys::wall_time();
    // The elements that change between DG and FD, or whose state the old
    // patch kept on the other grid
    const auto reconstruction_method =
        db::get<evolution::dg::subcell::Tags::SubcellOptions<3>>(box)
            .reconstruction_method();
    const size_t number_of_grid_points =
        evolution::patches::PatchTable<3>::number_of_points(
            {new_table.method(patch), new_table.dg_mesh(patch)});
    for (auto& message : received) {
      for (auto& element : message.elements) {
        const auto old_method =
            old_table.method(old_table.location(element.id).patch);
        if (old_method == new_table.method(patch) and
            not element.state_on_other_grid) {
          continue;
        }
        // The state of an element that the old patch kept on this grid
        // (`evolution::patches::Tags::StatesOnOtherGrid`) isn't converted
        if (not evolution::dg::subcell::patches::convert_element_state(
                make_not_null(&element), message.history_bookkeeping,
                old_method, new_table.method(patch), new_table.dg_mesh(patch),
                reconstruction_method)) {
          continue;
        }
        detail::recover_primitives<OrderedListOfPrimitiveRecoverySchemes>(
            make_not_null(&element), number_of_grid_points,
            db::get<hydro::Tags::GrmhdEquationOfState>(box),
            db::get<ValenciaDivClean::Tags::PrimitiveFromConservativeOptions>(
                box));
      }
    }
    evolution::patches::add_repatch_timing(make_not_null(&box), "convert",
                                           start);
    start = sys::wall_time();
    // The old patch goes first, so that the two don't take memory at once
    db::mutate<patch_tag>(
        [](const auto patch_ptr) { *patch_ptr = typename patch_tag::type{}; },
        make_not_null(&box));
    auto new_patch = detail::make_patch<OrderedListOfPrimitiveRecoverySchemes>(
        box, cache, array_index, new_table);
    db::mutate<patch_tag>(
        [&new_patch](const auto patch_ptr) {
          *patch_ptr = std::move(new_patch);
        },
        make_not_null(&box));
    evolution::patches::add_repatch_timing(make_not_null(&box), "build", start);
    start = sys::wall_time();
    [&]<typename... StateTags>(tmpl::list<StateTags...> /*meta*/) {
      db::mutate<evolution::patches::history_tag<DbTagsList>, StateTags...>(
          [&](const auto history, const auto... state) {
            evolution::patches::import_element_states<3>(
                Parallel::device_execution_space(),
                new_table.element_ids(patch), received,
                evolution::patches::PatchTable<3>::number_of_points(
                    {new_table.method(patch), new_table.dg_mesh(patch)}),
                history, state...);
          },
          make_not_null(&box));
    }(evolution::patches::state_tags<patch_tag>{});
    evolution::patches::add_repatch_timing(make_not_null(&box), "import",
                                           start);
    db::mutate<evolution::patches::Tags::CurrentPatchTable<3>>(
        [](const auto current_table, const auto& next_table) {
          *current_table = next_table;
        },
        make_not_null(&box),
        db::get<evolution::patches::Tags::NextPatchTable<3>>(box));
  }
};

/*!
 * \brief A test of moving elements between FD and DG patches (a prototype):
 * the patch table after a rebuild holds the elements that may use subcell
 * whose centers (in the grid frame) are farther than the radius in the
 * environment variable `SPECTRE_REPATCH_TOGGLE_RADIUS` from the origin on DG,
 * if all are FD now, and all of them FD otherwise (see
 * `evolution::dg::subcell::patches::reassign`). Without the variable the
 * table doesn't change.
 */
struct ToggleFdElementsOutsideRadius {
  template <typename DbTagsList, typename Metavariables>
  static evolution::patches::PatchTable<3> apply(
      const db::DataBox<DbTagsList>& box,
      const Parallel::GlobalCache<Metavariables>& cache,
      const int array_index) {
    const auto& initial_table =
        db::get<evolution::dg::subcell::patches::Tags::PatchTable<3>>(box);
    const auto& current_table =
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(box);
    const char* const radius_text =
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        std::getenv("SPECTRE_REPATCH_TOGGLE_RADIUS");
    if (radius_text == nullptr) {
      return current_table;
    }
    const double radius = std::strtod(radius_text, nullptr);
    const auto& domain = Parallel::get<domain::Tags::Domain<3>>(cache);
    const auto& refinement =
        db::get<domain::Tags::InitialRefinementLevels<3>>(box);
    bool any_held = false;
    std::unordered_set<ElementId<3>> outside{};
    for (size_t patch = 0; patch < initial_table.number_of_patches(); ++patch) {
      if (initial_table.method(patch) !=
          evolution::patches::Method::FiniteDifference) {
        continue;
      }
      for (const auto& id : initial_table.element_ids(patch)) {
        any_held = any_held or
                   current_table.method(current_table.location(id).patch) ==
                       evolution::patches::Method::DiscontinuousGalerkin;
        const auto& block = domain.blocks()[id.block_id()];
        tnsr::I<double, 3, Frame::BlockLogical> logical_center{};
        for (size_t d = 0; d < 3; ++d) {
          logical_center.get(d) = id.segment_id(d).midpoint();
        }
        std::array<double, 3> center{};
        if (block.is_time_dependent()) {
          const auto grid_center =
              block.moving_mesh_logical_to_grid_map()(logical_center);
          for (size_t d = 0; d < 3; ++d) {
            gsl::at(center, d) = grid_center.get(d);
          }
        } else {
          const auto inertial_center = block.stationary_map()(logical_center);
          for (size_t d = 0; d < 3; ++d) {
            gsl::at(center, d) = inertial_center.get(d);
          }
        }
        if (std::hypot(center[0], center[1], center[2]) > radius) {
          outside.insert(id);
        }
      }
    }
    auto result = evolution::dg::subcell::patches::reassign(
        initial_table, domain.blocks(), refinement,
        any_held ? std::unordered_set<ElementId<3>>{} : outside);
    if (array_index == 0) {
      size_t on_dg = 0;
      for (const auto& id : outside) {
        on_dg += result.method(result.location(id).patch) ==
                         evolution::patches::Method::DiscontinuousGalerkin
                     ? 1
                     : 0;
      }
      Parallel::printf(
          "Repatching: %zu elements that may use subcell outside radius %g, "
          "%zu requested on DG, %zu on DG\n",
          outside.size(), radius, any_held ? 0_st : outside.size(), on_dg);
    }
    return result;
  }
};

/*!
 * \brief Fix the primitive variables of the elements of the patch to the
 * atmosphere, limit their Lorentz factor and recompute the conserved
 * variables, as `EvolveGhValenciaDivClean` does at the start of each step of
 * the evolution (see `fd_patch::Patch::fix_variables` and
 * `dg_patch::Patch::fix_variables`).
 */
template <typename OrderedListOfPrimitiveRecoverySchemes>
struct FixVariables {
  using patch_tag = Tags::Patch<OrderedListOfPrimitiveRecoverySchemes>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const int /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    evolution::patches::mutate_with_state<patch_tag>(
        make_not_null(&box), [](const auto patch, const auto... state) {
          patch->fix_variables(Parallel::device_execution_space(), state...);
        });
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};
}  // namespace Actions
}  // namespace grmhd::GhValenciaDivClean::patches
#endif  // SPECTRE_KOKKOS
