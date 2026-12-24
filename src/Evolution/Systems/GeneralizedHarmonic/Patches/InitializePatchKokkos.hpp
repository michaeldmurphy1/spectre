// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Creators/Tags/ExternalBoundaryConditions.hpp"
#include "Domain/Creators/Tags/InitialExtents.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Domain.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Evolution/BoundaryCorrectionTags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ElementFilters.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/Initialization/InitialData.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/InitializePatchHelpers.hpp"
#include "Evolution/Patches/LocalTimeStepping.hpp"
#include "Evolution/Patches/PatchState.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/RepatchKokkos.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/PatchKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/SetPiAndPhiFromConstraints.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Tags/GaugeCondition.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Tags/Formulation.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Tag.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/Tags.hpp"
#include "PointwiseFunctions/AnalyticData/AnalyticData.hpp"
#include "PointwiseFunctions/AnalyticSolutions/AnalyticSolution.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ConstraintDampingTags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/WithNoise.hpp"
#include "Time/LtsMode.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/Tags/DeviceHistoryEvolvedVariablesKokkos.hpp"
#include "Time/Tags/FixedLtsRatio.hpp"
#include "Time/Tags/LtsMode.hpp"
#include "Time/Tags/StepperErrorEstimatesEnabled.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// The GH system in patches (see `evolution::patches`)
namespace gh::patches {
namespace Tags {
/// The GH DG patch of an `evolution::patches::PatchElementArray` member
struct Patch : db::SimpleTag {
  using type = dg_patch::Patch;
};
}  // namespace Tags

namespace detail {
using System = dg_patch::System;

// The patch of the `evolution::patches::PatchElementArray` member
// `array_index` in the `patch_table`, with the geometry at `::Tags::Time`,
// which estimates the errors of the time stepper that the step choosers need
// (see `evolution::patches::stepper_error_tolerances()`)
template <typename DbTagsList, typename Metavariables>
dg_patch::Patch make_patch(
    const db::DataBox<DbTagsList>& box,
    const Parallel::GlobalCache<Metavariables>& cache, const int array_index,
    const evolution::patches::PatchTable<3>& patch_table) {
  if (db::get<::dg::Tags::Formulation>(box) !=
      ::dg::Formulation::StrongInertial) {
    ERROR("DG patches only support the StrongInertial formulation, but got "
          << db::get<::dg::Tags::Formulation>(box));
  }
  evolution::patches::check_local_time_stepping(
      db::get<::Tags::LtsMode>(box),
      db::get<::Tags::TimeStepper<TimeStepper>>(box), patch_table);
  const auto patch = static_cast<size_t>(array_index);
  evolution::patches::prepare_patch(
      patch_table, patch, db::get<evolution::patches::Tags::PatchProcs>(box),
      cache);
  const std::array<const ConstraintDamping::DampingFunction<3, Frame::Grid>*, 3>
      damping_functions{
          &db::get<gh::Tags::DampingFunctionGamma0<3, Frame::Grid>>(box),
          &db::get<gh::Tags::DampingFunctionGamma1<3, Frame::Grid>>(box),
          &db::get<gh::Tags::DampingFunctionGamma2<3, Frame::Grid>>(box)};
  dg_patch::Patch result{
      Parallel::device_execution_space(),
      db::get<domain::Tags::Domain<3>>(box),
      patch_table,
      patch,
      db::get<domain::Tags::InitialRefinementLevels<3>>(box),
      db::get<domain::Tags::InitialExtents<3>>(box),
      db::get<evolution::dg::Tags::Quadrature>(box),
      db::get<::Tags::Time>(box),
      Parallel::get<domain::Tags::FunctionsOfTime>(cache),
      db::get<evolution::Tags::BoundaryCorrection>(box),
      damping_functions,
      gauges::gauge_on_device(db::get<gauges::Tags::GaugeCondition>(box)),
      evolution::dg::dg_patch::element_filters<
          typename System::variables_tag::tags_list>(box, patch_table, patch),
      Parallel::get<domain::Tags::ExternalBoundaryConditions<3>>(cache)};
  result.set_stepper_error_tolerances(
      evolution::patches::stepper_error_tolerances<
          typename System::variables_tag>(box));
  return result;
}

// The GH variables of the element in `slot` of the patch with the
// `patch_elements`, as an element on the host sets them from analytic initial
// data (`gh::Actions::SetInitialData`, with noise for
// `evolution::initial_data::WithNoise`) and the constraints
// (`gh::gauges::SetPiAndPhiFromConstraints`)
template <typename Metavariables, typename DbTagsList>
Variables<evolved_tags_on_device> initial_data_of_element(
    const db::DataBox<DbTagsList>& box,
    const Parallel::GlobalCache<Metavariables>& cache,
    const evolution::dg::dg_patch::DgPatchElements& patch_elements,
    const size_t slot) {
  const Mesh<3>& mesh = patch_elements.slot_meshes()[slot];
  const double time = db::get<::Tags::Time>(box);
  const auto& functions_of_time =
      Parallel::get<domain::Tags::FunctionsOfTime>(cache);
  const auto geometry = patch_elements.host_inertial_geometry(
      slot, time, functions_of_time, mesh);
  const auto& inertial_coords =
      get<domain::Tags::Coordinates<3, Frame::Inertial>>(geometry);
  const auto& inverse_jacobian = get<
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>>(
      geometry);

  using initial_data_classes =
      tmpl::at<typename Metavariables::factory_creation::factory_classes,
               evolution::initial_data::InitialData>;
  using adm_tags =
      tmpl::list<gr::Tags::SpatialMetric<DataVector, 3>,
                 gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
                 gr::Tags::ExtrinsicCurvature<DataVector, 3>>;
  Variables<evolved_tags_on_device> result{mesh.number_of_grid_points()};
  // As `gh::Actions::SetInitialData` for analytic data
  const auto set_from_analytic = [&](const auto& initial_data) {
    const auto adm_vars = evolution::Initialization::initial_data(
        initial_data, inertial_coords, time, adm_tags{});
    gh::initial_gh_variables_from_adm<3>(
        make_not_null(&get<gr::Tags::SpacetimeMetric<DataVector, 3>>(result)),
        make_not_null(&get<gh::Tags::Pi<DataVector, 3>>(result)),
        make_not_null(&get<gh::Tags::Phi<DataVector, 3>>(result)),
        get<gr::Tags::SpatialMetric<DataVector, 3>>(adm_vars),
        get<gr::Tags::Lapse<DataVector>>(adm_vars),
        get<gr::Tags::Shift<DataVector, 3>>(adm_vars),
        get<gr::Tags::ExtrinsicCurvature<DataVector, 3>>(adm_vars), mesh,
        inverse_jacobian, inertial_coords);
  };
  call_with_dynamic_type<void, initial_data_classes>(
      &db::get<evolution::initial_data::Tags::InitialData>(box),
      [&](const auto* const initial_data) {
        using DataType = std::decay_t<decltype(*initial_data)>;
        if constexpr (std::is_same_v<DataType,
                                     evolution::initial_data::WithNoise>) {
          call_with_dynamic_type<void, initial_data_classes>(
              &initial_data->solution(), [&](const auto* const inner) {
                using InnerType = std::decay_t<decltype(*inner)>;
                if constexpr (is_analytic_data_v<InnerType> or
                              is_analytic_solution_v<InnerType>) {
                  set_from_analytic(*inner);
                } else {
                  ERROR(
                      "WithNoise: the inner Solution must be an analytic "
                      "solution or analytic data.");
                }
              });
          // As `gh::Actions::SetInitialData` for `WithNoise`
          const size_t element_seed =
              evolution::initial_data::make_element_seed(initial_data->seed(),
                                                         inertial_coords);
          const auto& targets = initial_data->variables();
          const bool noise_all = alg::found(targets, std::string{"All"});
          size_t component_offset = 0;
          tmpl::for_each<evolved_tags_on_device>(
              [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
                if (noise_all or alg::found(targets, db::tag_name<Tag>())) {
                  evolution::initial_data::add_noise_to_tensor(
                      make_not_null(&get<Tag>(result)),
                      initial_data->amplitude(), initial_data->amplitude_type(),
                      element_seed, component_offset);
                }
                component_offset += Tag::type::size();
              });
        } else if constexpr (is_analytic_data_v<DataType> or
                             is_analytic_solution_v<DataType>) {
          set_from_analytic(*initial_data);
        } else {
          ERROR(
              "GH patches only support analytic initial data (and "
              "WithNoise), not numeric initial data.");
        }
      });
  // As `gh::gauges::SetPiAndPhiFromConstraints`
  gh::gauges::SetPiAndPhiFromConstraints<gh::Solutions::all_solutions<3>, 3>::
      impl(make_not_null(&get<gh::Tags::Pi<DataVector, 3>>(result)),
           make_not_null(&get<gh::Tags::Phi<DataVector, 3>>(result)), time,
           mesh, patch_elements.element_maps()[slot],
           patch_elements.grid_to_inertial_map(slot), functions_of_time,
           logical_coordinates(mesh),
           get<gr::Tags::SpacetimeMetric<DataVector, 3>>(result),
           db::get<gauges::Tags::GaugeCondition>(box),
           Parallel::get<gh::Tags::SetPiAndPhiFromConstraints>(cache));
  return result;
}
}  // namespace detail

namespace Actions {
/*!
 * \brief Set up the GH patch of an `evolution::patches::PatchElementArray`
 * member and the initial state of its elements (see `gh::dg_patch::Patch`).
 *
 * \details The initial data is evaluated at `::Tags::Time` on the host at the
 * DG grid points of the elements, as the GH executables set it (see
 * `detail::initial_data_of_element`): analytic data and solutions, with or
 * without noise. The time stepper history of the elements is
 * `::Tags::DeviceHistoryEvolvedVariables`. The time stepping tags must be
 * initialized before, e.g. by `Initialization::TimeStepping`. The patch
 * estimates the errors of the time stepper if the step choosers of the events
 * at slabs need them, as `::Tags::StepperErrorEstimatesEnabled` says. The
 * patch table is that of `Metavariables::patch_table_tag`.
 */
struct InitializePatch {
  using patch_tag = Tags::Patch;
  using history_tag = ::Tags::DeviceHistoryEvolvedVariables<
      typename detail::System::variables_tag>;
  using simple_tags = tmpl::append<
      evolution::patches::initial_patch_tags<patch_tag, history_tag>,
      tmpl::list<evolution::patches::Tags::PatchProcs>,
      evolution::patches::repatch_and_lts_tags>;
  // The dense triggers of the patch (see
  // `evolution::patches::Actions::RunEventsAndDenseTriggers`)
  using simple_tags_from_options = tmpl::list<
      domain::Tags::InitialRefinementLevels<3>, domain::Tags::InitialExtents<3>,
      evolution::dg::Tags::Quadrature, ::Tags::Time,
      ::Tags::EventsAndDenseTriggers, evolution::patches::Tags::ProcsToIgnore>;
  using const_global_cache_tags = tmpl::list<
      domain::Tags::Domain<3>, domain::Tags::ExternalBoundaryConditions<3>,
      evolution::Tags::BoundaryCorrection,
      gh::Tags::DampingFunctionGamma0<3, Frame::Grid>,
      gh::Tags::DampingFunctionGamma1<3, Frame::Grid>,
      gh::Tags::DampingFunctionGamma2<3, Frame::Grid>,
      gauges::Tags::GaugeCondition, evolution::initial_data::Tags::InitialData,
      ::dg::Tags::Formulation,
      Filters::Tags::SpectralFilters<
          3, typename detail::System::variables_tag::tags_list>>;
  // Whether Pi and Phi are set from the constraints
  using mutable_global_cache_tags =
      tmpl::list<gh::Tags::SetPiAndPhiFromConstraints>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int array_index,
      ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    using patch_table_tag = typename Metavariables::patch_table_tag;
    const auto& exec = Parallel::device_execution_space();
    auto procs = db::get<patch_table_tag>(box).procs(
        cache, db::get<evolution::patches::Tags::ProcsToIgnore>(box));
    db::mutate<evolution::patches::Tags::PatchProcs,
               evolution::patches::Tags::CurrentPatchTable<3>,
               evolution::patches::Tags::PatchesChange,
               evolution::patches::Tags::NumberOfRepatches,
               evolution::patches::Tags::RepatchPending>(
        [&procs](const gsl::not_null<std::vector<size_t>*> patch_procs,
                 const auto current_table,
                 const gsl::not_null<bool*> patches_change,
                 const gsl::not_null<size_t*> number_of_repatches,
                 const gsl::not_null<bool*> repatch_pending,
                 const auto& initial_table) {
          *patch_procs = std::move(procs);
          *current_table = initial_table;
          *patches_change = false;
          *number_of_repatches = 0;
          *repatch_pending = false;
        },
        make_not_null(&box), db::get<patch_table_tag>(box));
    const auto& patch_table =
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(box);
    evolution::patches::print_patch(patch_table, cache, array_index);
    auto new_patch = detail::make_patch(box, cache, array_index, patch_table);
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
    const auto& patch_elements = new_patch.patch_elements();
    std::vector<Variables<evolved_tags_on_device>> initial_data{};
    initial_data.reserve(patch_elements.number_of_elements());
    for (size_t slot = 0; slot < patch_elements.number_of_elements(); ++slot) {
      initial_data.push_back(
          detail::initial_data_of_element(box, cache, patch_elements, slot));
    }
    auto state = new_patch.initial_state(exec, initial_data);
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
        evolution::patches::stepper_error_tolerances<
            typename detail::System::variables_tag>(box)
                .estimates != StepperErrorTolerances::Estimates::None);
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Rebuild the GH patch of an `evolution::patches::PatchElementArray`
 * member after a restart from a checkpoint.
 *
 * \details Checkpoints hold the state of the elements of the patch, which is
 * in the DataBox, but not the patch itself, which only holds operations and
 * scratch data. This builds the patch again from the options, as
 * `InitializePatch` does, with the geometry at `::Tags::Time`, and gives it
 * the state that the checkpointed patch kept (see
 * `gh::dg_patch::Patch::restore()`).
 */
struct RebuildPatch {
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
    auto new_patch = detail::make_patch(
        box, cache, array_index,
        db::get<evolution::patches::Tags::CurrentPatchTable<3>>(box));
    db::mutate<Tags::Patch>(
        [&new_patch](const auto patch_ptr) {
          new_patch.restore(std::move(*patch_ptr));
          *patch_ptr = std::move(new_patch);
        },
        make_not_null(&box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};
}  // namespace Actions
}  // namespace gh::patches
#endif  // SPECTRE_KOKKOS
