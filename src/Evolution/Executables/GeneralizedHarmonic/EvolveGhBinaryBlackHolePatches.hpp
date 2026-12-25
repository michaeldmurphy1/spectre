// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstdint>

#include "ControlSystem/Actions/InitializeMeasurements.hpp"
#include "ControlSystem/CleanFunctionsOfTime.hpp"
#include "ControlSystem/Component.hpp"
#include "ControlSystem/Metafunctions.hpp"
#include "ControlSystem/Trigger.hpp"
#include "Evolution/DgSubcell/Patches/PatchTable.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/ChangeFixedLtsRatio.hpp"
#include "Evolution/Executables/GeneralizedHarmonic/EvolveGhBinaryBlackHole.hpp"
#include "Evolution/Patches/ActionsKokkos.hpp"
#include "Evolution/Patches/ChangeFixedLtsRatio.hpp"
#include "Evolution/Patches/ElementCacheItems.hpp"
#include "Evolution/Patches/EventActionsKokkos.hpp"
#include "Evolution/Patches/PatchElementArray.hpp"
#include "Evolution/Patches/SelfStartKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Bbh/CompletionSingleton.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Bbh/Events/CheckConstraintThresholds.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Bbh/PhaseControl/CheckpointAndExitIfComplete.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Patches/InitializePatchKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Options/String.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "Parallel/Protocols/RegistrationMetavariables.hpp"
#include "ParallelAlgorithms/Actions/AddSimpleTags.hpp"
#include "ParallelAlgorithms/Actions/FunctionsOfTimeAreReady.hpp"
#include "ParallelAlgorithms/Actions/MutateApply.hpp"
#include "ParallelAlgorithms/Actions/TerminatePhase.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/Component.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/Events/FindApparentHorizon.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/Events/FindCommonHorizon.hpp"
#include "ParallelAlgorithms/Events/Tags.hpp"
#include "ParallelAlgorithms/Interpolation/Actions/ElementInitInterpPoints.hpp"
#include "ParallelAlgorithms/Interpolation/Events/InterpolateWithoutInterpComponent.hpp"
#include "ParallelAlgorithms/Interpolation/InterpolationTarget.hpp"
#include "Time/AdvanceTime.hpp"
#include "Time/ChangeSlabSize/Action.hpp"
#include "Time/ChangeStepSize.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

/*!
 * \brief The metavariables of `EvolveGhBinaryBlackHolePatches`: a binary black
 * hole evolved with the GH system, with all elements on the device in DG
 * patches (see `gh::dg_patch::Patch` and
 * `evolution::patches::PatchElementArray`).
 *
 * \details As `EvolveGhBinaryBlackHole` (whose apparent horizons,
 * interpolation targets, control systems and completion criteria it uses),
 * without AMR and memory monitoring (for now), and with only the external
 * boundary conditions of `gh::dg_patch::BoundaryFaces`. The patches set the
 * initial data when they are initialized, also numeric initial data, which
 * they interpolate from the volume data files themselves (see
 * `gh::patches::Actions::InitializePatch`). The elements of the patches find
 * the apparent horizons, also the common horizon, and interpolate to the
 * targets as those of a `DgElementArray` do (see
 * `evolution::patches::RunsOnElements`), and the patches contribute the
 * constraints of their elements to the completion criteria (see
 * `evolution::patches::ReducesOverElements`). Once the criteria are met, the
 * patches hold `gh::bbh::Tags::ElementCompletionRequested`, so that
 * `gh::bbh::phase_control::CheckpointAndExitIfComplete` writes a checkpoint,
 * with the events at checkpoints, and exits.
 */
struct EvolutionMetavarsWithPatches {
  static constexpr size_t volume_dim = 3;
  using host_metavars = EvolutionMetavars;
  using system = host_metavars::system;
  using temporal_id = host_metavars::temporal_id;
  static constexpr bool use_dg_element_collection = false;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& /*p*/) {}

  using AhA = host_metavars::AhA;
  using AhB = host_metavars::AhB;
  using AhC = host_metavars::AhC;
  using ExcisionBoundaryA = host_metavars::ExcisionBoundaryA;
  using ExcisionBoundaryB = host_metavars::ExcisionBoundaryB;
  using BondiSachs = host_metavars::BondiSachs;
  using control_systems = host_metavars::control_systems;
  static constexpr bool use_control_systems =
      host_metavars::use_control_systems;
  using interpolation_target_tags = host_metavars::interpolation_target_tags;
  using source_vars_no_deriv = host_metavars::source_vars_no_deriv;
  using observe_fields = host_metavars::observe_fields;
  // The elements of patches have no derivatives of the evolved variables from
  // their time derivatives, so the events compute them
  using non_tensor_compute_tags = tmpl::push_back<
      host_metavars::non_tensor_compute_tags,
      ::Tags::DerivCompute<
          typename system::variables_tag,
          ::Events::Tags::ObserverMesh<volume_dim>,
          ::Events::Tags::ObserverInverseJacobian<
              volume_dim, Frame::ElementLogical, Frame::Inertial>,
          typename system::gradient_variables,
          ::Events::Tags::ObserverCoordinates<volume_dim, Frame::Inertial>>>;

  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
   private:
    using host_classes = host_metavars::factory_creation::factory_classes;

   public:
    using factory_classes = tmpl::map<
        tmpl::pair<ah::Criterion, tmpl::at<host_classes, ah::Criterion>>,
        tmpl::pair<ylm::InitialShape<Frame::Distorted>,
                   tmpl::at<host_classes, ylm::InitialShape<Frame::Distorted>>>,
        tmpl::pair<ylm::InitialShape<Frame::Inertial>,
                   tmpl::at<host_classes, ylm::InitialShape<Frame::Inertial>>>,
        tmpl::pair<
            evolution::initial_data::InitialData,
            tmpl::at<host_classes, evolution::initial_data::InitialData>>,
        tmpl::pair<DenseTrigger, tmpl::at<host_classes, DenseTrigger>>,
        tmpl::pair<DomainCreator<volume_dim>,
                   tmpl::at<host_classes, DomainCreator<volume_dim>>>,
        tmpl::pair<Event,
                   tmpl::flatten<tmpl::list<
                       ah::Events::FindApparentHorizon<AhA>,
                       ah::Events::FindApparentHorizon<AhB>,
                       ah::Events::FindCommonHorizon<AhC, observe_fields,
                                                     non_tensor_compute_tags>,
                       gh::bbh::Events::CheckConstraintThresholds,
                       intrp::Events::InterpolateWithoutInterpComponent<
                           3, BondiSachs, source_vars_no_deriv>,
                       intrp::Events::InterpolateWithoutInterpComponent<
                           3, ExcisionBoundaryA, ah::source_vars<3>>,
                       intrp::Events::InterpolateWithoutInterpComponent<
                           3, ExcisionBoundaryB, ah::source_vars<3>>,
                       Events::Completion,
                       dg::Events::field_observations<
                           volume_dim, observe_fields, non_tensor_compute_tags>,
                       control_system::metafunctions::control_system_events<
                           control_systems>,
                       control_system::CleanFunctionsOfTime,
                       Events::time_events<system>,
                       dg::Events::ObserveTimeStepVolume<system>,
                       dg::Events::ChangeFixedLtsRatio<volume_dim>>>>,
        tmpl::pair<evolution::BoundaryCorrection,
                   tmpl::at<host_classes, evolution::BoundaryCorrection>>,
        tmpl::pair<control_system::size::State,
                   tmpl::at<host_classes, control_system::size::State>>,
        tmpl::pair<gh::BoundaryConditions::BoundaryCondition<volume_dim>,
                   tmpl::at<host_classes, gh::BoundaryConditions::
                                              BoundaryCondition<volume_dim>>>,
        tmpl::pair<gh::gauges::GaugeCondition,
                   tmpl::at<host_classes, gh::gauges::GaugeCondition>>,
        tmpl::pair<MathFunction<1, Frame::Inertial>,
                   tmpl::at<host_classes, MathFunction<1, Frame::Inertial>>>,
        tmpl::pair<PhaseChange,
                   tmpl::push_back<
                       PhaseControl::factory_creatable_classes,
                       gh::bbh::phase_control::CheckpointAndExitIfComplete>>,
        tmpl::pair<
            StepChooser<StepChooserUse::LtsStep>,
            tmpl::at<host_classes, StepChooser<StepChooserUse::LtsStep>>>,
        tmpl::pair<StepChooser<StepChooserUse::Slab>,
                   tmpl::at<host_classes, StepChooser<StepChooserUse::Slab>>>,
        tmpl::pair<TimeSequence<double>,
                   tmpl::at<host_classes, TimeSequence<double>>>,
        tmpl::pair<TimeSequence<std::uint64_t>,
                   tmpl::at<host_classes, TimeSequence<std::uint64_t>>>,
        tmpl::pair<TimeStepper, tmpl::at<host_classes, TimeStepper>>,
        tmpl::pair<Trigger, tmpl::at<host_classes, Trigger>>,
        tmpl::pair<Filters::Filter<volume_dim,
                                   typename system::variables_tag::tags_list>,
                   tmpl::at<host_classes,
                            Filters::Filter<
                                volume_dim,
                                typename system::variables_tag::tags_list>>>>;
  };

  using const_global_cache_tags = host_metavars::const_global_cache_tags;
  using mutable_global_cache_tags = host_metavars::mutable_global_cache_tags;
  using equal_rate_regions = host_metavars::equal_rate_regions;

  using observed_reduction_data_tags =
      observers::collect_reduction_data_tags<tmpl::push_back<
          tmpl::at<typename factory_creation::factory_classes, Event>,
          typename ExcisionBoundaryA::post_interpolation_callbacks,
          typename ExcisionBoundaryB::post_interpolation_callbacks>>;

  static constexpr auto default_phase_order =
      std::array{Parallel::Phase::Initialization, Parallel::Phase::Register,
                 Parallel::Phase::InitializeTimeStepperHistory,
                 Parallel::Phase::Evolve, Parallel::Phase::Exit};

  using patch_tag = gh::patches::Tags::Patch;
  // With local time stepping, the patches change their step as the elements
  // do (`ChangeStepSize` in `evolution::dg::Actions::ComputeTimeDerivative`),
  // to the step of their equal-rate region
  using patch_step_actions = tmpl::list<
      Actions::MutateApply<ChangeStepSize<
          tmpl::list<>, evolution::patches::ChangeStepSizeCacheTag>>,
      evolution::patches::Actions::SendBoundaryData<patch_tag>,
      evolution::patches::Actions::ReceiveBoundaryData<patch_tag>,
      evolution::patches::Actions::ComputeTimeDerivative<patch_tag>,
      evolution::patches::Actions::RunEventsAndDenseTriggers<patch_tag>,
      evolution::patches::Actions::UpdateVariables<patch_tag>,
      evolution::patches::Actions::ChangeTimeStepperOrder<patch_tag>,
      evolution::patches::Actions::CleanHistory<patch_tag>>;
  using patch_component = evolution::patches::PatchElementArray<
      EvolutionMetavarsWithPatches,
      tmpl::list<
          Parallel::PhaseActions<
              Parallel::Phase::Initialization,
              tmpl::list<
                  // The time stepper tags of the elements of patches (see
                  // `evolution::dg::dg_patch::make_element_box`), as for the
                  // GhValenciaDivClean patches with control systems
                  Initialization::Actions::InitializeItems<
                      Initialization::TimeStepping<EvolutionMetavarsWithPatches,
                                                   TimeStepper, false, true>>,
                  Initialization::Actions::InitializeItems<
                      evolution::patches::InitializeElementCacheItems<
                          EvolutionMetavarsWithPatches, use_control_systems>>,
                  // Set by `gh::bbh::CompletionSingleton` once the completion
                  // criteria are met, as for the elements of a
                  // `DgElementArray`
                  Initialization::Actions::AddSimpleTags<
                      gh::bbh::Actions::InitializeElementCompletionRequested>,
                  gh::patches::Actions::InitializePatch,
                  // The target points, which the patch receives as the
                  // elements of a `DgElementArray` do and gives to the
                  // interpolation events of its elements
                  intrp::Actions::ElementInitInterpPoints<
                      volume_dim, interpolation_target_tags>,
                  // As the elements of a `DgElementArray`, so that the patches
                  // have the measurements of the control systems among their
                  // dense triggers
                  control_system::Actions::InitializeMeasurements<
                      control_systems>,
                  Parallel::Actions::TerminatePhase>>,
          Parallel::PhaseActions<
              Parallel::Phase::InitializeTimeStepperHistory,
              evolution::patches::Actions::self_start_procedure<
                  patch_tag, patch_step_actions>>,
          Parallel::PhaseActions<
              Parallel::Phase::Register,
              tmpl::list<
                  evolution::patches::Actions::RegisterWithObservers<patch_tag>,
                  Parallel::Actions::TerminatePhase>>,
          // The observers don't keep the registrations across checkpoints
          Parallel::PhaseActions<
              Parallel::Phase::Restart,
              tmpl::list<
                  gh::patches::Actions::RebuildPatch,
                  evolution::patches::Actions::RegisterWithObservers<patch_tag>,
                  Parallel::Actions::TerminatePhase>>,
          Parallel::PhaseActions<
              Parallel::Phase::WriteCheckpoint,
              tmpl::list<evolution::patches::Actions::RunEventsAndTriggers<
                             Triggers::WhenToCheck::AtCheckpoints, patch_tag>,
                         Parallel::Actions::TerminatePhase>>,
          Parallel::PhaseActions<Parallel::Phase::PostFailureCleanup,
                                 tmpl::list<evolution::patches::Actions::
                                                RunEventsOnFailure<patch_tag>,
                                            Parallel::Actions::TerminatePhase>>,
          Parallel::PhaseActions<
              Parallel::Phase::Evolve,
              tmpl::flatten<tmpl::list<
                  ::domain::Actions::CheckFunctionsOfTimeAreReady<volume_dim>,
                  evolution::patches::Actions::RunEventsAndTriggers<
                      Triggers::WhenToCheck::AtSteps, patch_tag>,
                  evolution::patches::Actions::RunEventsAndTriggers<
                      Triggers::WhenToCheck::AtSlabs, patch_tag>,
                  Actions::ChangeSlabSize,
                  evolution::dg::Actions::ChangeFixedLtsRatio,
                  patch_step_actions, Actions::MutateApply<AdvanceTime<>>,
                  evolution::patches::Actions::CheckLastStepAtSlabBoundaries<
                      patch_tag>,
                  PhaseControl::Actions::ExecutePhaseChange>>>>>;

  // The interpolation targets interpolate from the elements of the patches
  using gh_dg_element_array = patch_component;
  using interpolating_component = patch_component;
  using patch_table_tag =
      evolution::dg::subcell::patches::Tags::DgOnlyPatchTable<volume_dim>;
  // The boundary conditions on external boundaries that DG patches apply
  using dg_patch_boundary_conditions =
      gh::dg_patch::BoundaryFaces::boundary_conditions;

  // The patches register their elements with the observers themselves
  struct registration
      : tt::ConformsTo<Parallel::protocols::RegistrationMetavariables> {
    using element_registrars = tmpl::map<>;
  };

  using control_system_horizon_metavars =
      control_system::metafunctions::horizon_metavars<control_systems>;
  using control_components =
      control_system::control_components<EvolutionMetavarsWithPatches,
                                         control_systems>;

  using component_list = tmpl::flatten<tmpl::list<
      observers::Observer<EvolutionMetavarsWithPatches>,
      observers::ObserverWriter<EvolutionMetavarsWithPatches>, patch_component,
      gh::bbh::CompletionSingleton<EvolutionMetavarsWithPatches>,
      ah::Component<EvolutionMetavarsWithPatches, AhA>,
      ah::Component<EvolutionMetavarsWithPatches, AhB>,
      ah::Component<EvolutionMetavarsWithPatches, AhC>,
      tmpl::transform<
          control_system_horizon_metavars,
          tmpl::bind<ah::Component, tmpl::pin<EvolutionMetavarsWithPatches>,
                     tmpl::_1>>,
      tmpl::transform<
          interpolation_target_tags,
          tmpl::bind<intrp::InterpolationTarget,
                     tmpl::pin<EvolutionMetavarsWithPatches>, tmpl::_1>>,
      control_components>>;

  static constexpr Options::String help{
      "Evolve a binary black hole using the Generalized Harmonic formulation, "
      "with all elements on the device in DG patches\n"};
};
