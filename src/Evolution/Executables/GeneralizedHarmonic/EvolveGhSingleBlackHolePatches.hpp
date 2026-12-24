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
#include "Evolution/Executables/GeneralizedHarmonic/EvolveGhSingleBlackHole.hpp"
#include "Evolution/Executables/GeneralizedHarmonic/GeneralizedHarmonicBase.hpp"
#include "Evolution/Patches/ActionsKokkos.hpp"
#include "Evolution/Patches/ChangeFixedLtsRatio.hpp"
#include "Evolution/Patches/ElementCacheItems.hpp"
#include "Evolution/Patches/EventActionsKokkos.hpp"
#include "Evolution/Patches/PatchElementArray.hpp"
#include "Evolution/Patches/SelfStartKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/BoundaryFacesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Patches/InitializePatchKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "Options/FactoryHelpers.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Options/String.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "Parallel/Protocols/RegistrationMetavariables.hpp"
#include "ParallelAlgorithms/Actions/FunctionsOfTimeAreReady.hpp"
#include "ParallelAlgorithms/Actions/MutateApply.hpp"
#include "ParallelAlgorithms/Actions/TerminatePhase.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/Component.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/Events/FindApparentHorizon.hpp"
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
 * \brief The metavariables of `EvolveGhSingleBlackHolePatches`: the GH system
 * on a domain with a single excised black hole, with all elements on the
 * device in DG patches (see `gh::dg_patch::Patch` and
 * `evolution::patches::PatchElementArray`).
 *
 * \details As `EvolveGhSingleBlackHole` (whose apparent horizon,
 * interpolation targets and control systems it uses), without AMR, memory
 * monitoring and numeric initial data (for now), and with only the external
 * boundary conditions of `gh::dg_patch::BoundaryFaces`. The elements of the
 * patches find the apparent horizons and interpolate to the targets as those
 * of a `DgElementArray` do (see `evolution::patches::RunsOnElements`).
 */
struct EvolutionMetavarsWithPatches
    : public GeneralizedHarmonicTemplateBase<3> {
  static constexpr size_t volume_dim = 3;
  using gh_base = GeneralizedHarmonicTemplateBase<volume_dim>;
  using typename gh_base::const_global_cache_tags;
  using typename gh_base::equal_rate_regions;
  using typename gh_base::system;

  using host_metavars = EvolutionMetavars;
  using ApparentHorizon = host_metavars::ApparentHorizon;
  using ExcisionBoundary = host_metavars::ExcisionBoundary;
  using BondiSachs = host_metavars::BondiSachs;
  using control_systems = host_metavars::control_systems;
  static constexpr bool use_control_systems =
      host_metavars::use_control_systems;
  using interpolation_target_tags = host_metavars::interpolation_target_tags;
  using source_vars_no_deriv = host_metavars::source_vars_no_deriv;

  using observer_tags = detail::ObserverTags<volume_dim>;
  // The elements of patches have no derivatives of the evolved variables from
  // their time derivatives, so the events compute them
  using non_tensor_compute_tags = tmpl::push_back<
      typename observer_tags::non_tensor_compute_tags,
      ::Tags::DerivCompute<
          typename system::variables_tag,
          ::Events::Tags::ObserverMesh<volume_dim>,
          ::Events::Tags::ObserverInverseJacobian<
              volume_dim, Frame::ElementLogical, Frame::Inertial>,
          typename system::gradient_variables,
          ::Events::Tags::ObserverCoordinates<volume_dim, Frame::Inertial>>>;

  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<DenseTrigger,
                   tmpl::append<DenseTriggers::standard_dense_triggers,
                                control_system::control_system_triggers<
                                    control_systems>>>,
        tmpl::pair<DomainCreator<volume_dim>, domain_creators<volume_dim>>,
        tmpl::pair<
            Event,
            tmpl::flatten<tmpl::list<
                Events::Completion,
                dg::Events::field_observations<
                    volume_dim, typename observer_tags::observe_fields,
                    non_tensor_compute_tags>,
                Events::time_events<system>,
                dg::Events::ObserveTimeStepVolume<system>,
                dg::Events::ChangeFixedLtsRatio<volume_dim>,
                ah::Events::FindApparentHorizon<ApparentHorizon>,
                control_system::metafunctions::control_system_events<
                    control_systems>,
                control_system::CleanFunctionsOfTime,
                intrp::Events::InterpolateWithoutInterpComponent<
                    3, BondiSachs, source_vars_no_deriv>,
                intrp::Events::InterpolateWithoutInterpComponent<
                    3, ExcisionBoundary, ::ah::source_vars<volume_dim>>>>>,
        tmpl::pair<
            evolution::BoundaryCorrection,
            gh::BoundaryCorrections::standard_boundary_corrections<volume_dim>>,
        tmpl::pair<
            gh::BoundaryConditions::BoundaryCondition<volume_dim>,
            gh::BoundaryConditions::standard_boundary_conditions<volume_dim>>,
        tmpl::pair<gh::gauges::GaugeCondition, gh::gauges::all_gauges>,
        tmpl::pair<evolution::initial_data::InitialData,
                   tmpl::push_back<gh::Solutions::all_solutions<volume_dim>,
                                   evolution::initial_data::WithNoise>>,
        tmpl::pair<MathFunction<1, Frame::Inertial>,
                   MathFunctions::all_math_functions<1, Frame::Inertial>>,
        tmpl::pair<PhaseChange, PhaseControl::factory_creatable_classes>,
        tmpl::pair<StepChooser<StepChooserUse::LtsStep>,
                   StepChoosers::standard_step_choosers<system>>,
        tmpl::pair<StepChooser<StepChooserUse::Slab>,
                   tmpl::push_back<
                       StepChoosers::standard_slab_choosers<system>,
                       evolution::dg::StepChoosers::FixedLtsRatio<volume_dim>>>,
        tmpl::pair<TimeSequence<double>,
                   TimeSequences::all_time_sequences<double>>,
        tmpl::pair<TimeSequence<std::uint64_t>,
                   TimeSequences::all_time_sequences<std::uint64_t>>,
        tmpl::pair<TimeStepper, TimeSteppers::time_steppers>,
        tmpl::pair<Trigger, tmpl::append<Triggers::logical_triggers,
                                         Triggers::time_triggers>>,
        tmpl::pair<Filters::Filter<volume_dim,
                                   typename system::variables_tag::tags_list>,
                   gh::all_filters<volume_dim>>,
        tmpl::pair<ah::Criterion, ah::Criteria::standard_criteria>,
        tmpl::pair<ylm::InitialShape<Frame::Inertial>,
                   tmpl::list<ylm::InitialShapes::Sphere<Frame::Inertial>,
                              ylm::InitialShapes::FromFile<Frame::Inertial>,
                              ah::InitialShapes::KerrSchild<Frame::Inertial>>>,
        tmpl::pair<ylm::InitialShape<Frame::Distorted>,
                   tmpl::list<ylm::InitialShapes::Sphere<Frame::Distorted>,
                              ylm::InitialShapes::FromFile<Frame::Distorted>,
                              ah::InitialShapes::KerrSchild<Frame::Distorted>>>,
        tmpl::pair<control_system::size::State,
                   control_system::size::States::factory_creatable_states>>;
  };

  using observed_reduction_data_tags =
      observers::collect_reduction_data_tags<tmpl::push_back<
          tmpl::at<typename factory_creation::factory_classes, Event>,
          typename ExcisionBoundary::post_interpolation_callbacks>>;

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
                  Initialization::Actions::InitializeItems<
                      Initialization::TimeStepping<EvolutionMetavarsWithPatches,
                                                   TimeStepper, false, true>>,
                  Initialization::Actions::InitializeItems<
                      evolution::patches::InitializeElementCacheItems<
                          EvolutionMetavarsWithPatches, use_control_systems>>,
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
      ah::Component<EvolutionMetavarsWithPatches, ApparentHorizon>,
      control_components,
      tmpl::transform<
          control_system_horizon_metavars,
          tmpl::bind<ah::Component, tmpl::pin<EvolutionMetavarsWithPatches>,
                     tmpl::_1>>,
      tmpl::transform<
          interpolation_target_tags,
          tmpl::bind<intrp::InterpolationTarget,
                     tmpl::pin<EvolutionMetavarsWithPatches>, tmpl::_1>>>>;

  static constexpr Options::String help{
      "Evolve the Einstein field equations using the Generalized Harmonic "
      "formulation, on a domain with a single horizon and corresponding "
      "excised region, with all elements on the device in DG patches\n"};
};
