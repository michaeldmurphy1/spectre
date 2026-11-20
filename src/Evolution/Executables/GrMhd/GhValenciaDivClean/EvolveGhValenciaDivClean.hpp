// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <vector>

#include "Evolution/DgSubcell/GetTciDecision.hpp"
#include "Evolution/DgSubcell/NeighborReconstructedFaceSolution.hpp"
#include "Evolution/DgSubcell/NeighborTciDecision.hpp"
#include "Evolution/Executables/GrMhd/GhValenciaDivClean/GhValenciaDivCleanBase.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Factory.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Evolution/VariableFixing/Tags.hpp"
#include "ParallelAlgorithms/Interpolation/Callbacks/ObserveTimeSeriesOnSurface.hpp"
#include "ParallelAlgorithms/Interpolation/InterpolationTarget.hpp"
#include "ParallelAlgorithms/Interpolation/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Surfaces/Tags.hpp"
#include "Utilities/TMPL.hpp"

template <bool UseControlSystems, bool UseParametrizedDeleptonization,
          typename... InterpolationTargetTags>
struct EvolutionMetavars
    : public GhValenciaDivCleanTemplateBase<
          EvolutionMetavars<UseControlSystems, UseParametrizedDeleptonization,
                            InterpolationTargetTags...>,
          true, UseControlSystems, UseParametrizedDeleptonization> {
  using base = GhValenciaDivCleanTemplateBase<
      EvolutionMetavars<UseControlSystems, UseParametrizedDeleptonization,
                        InterpolationTargetTags...>,
      true, UseControlSystems, UseParametrizedDeleptonization>;
  using const_global_cache_tags = typename base::const_global_cache_tags;
  using observed_reduction_data_tags =
      typename base::observed_reduction_data_tags;
  using component_list = typename base::component_list;
  using factory_creation = typename base::factory_creation;
  using registration = typename base::registration;

  static constexpr Options::String help{
      "Evolve the Valencia formulation of the GRMHD system with divergence "
      "cleaning, coupled to a dynamic spacetime evolved with the Generalized "
      "Harmonic formulation\n"};
};

#ifdef SPECTRE_KOKKOS
/// The metavariables of `EvolutionMetavars` with the FD elements evolved on the
/// device in FD patches (`evolution::patches::PatchElementArray`, see
/// `grmhd::GhValenciaDivClean::fd_patch::Patch` for what is supported). The DG
/// elements are evolved on the host as in `EvolutionMetavars`.
///
/// With control systems, the patches wait for the functions of time as the
/// elements do and switch the grid rotation if they hold the zeroth element,
/// but they don't contribute to the measurements yet, which is an error at the
/// first step after the self start (see
/// `evolution::patches::Actions::RunEventsAndDenseTriggers`).
template <bool UseControlSystems, bool UseParametrizedDeleptonization,
          typename... InterpolationTargetTags>
struct EvolutionMetavarsWithPatches
    : public GhValenciaDivCleanTemplateBase<
          EvolutionMetavarsWithPatches<UseControlSystems,
                                       UseParametrizedDeleptonization,
                                       InterpolationTargetTags...>,
          true, UseControlSystems, UseParametrizedDeleptonization> {
  static_assert(not UseParametrizedDeleptonization,
                "Patches don't apply the parametrized deleptonization.");
  static_assert(sizeof...(InterpolationTargetTags) == 0,
                "Patches don't run interpolation events.");
  using base = GhValenciaDivCleanTemplateBase<
      EvolutionMetavarsWithPatches<UseControlSystems,
                                   UseParametrizedDeleptonization,
                                   InterpolationTargetTags...>,
      true, UseControlSystems, UseParametrizedDeleptonization>;
  using const_global_cache_tags = typename base::const_global_cache_tags;
  using observed_reduction_data_tags =
      typename base::observed_reduction_data_tags;
  using factory_creation = typename base::factory_creation;
  // The patches register their elements with the observers themselves
  struct registration
      : tt::ConformsTo<Parallel::protocols::RegistrationMetavariables> {
    using element_registrars = tmpl::map<>;
  };

  using patch_component = typename base::patch_component;
  using patch_table_tag = evolution::dg::subcell::patches::Tags::PatchTable<3>;
  // The DG elements and the patches agree on the slab size
  using slab_size_reduction = evolution::patches::SlabSizeReduction<
      patch_component, typename base::dg_element_array_component>;
  using component_list =
      tmpl::push_back<typename base::component_list, patch_component>;

  static constexpr Options::String help{
      "Evolve the Valencia formulation of the GRMHD system with divergence "
      "cleaning, coupled to a dynamic spacetime evolved with the Generalized "
      "Harmonic formulation, with all elements on the device in patches\n"};
};
#endif  // SPECTRE_KOKKOS
