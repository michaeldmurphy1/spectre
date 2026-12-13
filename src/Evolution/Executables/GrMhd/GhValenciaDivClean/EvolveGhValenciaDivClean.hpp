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

#if defined(SPECTRE_KOKKOS) and defined(USE_PATCHES) and USE_PATCHES
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/BoundaryFacesKokkos.hpp"

/// The metavariables of `EvolutionMetavars` with all elements evolved on the
/// device in patches (`evolution::patches::PatchElementArray`): the FD
/// elements in FD patches (see `grmhd::GhValenciaDivClean::fd_patch::Patch`)
/// and the DG elements in DG patches (see
/// `grmhd::GhValenciaDivClean::dg_patch::Patch`). There is no
/// `DgElementArray`, and the patch table ERRORs for elements that patches
/// can't evolve (see `evolution::dg::subcell::patches::patch_table`).
///
/// With control systems, the patches wait for the functions of time as the
/// elements do, switch the grid rotation if they hold the zeroth element, and
/// contribute to the measurements (see
/// `evolution::patches::Actions::RunEventsAndDenseTriggers`). The
/// interpolation targets send their points to the patches, which run the
/// interpolation events on their elements that contain target points (see
/// `evolution::patches::Actions::RunEventsAndTriggers`).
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
  // The patches run the interpolation events of their elements
  using interpolating_component = patch_component;
  using patch_table_tag = evolution::dg::subcell::patches::Tags::PatchTable<3>;
  // The boundary conditions on external boundaries that DG patches apply
  using dg_patch_boundary_conditions =
      grmhd::GhValenciaDivClean::dg_patch::BoundaryFaces::boundary_conditions;
  using component_list = tmpl::flatten<tmpl::list<
      observers::Observer<EvolutionMetavarsWithPatches>,
      observers::ObserverWriter<EvolutionMetavarsWithPatches>,
      control_system::control_components<EvolutionMetavarsWithPatches,
                                         typename base::control_systems>,
      intrp::InterpolationTarget<EvolutionMetavarsWithPatches,
                                 InterpolationTargetTags>...,
      patch_component>>;

  static constexpr Options::String help{
      "Evolve the Valencia formulation of the GRMHD system with divergence "
      "cleaning, coupled to a dynamic spacetime evolved with the Generalized "
      "Harmonic formulation, with all elements on the device in patches\n"};
};
#endif  // SPECTRE_KOKKOS and USE_PATCHES
