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

#if defined(SPECTRE_KOKKOS) and defined(USE_FD_PATCHES) and USE_FD_PATCHES
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/BoundaryFacesKokkos.hpp"

/// The metavariables of `EvolutionMetavars` with the FD elements evolved on the
/// device in FD patches (`evolution::patches::PatchElementArray`, see
/// `grmhd::GhValenciaDivClean::fd_patch::Patch` for what is supported). The DG
/// elements are evolved on the host as in `EvolutionMetavars`, except that with
/// the option `Patches.DgPatches` those that can be are evolved on the device
/// in DG patches (see `evolution::dg::subcell::fd_patch::patch_table` and
/// `grmhd::GhValenciaDivClean::dg_patch::Patch`).
///
/// With control systems, the patches wait for the functions of time as the
/// elements do, switch the grid rotation if they hold the zeroth element, and
/// contribute to the measurements, which are reduced over the DG elements and
/// the patches (see `evolution::patches::Actions::RunEventsAndDenseTriggers`
/// and `evolution::patches::CombinedReduction`).
template <bool UseControlSystems, bool UseParametrizedDeleptonization,
          typename... InterpolationTargetTags>
struct EvolutionMetavarsWithFdPatches
    : public GhValenciaDivCleanTemplateBase<
          EvolutionMetavarsWithFdPatches<UseControlSystems,
                                         UseParametrizedDeleptonization,
                                         InterpolationTargetTags...>,
          true, UseControlSystems, UseParametrizedDeleptonization> {
  static_assert(not UseParametrizedDeleptonization,
                "FD patches don't apply the parametrized deleptonization.");
  using base = GhValenciaDivCleanTemplateBase<
      EvolutionMetavarsWithFdPatches<UseControlSystems,
                                     UseParametrizedDeleptonization,
                                     InterpolationTargetTags...>,
      true, UseControlSystems, UseParametrizedDeleptonization>;
  using const_global_cache_tags = typename base::const_global_cache_tags;
  using observed_reduction_data_tags =
      typename base::observed_reduction_data_tags;
  using factory_creation = typename base::factory_creation;
  using registration = typename base::registration;

  static constexpr bool use_patches = true;
  using patch_component = typename base::fd_patch_component;
  using patch_table_tag = evolution::dg::subcell::fd_patch::Tags::PatchTable<3>;
  // The boundary conditions on external boundaries that DG patches apply
  using dg_patch_boundary_conditions =
      grmhd::GhValenciaDivClean::dg_patch::BoundaryFaces::boundary_conditions;
  // The DG elements and the patches agree on the slab size
  using slab_size_reduction = evolution::patches::SlabSizeReduction<
      patch_component, typename base::dg_element_array_component>;
  // Reductions over all elements, e.g. of the measurements of the control
  // systems
  using combined_reduction = evolution::patches::CombinedReduction<
      patch_component, typename base::dg_element_array_component>;
  using component_list =
      tmpl::push_back<typename base::component_list, patch_component>;

  static constexpr Options::String help{
      "Evolve the Valencia formulation of the GRMHD system with divergence "
      "cleaning, coupled to a dynamic spacetime evolved with the Generalized "
      "Harmonic formulation, with the FD elements on the device\n"};
};
#endif  // SPECTRE_KOKKOS and USE_FD_PATCHES
