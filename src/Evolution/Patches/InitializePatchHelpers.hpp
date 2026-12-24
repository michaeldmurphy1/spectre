// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <typeinfo>
#include <unistd.h>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "Evolution/Patches/ChangeFixedLtsRatio.hpp"
#include "Evolution/Patches/CurrentPatchTable.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/PrepareExchangeKokkos.hpp"
#include "Evolution/Patches/RepatchKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Info.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Tags.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Time/Tags/FixedLtsRatio.hpp"
#include "Time/Tags/StepperErrorTolerancesCompute.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Tags/VariableOrderAlgorithm.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// Helpers of the actions of the systems that set up their patches
namespace evolution::patches {
namespace Tags {
/// The processor (PE) of each patch, as `evolution::patches::PatchElementArray`
/// placed them (see `evolution::patches::PatchTable::procs()`), which decides
/// which neighbor patches exchange data in device memory. Kept in the DataBox
/// for restarts from checkpoints, which don't restore the
/// `Parallel::ResourceInfo` that placed the patches.
struct PatchProcs : db::SimpleTag {
  using type = std::vector<size_t>;
};
}  // namespace Tags

/// The tags of the DataBox of a patch for rebuilding the patches and for local
/// time stepping, which the actions that set up patches add
using repatch_and_lts_tags = tmpl::list<
    Tags::CurrentPatchTable<3>, Tags::NextPatchTable<3>,
    Tags::TroubledElements<3>, Tags::PatchesChange, Tags::NumberOfRepatches,
    Tags::RepatchTiming, Tags::OwnElementStates<3>, Tags::StatesOnOtherGrid<3>,
    Tags::RepatchPending, ::Tags::FixedLtsRatio, Tags::FixedLtsRatioRequests>;

/// ERRORs unless the patch `patch` of the `patch_table` is on this processor
/// (as placed in the `procs`), and prepares its exchange of data with other
/// patches (see `prepare_exchange()`)
template <typename Metavariables>
void prepare_patch(const PatchTable<3>& patch_table, const size_t patch,
                   const std::vector<size_t>& procs,
                   const Parallel::GlobalCache<Metavariables>& cache) {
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
  // E.g. after a rebuild of the patches
  prepare_exchange(patch, procs, cache);
}

/// Prints the kind, size, cost, partition and place of the patch, with the
/// thread of its processor (whose CUDA calls profilers attribute to it, e.g.
/// to tell the kernels of the patches apart)
template <typename Metavariables>
void print_patch(const PatchTable<3>& patch_table,
                 const Parallel::GlobalCache<Metavariables>& cache,
                 const int array_index) {
  using Kind = PatchTable<3>::Kind;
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
      number_of_elements * PatchTable<3>::number_of_points(kind),
      static_cast<double>(number_of_elements) * PatchTable<3>::cost(kind),
      patch_table.partition(patch), Parallel::my_proc<size_t>(cache),
      Parallel::my_node<size_t>(cache), thread);
}

/// The tolerances of the error estimates of the time stepper that the step
/// choosers of the events at slabs need, for the evolved variables of
/// `VariablesTag`, as `::Tags::StepperErrorTolerancesCompute` gives them to an
/// element (patches have no `::Tags::LtsStepChoosers`, see
/// `evolution::patches::ChangeStepSizeCacheTag`)
template <typename VariablesTag, typename DbTagsList>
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
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
