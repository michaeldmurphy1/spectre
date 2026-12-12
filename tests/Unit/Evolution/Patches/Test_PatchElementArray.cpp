// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Creators/RegisterDerivedWithCharm.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Evolution/Patches/PatchElementArray.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/Tags.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Options/String.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/Algorithms/AlgorithmSingleton.hpp"
#include "Parallel/CharmMain.tpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Info.hpp"
#include "Parallel/Invoke.hpp"
#include "Parallel/Local.hpp"
#include "Parallel/Main.hpp"
#include "Parallel/ParallelComponentHelpers.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

namespace PUP {
class er;
}  // namespace PUP

// All elements are in the `PatchElementArray`, one member per patch on the
// processor that the patch table gives it, and the executable has no
// `DgElementArray`. Each patch reports its elements and processor to a
// singleton, which checks in the `Testing` phase that every element of the
// domain is in exactly one patch.
namespace PatchElementArrayTest {
using Kind = evolution::patches::PatchTable<2>::Kind;

// A system without boundary conditions, so the domain has none
struct System {};

namespace OptionTags {
// The group of the options of patches, which also holds those that the
// actions of the `PatchElementArray` use
using Group = evolution::patches::OptionTags::PatchesGroup;

struct FdColumns {
  using type = size_t;
  static constexpr Options::String help{
      "The number of columns of elements (in x, starting at the lower bound) "
      "in FD patches. The others are in DG patches."};
  using group = Group;
};

struct MaxElementsPerPatch {
  using type = size_t;
  static constexpr Options::String help{
      "The largest number of elements in a patch"};
  using group = Group;
};
}  // namespace OptionTags

namespace Tags {
struct PatchTable : db::SimpleTag {
  using type = evolution::patches::PatchTable<2>;
  using option_tags =
      tmpl::list<domain::OptionTags::DomainCreator<2>, OptionTags::FdColumns,
                 OptionTags::MaxElementsPerPatch>;
  static constexpr bool pass_metavariables = false;
  static type create_from_options(
      const std::unique_ptr<::DomainCreator<2>>& domain_creator,
      const size_t fd_columns, const size_t max_elements_per_patch) {
    const auto domain = domain_creator->create_domain();
    return {domain.blocks(), domain_creator->initial_refinement_levels(),
            [fd_columns](const Element<2>& element) {
              return Kind{
                  element.id().segment_id(0).index() < fd_columns
                      ? evolution::patches::Method::FiniteDifference
                      : evolution::patches::Method::DiscontinuousGalerkin,
                  Mesh<2>{4, Spectral::Basis::Legendre,
                          Spectral::Quadrature::GaussLobatto}};
            },
            max_elements_per_patch};
  }
};

// The elements and processors of the patches that reported
struct PatchReports : db::SimpleTag {
  using type =
      std::unordered_map<int, std::pair<std::vector<ElementId<2>>, size_t>>;
};
}  // namespace Tags

template <class Metavariables>
struct Registry;

namespace Actions {
struct InitializeRegistry {
  using simple_tags_from_options =
      tmpl::list<domain::Tags::InitialRefinementLevels<2>>;
  using simple_tags = tmpl::list<Tags::PatchReports>;
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& /*box*/,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& /*array_index*/, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};

// Simple action on the `Registry`
struct Record {
  template <typename ParallelComponent, typename DbTagsList,
            typename Metavariables, typename ArrayIndex>
  static void apply(db::DataBox<DbTagsList>& box,
                    const Parallel::GlobalCache<Metavariables>& /*cache*/,
                    const ArrayIndex& /*array_index*/, const int patch,
                    std::vector<ElementId<2>> element_ids, const size_t proc) {
    db::mutate<Tags::PatchReports>(
        [&](const gsl::not_null<typename Tags::PatchReports::type*> reports) {
          SPECTRE_PARALLEL_REQUIRE(
              reports->emplace(patch, std::pair{std::move(element_ids), proc})
                  .second);
        },
        make_not_null(&box));
  }
};

// A patch is on the processor that the patch table gives it, avoiding the
// processors that `Main` passes as `procs_to_ignore` to `allocate_array`
struct ReportPatch {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& /*box*/,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int patch,
      const ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    const auto& patch_table = Parallel::get<Tags::PatchTable>(cache);
    SPECTRE_PARALLEL_REQUIRE(static_cast<size_t>(patch) <
                             patch_table.number_of_patches());
    const auto& procs_to_ignore = cache.get_resource_info().procs_to_ignore();
    const size_t my_proc = Parallel::my_proc<size_t>(cache);
    SPECTRE_PARALLEL_REQUIRE(patch_table.procs(cache, procs_to_ignore)
                                 .at(static_cast<size_t>(patch)) == my_proc);
    SPECTRE_PARALLEL_REQUIRE(not procs_to_ignore.contains(my_proc));
    Parallel::simple_action<Record>(
        Parallel::get_parallel_component<Registry<Metavariables>>(cache), patch,
        patch_table.element_ids(static_cast<size_t>(patch)), my_proc);
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};

// All patches reported, and every element of the domain is in exactly one of
// them, at its location in the table
struct CheckReports {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& cache,
      const ArrayIndex& /*array_index*/, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const auto& patch_table = Parallel::get<Tags::PatchTable>(cache);
    const auto& reports = db::get<Tags::PatchReports>(box);
    SPECTRE_PARALLEL_REQUIRE(reports.size() == patch_table.number_of_patches());
    std::unordered_set<ElementId<2>> element_ids{};
    std::unordered_set<size_t> procs{};
    for (const auto& [patch, report] : reports) {
      const auto& [patch_element_ids, proc] = report;
      for (size_t slot = 0; slot < patch_element_ids.size(); ++slot) {
        SPECTRE_PARALLEL_REQUIRE(
            element_ids.insert(patch_element_ids[slot]).second);
        SPECTRE_PARALLEL_REQUIRE(
            patch_table.location(patch_element_ids[slot]) ==
            (evolution::patches::PatchTable<2>::Location{
                static_cast<size_t>(patch), slot}));
      }
      procs.insert(proc);
    }
    const auto all_element_ids = initial_element_ids(
        db::get<domain::Tags::InitialRefinementLevels<2>>(box));
    SPECTRE_PARALLEL_REQUIRE(element_ids.size() == all_element_ids.size());
    for (const auto& element_id : all_element_ids) {
      SPECTRE_PARALLEL_REQUIRE(element_ids.contains(element_id));
    }
    Parallel::printf("%zu elements in %zu patches on %zu of %zu processors\n",
                     element_ids.size(), reports.size(), procs.size(),
                     Parallel::number_of_procs<size_t>(cache));
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};
}  // namespace Actions

template <class Metavariables>
struct Registry {
  using chare_type = Parallel::Algorithms::Singleton;
  static constexpr bool checkpoint_data = true;
  using metavariables = Metavariables;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Initialization,
                             tmpl::list<Actions::InitializeRegistry>>,
      Parallel::PhaseActions<Parallel::Phase::Testing,
                             tmpl::list<Actions::CheckReports>>>;
  using simple_tags_from_options = Parallel::get_simple_tags_from_options<
      Parallel::get_initialization_actions_list<phase_dependent_action_list>>;

  static void execute_next_phase(
      const Parallel::Phase next_phase,
      Parallel::CProxy_GlobalCache<Metavariables>& global_cache) {
    auto& local_cache = *Parallel::local_branch(global_cache);
    Parallel::get_parallel_component<Registry>(local_cache)
        .start_phase(next_phase);
  }
};
}  // namespace PatchElementArrayTest

struct Metavariables {
  static constexpr size_t volume_dim = 2;
  using system = PatchElementArrayTest::System;
  using patch_table_tag = PatchElementArrayTest::Tags::PatchTable;

  // No `DgElementArray`: all elements are in patches
  using component_list = tmpl::list<
      evolution::patches::PatchElementArray<
          Metavariables,
          tmpl::list<Parallel::PhaseActions<
              Parallel::Phase::Evolve,
              tmpl::list<PatchElementArrayTest::Actions::ReportPatch>>>>,
      PatchElementArrayTest::Registry<Metavariables>>;

  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<DomainCreator<2>, tmpl::list<domain::creators::Rectangle>>>;
  };

  static constexpr Options::String help{"Test the patch parallel component"};

  static constexpr std::array<Parallel::Phase, 4> default_phase_order{
      {Parallel::Phase::Initialization, Parallel::Phase::Evolve,
       Parallel::Phase::Testing, Parallel::Phase::Exit}};

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& /*p*/) {}
};

extern "C" void CkRegisterMainModule() {
  Parallel::charmxx::register_main_module<Metavariables>();
  Parallel::charmxx::register_init_node_and_proc(
      {&domain::creators::register_derived_with_charm}, {});
}
