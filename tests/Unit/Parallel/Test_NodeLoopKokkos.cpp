// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <converse.h>
#include <cstddef>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "Options/String.hpp"
#include "Parallel/Algorithms/AlgorithmSingleton.hpp"
#include "Parallel/CharmMain.tpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "Utilities/TMPL.hpp"

namespace {
struct RunLoops {
  template <typename ParallelComponent, typename DbTagList,
            typename Metavariables, typename ArrayIndex>
  static void apply(db::DataBox<DbTagList>& /*box*/,
                    const Parallel::GlobalCache<Metavariables>& /*cache*/,
                    const ArrayIndex& /*array_index*/) {
    // Each index is called once, and the other PEs help while this one is
    // busy
    constexpr size_t size = 200;
    std::vector<std::atomic<size_t>> calls(size);
    std::mutex mutex{};
    std::set<int> pes{};
    Parallel::parallel_for_on_node(size, [&](const size_t i) {
      std::this_thread::sleep_for(std::chrono::microseconds(500));
      ++calls[i];
      const std::scoped_lock lock{mutex};
      pes.insert(CmiMyPe());
    });
    for (size_t i = 0; i < size; ++i) {
      SPECTRE_PARALLEL_REQUIRE(calls[i].load() == 1);
    }
    SPECTRE_PARALLEL_REQUIRE(pes.contains(CmiMyPe()));
    SPECTRE_PARALLEL_REQUIRE(pes.size() > 1);

    // Loops too small to share run here
    pes.clear();
    Parallel::parallel_for_on_node(1, [&](const size_t /*i*/) {
      const std::scoped_lock lock{mutex};
      pes.insert(CmiMyPe());
    });
    SPECTRE_PARALLEL_REQUIRE(pes == std::set<int>{CmiMyPe()});
    Parallel::parallel_for_on_node(
        0, [](const size_t /*i*/) { ERROR("Called for an empty loop"); });

    // The first exception is rethrown here once the loop is done
    std::atomic<size_t> done{0};
    std::string message{};
    try {
      Parallel::parallel_for_on_node(size, [&](const size_t i) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        ++done;
        if (i == 57) {
          throw std::runtime_error("Failed at 57");
        }
      });
    } catch (const std::runtime_error& error) {
      message = error.what();
    }
    SPECTRE_PARALLEL_REQUIRE(message == "Failed at 57");
    SPECTRE_PARALLEL_REQUIRE(done.load() == size);
  }
};

template <class Metavariables>
struct TestSingleton {
  using chare_type = Parallel::Algorithms::Singleton;
  static constexpr bool checkpoint_data = false;
  using array_index = int;
  using metavariables = Metavariables;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Initialization, tmpl::list<>>>;
  using simple_tags_from_options = Parallel::get_simple_tags_from_options<
      Parallel::get_initialization_actions_list<phase_dependent_action_list>>;

  static void execute_next_phase(
      const Parallel::Phase next_phase,
      const Parallel::CProxy_GlobalCache<Metavariables>& global_cache) {
    auto& local_cache = *Parallel::local_branch(global_cache);
    auto& my_proxy =
        Parallel::get_parallel_component<TestSingleton>(local_cache);
    my_proxy.start_phase(next_phase);
    if (next_phase == Parallel::Phase::Execute) {
      Parallel::simple_action<RunLoops>(my_proxy);
    }
  }
};

struct TestMetavariables {
  using component_list = tmpl::list<TestSingleton<TestMetavariables>>;

  static constexpr Options::String help =
      "An executable for testing Parallel::parallel_for_on_node";

  static constexpr std::array<Parallel::Phase, 3> default_phase_order{
      {Parallel::Phase::Initialization, Parallel::Phase::Execute,
       Parallel::Phase::Exit}};

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& /*p*/) {}
};
}  // namespace

extern "C" void CkRegisterMainModule() {
  Parallel::charmxx::register_main_module<TestMetavariables>();
  Parallel::charmxx::register_init_node_and_proc({}, {});
}
