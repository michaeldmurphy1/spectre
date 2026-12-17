// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/LinearOperators/LogicalDerivativeStagesKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

// Benchmarks of how the work of the patches of a GPU is launched and how
// patches exchange face data (a lab for the questions of
// `arch_design/arena_segments.md`: what do one allocation per GPU, kernels
// over all patches at once, and reading neighbors' data directly buy?).
//
// The data of the patches ("segments") is either in one allocation per
// segment ("separate", as each patch owns its `PatchVariables` today) or in
// one "arena" for all segments, the segments one after the other (each
// starting at a multiple of 16 doubles) with one component stride for all,
// in the flat layout of `PatchVariables` (each component starts at a multiple
// of 128 bytes; the stride is 48 doubles more than the padded points).
//
// Experiment "launch": a kernel on all segments, launched
// - "seq": once per segment, all on one execution space instance (stream);
// - "streams": once per segment, segment `s` on instance `s % T` (T streams),
//   all launched from one host thread;
// - "threads": once per segment, on T host threads with an instance each,
//   segment `s` on thread `s % T`, each thread fencing its instance (as the
//   patches, each on its own processor and stream, do today);
// - "grouped": one launch over all segments in their separate allocations:
//   the per-segment functors in a table in device memory, and a table from
//   each chunk of 128 threads to its segment (the threads past the end of a
//   segment do nothing);
// - "grouped_shared": the same, but each team of (up to) 128 threads first
//   copies its segment's functor into shared memory, so that its threads read
//   the functor's views from there (as a launch reads them from the kernel
//   parameters) instead of from device memory;
// - "arena_seq", "arena_streams": as "seq" and "streams" on the data in the
//   arena (separates the effect of the allocation from that of the launches);
// - "arena_range": one launch over the whole arena (the colleague's design:
//   one allocation, one kernel over all grid points);
// - "arena_range_null": the same again, timed as a separate variant, which
//   measures the noise of the comparisons.
// The kernels are
// - "time_stepper": u + a0 h0 + a1 h1 + a2 h2 over 60 components, as the time
//   stepper's update of all evolved variables, in one loop over the whole
//   span of each allocation, as the stack's time stepper does, but over
//   (point, component) on a segment of the arena, whose span holds other
//   segments' data;
// - "time_stepper_indexed": the same, but always over (point, component), which
//   separates the cost of that indexing from the effect of the allocation;
// - "gh_time_derivative": `gh::TimeDerivativeOnDevice`, which launches its own
//   kernels, so it has no "grouped" variant;
// - "compute_fluxes" and "conservative_from_primitive": ValenciaDivClean,
//   through the functor of `apply_pointwise_on_device`.
// The segment sets are
// - "uniform_S<S>_N<N>": S equal segments with N grid points in total;
// - "bns_r50": the 11 patches of round 50's BNS run (the FD patch's 1,107,288
//   cells, 6 patches of 256 cubes of 7^3 points and one of 8, 14 shells, 4
//   filled and 8 hollow cylinders), and "bns_r50_split4" (each in 4);
// - "meshes_M<M>": M segments of different meshes (n^3 points, n from 4 to
//   12, as with p refinement) with about `MESH_POINTS` points in total.
//
// Experiment "exchange": the exchange of the packaged data of the faces of
// DG elements (GhValenciaDivClean's packaged data, `packaged_data_tags`) in a
// periodic lattice of elements with n^3 points, cut into P patches along the
// Z curve, each face reading its neighbor's face through a random one of the 8
// orientations of a square. Faces whose neighbor is in the same patch are
// read directly from the patch's packaged data (as `gather_exterior()` does
// today). Faces with neighbors in other patches:
// - "outbox": as today (`DeviceFaceExchange`): each patch copies those faces
//   into its outbox (one kernel), all streams are fenced (the device wait
//   before the notices), then each patch gathers from each neighbor patch's
//   outbox (one kernel per neighbor patch);
// - "outbox_table": the same, but one gather kernel per patch for all
//   neighbor patches (a table of the outboxes' faces);
// - "direct": no outboxes: one kernel per patch reads the neighbors'
//   packaged data directly (a table of the neighbors' faces, as an arena or a
//   table of pointers allows), still with the gather of the faces in the patch
//   as a separate kernel;
// - "direct_merged": one kernel per patch for all its faces;
// - "direct_global": one kernel for all faces of all patches.
// The patches' kernels run on T streams (patch p on stream p % T).
//
// Experiment "graphs": each segment runs a chain of kernels (`GRAPH_REPEATS`
// times conservative from primitive, fluxes and the time stepper update), as a
// patch runs a chain of kernels in a substep, launched
// - "seq", "streams", "threads": as in "launch" (per segment, on one stream,
//   on `GRAPH_STREAMS` streams, on a thread per segment up to 64);
// - "graph_seq" (CUDA only): all chains captured once into one CUDA graph
//   (stream capture in the calling thread), launched with one call;
// - "graph_branches" (CUDA only): each segment's chain captured as an
//   independent branch of one graph, so the GPU may run them concurrently,
//   launched with one call;
// - "graph_threads", "graph_streams" (CUDA only): a graph of each segment's
//   chain (as a graph per patch in today's design), launched from a thread
//   per segment (up to 64) or from one thread onto `GRAPH_STREAMS` streams;
// - "range": each kernel of the chain launched once over the arena of all
//   segments (the batched ideal).
// The segment sets are uniform (`GRAPH_SEGMENTS` x `GRAPH_POINTS`) and
// "meshes_M64". The capture and instantiation times are printed.
//
// Experiment "meshes" (several meshes in one patch, as p refinement makes
// them; all of the same basis, Legendre Gauss-Lobatto, with different
// extents): the elements of a mix, sorted by mesh, in an arena of segments
// (one per mesh, as the segments of a flat `PatchVariables`). The kernels:
// - "partial_derivatives": the derivatives of `MIX_COMPONENTS` components
//   with an inverse Jacobian (as GH's), launched
//   - "production_seq": the production `DevicePartialDerivatives` once per
//     mesh on one stream (the reference of the check);
//   - "variable": one launch over all elements, each team (a component of an
//     element) reading its element's mesh from a table (the same work of a
//     team as the production kernel's, `partial_derivatives_of_source`, but
//     with the data indexed through the element's offset), with the scratch
//     memory of the largest mesh for every team;
//   - "per_mesh_seq", "per_mesh_streams", "per_mesh_threads": that kernel
//     once per mesh, all on one stream, on `MIX_STREAMS` streams from one
//     thread, or from a thread per mesh (up to 64, each with its stream, as
//     one patch per mesh does today);
//   - "variable_shared": the same, each team first copying its mesh's stages
//     into shared memory;
//   - "binned": one such launch per bin of meshes whose points round up to
//     the same power of two (so each launch's scratch fits its meshes);
//   - "variable_null": "variable" again, the noise of the comparisons;
// - "face_slice": a copy of the face points of all components through a
//   table of their volume points (as the patches' gathers), "per_mesh_*" or
//   one launch ("variable", "variable_null").
// The mixes of `MIX_ELEMENTS` elements (each extent between the two
// `MIX_EXTENTS`): "uniform_<n>" (all n^3, n in `MIX_UNIFORM`), "random"
// (each extent of each element random, so almost every element has its own
// mesh, as with free p refinement), the same elements rounded up to even
// extents ("even") or to the isotropic mesh of their largest extent ("iso"),
// and "bimodal" (half the elements of the smallest, half of the largest mesh).
//
// Every configuration checks that all variants give bitwise the same results
// (the results are set to NaN before each variant's check run). The ctest run
// only does this on tiny sizes. The benchmarks run if the environment variable
// `SPECTRE_PATCH_EXECUTION_EXPERIMENTS` lists experiments ("launch",
// "exchange", or "all"). Each timed run starts with the GPU idle and the L2
// cache flushed (not timed); the time is from before the first launch to the
// end of all work (all instances fenced), and the "enqueue" time until the
// last launch returned. The variants of a configuration are timed
// interleaved, the order rotated in each round, so that drifts of the clock
// affect all equally.
//
// Other environment variables (all `SPECTRE_PATCH_EXECUTION_...`):
// `KERNELS`, `CASES`, `VARIANTS` (comma separated, restrict the
// configurations; `CASES` matches substrings), `STREAMS` (default 16,64),
// `UNIFORM_SEGMENTS`, `UNIFORM_POINTS`, `MESH_SEGMENTS`, `MESH_POINTS`,
// `EXCHANGE_PATCHES`, `EXCHANGE_EXTENTS`, `EXCHANGE_STREAMS`, `LATTICE`
// (three numbers), `REPEATS` (default 21), `WARMUPS` (default 3), `PASSES`
// (default 3), `CHECK` (0 skips the comparison, e.g. under a profiler),
// `FLUSH` (0 doesn't flush the L2 cache) and `OUTPUT` (the CSV file, default
// patch_execution.csv).
namespace {
using Exec = Kokkos::DefaultExecutionSpace;
using Strided2D = Kokkos::View<double**, Kokkos::LayoutStride>;
using ConstStrided2D = Kokkos::View<const double**, Kokkos::LayoutStride>;
using Strided3D = Kokkos::View<double***, Kokkos::LayoutStride>;
using ConstStrided3D = Kokkos::View<const double***, Kokkos::LayoutStride>;
using Unmanaged1D = Kokkos::View<double*, Kokkos::MemoryUnmanaged>;
using ConstUnmanaged1D = Kokkos::View<const double*, Kokkos::MemoryUnmanaged>;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>;

template <typename TagsList>
constexpr size_t number_of_components =
    Variables<TagsList>::number_of_independent_components;

// A multiple of 16 doubles (128 bytes)
size_t aligned(const size_t points) { return (points + 15) / 16 * 16; }

// The distance between the components of a flat allocation of `points`
// points, as in `PatchVariables`
size_t component_stride(const size_t points) { return aligned(points) + 48; }

// ---------------------------------------------------------------------------
// Settings

std::optional<std::string> environment(const std::string& name) {
  const std::string variable = "SPECTRE_PATCH_EXECUTION_" + name;
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value = std::getenv(variable.c_str());
  if (value == nullptr) {
    return std::nullopt;
  }
  return std::string{value};
}

std::vector<std::string> split(const std::string& list) {
  std::vector<std::string> result{};
  std::stringstream stream{list};
  std::string entry{};
  while (std::getline(stream, entry, ',')) {
    if (not entry.empty()) {
      result.push_back(entry);
    }
  }
  return result;
}

struct Settings {
  bool benchmark = false;
  std::vector<std::string> experiments{};
  // Restrictions, empty for none
  std::vector<std::string> kernels{};
  std::vector<std::string> cases{};
  std::vector<std::string> variants{};
  std::vector<size_t> streams{16, 64};
  size_t repeats = 21;
  size_t warmups = 3;
  size_t passes = 3;
  bool check = true;
  bool flush = true;
  std::vector<size_t> uniform_segments{1, 4, 16, 64, 256, 1024};
  std::vector<size_t> uniform_points{size_t{1} << 18, size_t{1} << 21};
  std::vector<size_t> mesh_segments{16, 64, 256};
  size_t mesh_points = size_t{1} << 21;
  // The smallest and largest extent of the meshes
  std::array<size_t, 2> mesh_extents{4, 12};
  // The sizes of the BNS segment sets are multiplied by this
  double bns_scale = 1.0;
  size_t time_stepper_components = 60;
  // The points of the random data that fills the segments (tiled)
  size_t tile_points = 4096;
  std::array<size_t, 3> lattice{16, 16, 8};
  std::vector<size_t> exchange_extents{5, 7};
  std::vector<size_t> exchange_patches{1, 8, 32, 128};
  std::vector<size_t> exchange_streams{1, 16};
  // Experiment "graphs": the segment sets, the repeats of each segment's chain
  // of kernels and the streams of the "streams" variant
  std::vector<size_t> graph_segments{8, 64, 256};
  std::vector<size_t> graph_points{size_t{1} << 16, size_t{1} << 18};
  size_t graph_repeats = 10;
  size_t graph_streams = 8;
  // Experiment "meshes": the numbers of elements, the smallest and largest
  // extent of the mixes, the extents of the uniform mixes, the components
  // and the streams of the "per_mesh_streams" variant
  std::vector<size_t> mix_elements{256, 1024, 4096};
  std::array<size_t, 2> mix_extents{6, 12};
  std::vector<size_t> mix_uniform_extents{6, 7, 8, 9, 10, 11, 12};
  size_t mix_components = 50;
  size_t mix_streams = 16;
  // 128 MiB, more than twice the L2 cache of a GH200
  size_t flush_doubles = size_t{1} << 24;
  std::string output = "patch_execution.csv";

  bool runs(const std::string& experiment) const {
    return std::ranges::any_of(experiments, [&](const std::string& entry) {
      return entry == experiment or entry == "all";
    });
  }
  static bool matches(const std::vector<std::string>& selection,
                      const std::string& value, const bool exact) {
    return selection.empty() or
           std::ranges::any_of(selection, [&](const std::string& entry) {
             return exact ? entry == value
                          : value.find(entry) != std::string::npos;
           });
  }
  bool kernel_selected(const std::string& kernel) const {
    return matches(kernels, kernel, true);
  }
  bool case_selected(const std::string& name) const {
    return matches(cases, name, false);
  }
  bool variant_selected(const std::string& variant) const {
    return matches(variants, variant, true);
  }
};

Settings benchmark_settings() {
  Settings settings{};
  const auto experiments = environment("EXPERIMENTS");
  if (not experiments.has_value()) {
    return settings;
  }
  settings.benchmark = true;
  settings.experiments = split(*experiments);
  const auto list = [](const std::string& name) {
    const auto value = environment(name);
    return value.has_value() ? split(*value) : std::vector<std::string>{};
  };
  const auto numbers = [&list](const std::string& name,
                               const std::vector<size_t>& fallback) {
    const auto entries = list(name);
    if (entries.empty()) {
      return fallback;
    }
    std::vector<size_t> result{};
    result.reserve(entries.size());
    for (const auto& entry : entries) {
      result.push_back(static_cast<size_t>(std::stod(entry)));
    }
    return result;
  };
  const auto number = [](const std::string& name, const double fallback) {
    const auto value = environment(name);
    return value.has_value() ? std::stod(*value) : fallback;
  };
  settings.kernels = list("KERNELS");
  settings.cases = list("CASES");
  settings.variants = list("VARIANTS");
  settings.streams = numbers("STREAMS", settings.streams);
  settings.uniform_segments =
      numbers("UNIFORM_SEGMENTS", settings.uniform_segments);
  settings.uniform_points = numbers("UNIFORM_POINTS", settings.uniform_points);
  settings.mesh_segments = numbers("MESH_SEGMENTS", settings.mesh_segments);
  settings.mesh_points = static_cast<size_t>(
      number("MESH_POINTS", static_cast<double>(settings.mesh_points)));
  settings.exchange_patches =
      numbers("EXCHANGE_PATCHES", settings.exchange_patches);
  settings.exchange_extents =
      numbers("EXCHANGE_EXTENTS", settings.exchange_extents);
  settings.exchange_streams =
      numbers("EXCHANGE_STREAMS", settings.exchange_streams);
  settings.graph_segments = numbers("GRAPH_SEGMENTS", settings.graph_segments);
  settings.graph_points = numbers("GRAPH_POINTS", settings.graph_points);
  settings.graph_repeats = static_cast<size_t>(
      number("GRAPH_REPEATS", static_cast<double>(settings.graph_repeats)));
  settings.graph_streams = static_cast<size_t>(
      number("GRAPH_STREAMS", static_cast<double>(settings.graph_streams)));
  settings.mix_elements = numbers("MIX_ELEMENTS", settings.mix_elements);
  const auto mix_extents = numbers(
      "MIX_EXTENTS", {settings.mix_extents[0], settings.mix_extents[1]});
  if (mix_extents.size() != 2 or mix_extents[0] < 2 or
      mix_extents[1] < mix_extents[0]) {
    ERROR(
        "SPECTRE_PATCH_EXECUTION_MIX_EXTENTS must be two extents (at least "
        "2, the smallest first)");
  }
  settings.mix_extents = {mix_extents[0], mix_extents[1]};
  settings.mix_uniform_extents =
      numbers("MIX_UNIFORM", settings.mix_uniform_extents);
  settings.mix_components = static_cast<size_t>(
      number("MIX_COMPONENTS", static_cast<double>(settings.mix_components)));
  settings.mix_streams = static_cast<size_t>(
      number("MIX_STREAMS", static_cast<double>(settings.mix_streams)));
  const auto lattice =
      numbers("LATTICE",
              {settings.lattice[0], settings.lattice[1], settings.lattice[2]});
  if (lattice.size() != 3) {
    ERROR("SPECTRE_PATCH_EXECUTION_LATTICE must be three numbers");
  }
  settings.lattice = {lattice[0], lattice[1], lattice[2]};
  settings.repeats = static_cast<size_t>(number("REPEATS", 21.0));
  settings.warmups = static_cast<size_t>(number("WARMUPS", 3.0));
  settings.passes = static_cast<size_t>(number("PASSES", 3.0));
  settings.check = number("CHECK", 1.0) != 0.0;
  settings.flush = number("FLUSH", 1.0) != 0.0;
  settings.output = environment("OUTPUT").value_or(settings.output);
  return settings;
}

// Tiny sizes for the ctest run, which only checks that the variants agree
Settings check_settings() {
  Settings settings{};
  settings.experiments = {"all"};
  settings.streams = {3};
  settings.repeats = 1;
  settings.warmups = 0;
  settings.passes = 1;
  settings.uniform_segments = {1, 3, 5};
  settings.uniform_points = {301};
  settings.mesh_segments = {4};
  settings.mesh_points = 300;
  settings.mesh_extents = {2, 4};
  settings.bns_scale = 2.0e-4;
  settings.time_stepper_components = 3;
  settings.tile_points = 37;
  settings.lattice = {4, 2, 2};
  settings.exchange_extents = {3};
  settings.exchange_patches = {1, 3, 16};
  settings.exchange_streams = {1, 2};
  settings.graph_segments = {1, 5};
  settings.graph_points = {301};
  settings.graph_repeats = 2;
  settings.graph_streams = 2;
  settings.mix_elements = {7};
  settings.mix_extents = {2, 4};
  settings.mix_uniform_extents = {3};
  settings.mix_components = 2;
  settings.mix_streams = 2;
  settings.flush_doubles = 1024;
  settings.output = "";
  return settings;
}

// ---------------------------------------------------------------------------
// Timing and output

struct Statistics {
  double median = 0.0;
  double lower_quartile = 0.0;
  double upper_quartile = 0.0;
  double minimum = 0.0;
};

Statistics statistics(std::vector<double> times) {
  if (times.empty()) {
    return {};
  }
  std::ranges::sort(times);
  const auto quantile = [&times](const double q) {
    const double position = q * static_cast<double>(times.size() - 1);
    const auto below = static_cast<size_t>(position);
    const size_t above = std::min(below + 1, times.size() - 1);
    const double weight = position - static_cast<double>(below);
    return (1.0 - weight) * times[below] + weight * times[above];
  };
  return {.median = quantile(0.5),
          .lower_quartile = quantile(0.25),
          .upper_quartile = quantile(0.75),
          .minimum = times.front()};
}

double milliseconds_since(const std::chrono::steady_clock::time_point& start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

// Writes a buffer larger than the L2 cache, so that the next kernel starts
// with a cold cache
struct Flush {
  Kokkos::View<double*> buffer;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    buffer(k) = static_cast<double>(k);
  }
};

// A variant of a configuration: `run` enqueues its work and returns the time
// in milliseconds until the work was enqueued (it may also wait for some of
// the work, e.g. the threads that fence their instances)
struct Variant {
  std::string name;
  std::function<double()> run;
};

// The description of a configuration in the output
struct Configuration {
  std::string experiment;
  std::string kernel;
  std::string case_name;
  size_t segments = 0;
  size_t points = 0;
  size_t streams = 0;
  double bytes = 0.0;
};

class Recorder {
 public:
  explicit Recorder(const Settings& settings) : settings_(&settings) {
    flush_buffer_ =
        Kokkos::View<double*>{"patch execution flush", settings.flush_doubles};
    if (not settings.output.empty()) {
      file_.open(settings.output, std::ios::app);
      file_ << "experiment,pass,kernel,case,segments,points,streams,variant,"
               "median_ms,lower_quartile_ms,upper_quartile_ms,minimum_ms,"
               "enqueue_median_ms,bytes,max_difference\n";
    }
  }

  void set_pass(const size_t pass) { pass_ = pass; }

  // Times the `variants` interleaved and records them with the `differences`
  // of their results from the first variant's
  void time(const Configuration& configuration,
            const std::vector<Variant>& variants,
            const std::vector<double>& differences) {
    const size_t count = variants.size();
    std::vector<std::vector<double>> times(count);
    std::vector<std::vector<double>> enqueue_times(count);
    for (const auto& variant : variants) {
      for (size_t w = 0; w < settings_->warmups; ++w) {
        variant.run();
      }
    }
    Kokkos::fence("patch execution warmups");
    for (size_t r = 0; r < settings_->repeats; ++r) {
      for (size_t j = 0; j < count; ++j) {
        const size_t v = (r + j) % count;
        if (settings_->flush) {
          Kokkos::parallel_for("patch execution flush",
                               Policy(0, flush_buffer_.extent(0)),
                               Flush{flush_buffer_});
        }
        Kokkos::fence("patch execution before a timed run");
        const auto start = std::chrono::steady_clock::now();
        enqueue_times[v].push_back(variants[v].run());
        Kokkos::fence("patch execution after a timed run");
        times[v].push_back(milliseconds_since(start));
      }
    }
    for (size_t v = 0; v < count; ++v) {
      CAPTURE(configuration.experiment);
      CAPTURE(configuration.kernel);
      CAPTURE(configuration.case_name);
      CAPTURE(configuration.streams);
      CAPTURE(variants[v].name);
      // The results of all variants are bitwise the same
      CHECK(differences[v] == 0.0);
      if (not file_.is_open()) {
        continue;
      }
      const auto result = statistics(times[v]);
      const auto enqueue = statistics(enqueue_times[v]);
      file_ << configuration.experiment << ',' << pass_ << ','
            << configuration.kernel << ',' << configuration.case_name << ','
            << configuration.segments << ',' << configuration.points << ','
            << configuration.streams << ',' << variants[v].name << ','
            << result.median << ',' << result.lower_quartile << ','
            << result.upper_quartile << ',' << result.minimum << ','
            << enqueue.median << ',' << configuration.bytes << ','
            << differences[v] << '\n';
    }
    file_.flush();
  }

 private:
  const Settings* settings_;
  std::ofstream file_{};
  size_t pass_ = 0;
  Kokkos::View<double*> flush_buffer_{};
};

// Host threads with an execution space instance each, which run work given to
// all of them at once, as the processors of the patches do
class LaunchThreads {
 public:
  explicit LaunchThreads(std::vector<Exec> instances)
      : instances_(std::move(instances)),
        enqueue_ms_(instances_.size(), 0.0),
        start_(static_cast<std::ptrdiff_t>(instances_.size() + 1)),
        done_(static_cast<std::ptrdiff_t>(instances_.size() + 1)) {
    for (size_t t = 0; t < instances_.size(); ++t) {
      threads_.emplace_back([this, t]() { loop(t); });
    }
  }
  LaunchThreads(const LaunchThreads&) = delete;
  LaunchThreads& operator=(const LaunchThreads&) = delete;
  LaunchThreads(LaunchThreads&&) = delete;
  LaunchThreads& operator=(LaunchThreads&&) = delete;
  ~LaunchThreads() {
    stop_ = true;
    start_.arrive_and_wait();
    for (auto& thread : threads_) {
      thread.join();
    }
  }

  size_t size() const { return instances_.size(); }

  // Runs `work(t, instance)` on each thread `t` with its instance, which the
  // thread then fences, and returns the largest time a thread took to enqueue
  // its work
  double run(const std::function<void(size_t, const Exec&)>& work) {
    work_ = &work;
    start_.arrive_and_wait();
    done_.arrive_and_wait();
    return *std::ranges::max_element(enqueue_ms_);
  }

 private:
  void loop(const size_t t) {
    while (true) {
      start_.arrive_and_wait();
      if (stop_) {
        return;
      }
      const auto start = std::chrono::steady_clock::now();
      (*work_)(t, instances_[t]);
      enqueue_ms_[t] = milliseconds_since(start);
      instances_[t].fence("patch execution thread");
      done_.arrive_and_wait();
    }
  }

  std::vector<Exec> instances_;
  std::vector<double> enqueue_ms_;
  std::barrier<> start_;
  std::barrier<> done_;
  std::atomic<bool> stop_{false};
  const std::function<void(size_t, const Exec&)>* work_ = nullptr;
  // Last, so that the threads start after the other members are constructed
  std::vector<std::thread> threads_{};
};

// `count` instances, i.e. streams on a GPU
std::vector<Exec> make_instances(const size_t count) {
  return Kokkos::Experimental::partition_space(Exec{},
                                               std::vector<int>(count, 1));
}

// The thread pools and instances for each number of streams
class Streams {
 public:
  const std::vector<Exec>& instances(const size_t count) {
    auto& entry = instances_[count];
    if (entry.empty()) {
      entry = make_instances(count);
    }
    return entry;
  }
  LaunchThreads& threads(const size_t count) {
    auto& entry = threads_[count];
    if (entry == nullptr) {
      entry = std::make_unique<LaunchThreads>(make_instances(count));
    }
    return *entry;
  }

 private:
  std::unordered_map<size_t, std::vector<Exec>> instances_{};
  std::unordered_map<size_t, std::unique_ptr<LaunchThreads>> threads_{};
};

void fence_all(const std::vector<Exec>& instances) {
  for (const auto& instance : instances) {
    instance.fence("patch execution streams");
  }
}

// ---------------------------------------------------------------------------
// Data of segments, in separate allocations and in an arena

// `components` components at the points of each segment (`sizes`), each
// segment in its own flat allocation and all segments in one arena
class Segmented {
 public:
  Segmented() = default;
  Segmented(const Exec& exec, std::vector<size_t> sizes,
            const size_t components, const std::string& label)
      : sizes_(std::move(sizes)), components_(components) {
    for (const size_t size : sizes_) {
      offsets_.push_back(arena_points_);
      arena_points_ += aligned(size);
      blocks_.emplace_back(Kokkos::view_alloc(exec, label),
                           component_stride(size) * components_);
    }
    arena_ =
        Kokkos::View<double*>{Kokkos::view_alloc(exec, label + " arena"),
                              component_stride(arena_points_) * components_};
  }

  size_t number_of_segments() const { return sizes_.size(); }
  size_t size(const size_t s) const { return sizes_[s]; }
  const std::vector<size_t>& sizes() const { return sizes_; }
  size_t components() const { return components_; }
  size_t arena_points() const { return arena_points_; }

  // The segment `s` in its allocation or in the arena, indexed (point,
  // component)
  Strided2D segment(const size_t s, const bool in_arena) const {
    const size_t stride = in_arena ? component_stride(arena_points_)
                                   : component_stride(sizes_[s]);
    const Kokkos::LayoutStride layout(sizes_[s], 1, components_, stride);
    if (in_arena) {
      return Strided2D{
          Kokkos::subview(arena_, std::pair{offsets_[s], arena_.extent(0)})
              .data(),
          layout};
    }
    return Strided2D{blocks_[s].data(), layout};
  }

  // The whole arena (with the points between the segments), indexed (point,
  // component)
  Strided2D arena() const {
    return Strided2D{arena_.data(),
                     Kokkos::LayoutStride(arena_points_, 1, components_,
                                          component_stride(arena_points_))};
  }

  // All values of the allocation of segment `s` or of the arena, from the
  // first to the last (including the padding between the components)
  Unmanaged1D span(const size_t s) const {
    return Unmanaged1D{
        blocks_[s].data(),
        (components_ - 1) * component_stride(sizes_[s]) + sizes_[s]};
  }
  Unmanaged1D arena_span() const {
    return Unmanaged1D{
        arena_.data(),
        (components_ - 1) * component_stride(arena_points_) + arena_points_};
  }

  // Sets all values (including the padding) to `value`
  void set(const Exec& exec, const double value) const {
    for (const auto& block : blocks_) {
      Kokkos::deep_copy(exec, block, value);
    }
    Kokkos::deep_copy(exec, arena_, value);
  }

 private:
  std::vector<size_t> sizes_{};
  size_t components_ = 0;
  std::vector<size_t> offsets_{};
  size_t arena_points_ = 0;
  std::vector<Kokkos::View<double*>> blocks_{};
  Kokkos::View<double*> arena_{};
};

// Copies a tile of `tile.extent(0)` points to all points of `destination`,
// starting at the point `shift` of the tile
struct Tile {
  Strided2D destination;
  Kokkos::View<const double**, Kokkos::LayoutLeft> tile;
  size_t shift;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = destination.extent(0);
    const size_t i = k % points;
    const size_t c = k / points;
    destination(i, c) = tile((i + shift) % tile.extent(0), c);
  }
};

void tile(const Exec& exec, const Strided2D& destination,
          const Kokkos::View<const double**, Kokkos::LayoutLeft>& tile_values,
          const size_t shift) {
  Kokkos::parallel_for(
      "patch execution tile",
      Policy(exec, 0, destination.extent(0) * destination.extent(1)),
      Tile{.destination = destination, .tile = tile_values, .shift = shift});
}

// Fills all segments (in both storages, and the points between the segments
// of the arena) with the values of the host `variables`, tiled, starting at a
// different point in each segment
template <typename TagsList>
void fill(const Exec& exec, const Segmented& data,
          const Variables<TagsList>& variables) {
  const size_t points = variables.number_of_grid_points();
  const size_t components = data.components();
  ASSERT(components == Variables<TagsList>::number_of_independent_components,
         "The variables don't fit the data");
  const Kokkos::View<double**, Kokkos::LayoutLeft> tile_values{
      Kokkos::view_alloc(exec, "patch execution tile"), points, components};
  const auto host_tile = Kokkos::create_mirror_view(tile_values);
  const gsl::span<const double> values{variables.data(), variables.size()};
  for (size_t c = 0; c < components; ++c) {
    for (size_t i = 0; i < points; ++i) {
      host_tile(i, c) = values[i + c * points];
    }
  }
  Kokkos::deep_copy(exec, tile_values, host_tile);
  data.set(exec, 0.0);
  tile(exec, data.arena(), tile_values, 0);
  for (size_t s = 0; s < data.number_of_segments(); ++s) {
    const size_t shift = (37 * s) % points;
    tile(exec, data.segment(s, false), tile_values, shift);
    tile(exec, data.segment(s, true), tile_values, shift);
  }
  exec.fence("patch execution fill");
}

// The largest absolute difference between two (point, component) views of
// the same shape; NaN counts as infinitely different
struct MaxDifference {
  ConstStrided2D a;
  ConstStrided2D b;
  KOKKOS_FUNCTION void operator()(const size_t k, double& result) const {
    const size_t points = a.extent(0);
    const size_t i = k % points;
    const size_t c = k / points;
    const double difference = Kokkos::abs(a(i, c) - b(i, c));
    if (not(difference <= result)) {
      result = difference == difference
                   ? difference
                   : Kokkos::Experimental::infinity_v<double>;
    }
  }
};

// The same for (point, component, face) views
struct MaxDifference3D {
  ConstStrided3D a;
  ConstStrided3D b;
  KOKKOS_FUNCTION void operator()(const size_t k, double& result) const {
    const size_t points = a.extent(0);
    const size_t components = a.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t face = k / (points * components);
    const double difference = Kokkos::abs(a(i, c, face) - b(i, c, face));
    if (not(difference <= result)) {
      result = difference == difference
                   ? difference
                   : Kokkos::Experimental::infinity_v<double>;
    }
  }
};

double max_difference(const Exec& exec, const ConstStrided2D& a,
                      const ConstStrided2D& b) {
  ASSERT(a.extent(0) == b.extent(0) and a.extent(1) == b.extent(1),
         "The views have different shapes");
  double result = 0.0;
  Kokkos::parallel_reduce(
      "patch execution difference", Policy(exec, 0, a.extent(0) * a.extent(1)),
      MaxDifference{.a = a, .b = b}, Kokkos::Max<double>(result));
  return result;
}

// The largest difference between the segments of `results` (in the arena or
// not) and those of `reference` (not in the arena)
double max_difference(const Exec& exec, const Segmented& results,
                      const bool in_arena, const Segmented& reference) {
  double result = 0.0;
  for (size_t s = 0; s < results.number_of_segments(); ++s) {
    result = std::max(result, max_difference(exec, results.segment(s, in_arena),
                                             reference.segment(s, false)));
  }
  return result;
}

// Copies the segments (not in the arena) of `source` to `destination`
void copy_segments(const Exec& exec, const Segmented& destination,
                   const Segmented& source) {
  for (size_t s = 0; s < source.number_of_segments(); ++s) {
    Kokkos::deep_copy(exec, destination.segment(s, false),
                      source.segment(s, false));
  }
}

// The tensors (each component a (point, 1) view) of the `Tags`, which are the
// components of `view` from `first_component` on in their order
template <typename... Tags>
tuples::TaggedTuple<::Tags::PatchView<Tags>...> patch_views(
    const Strided2D& view, tmpl::list<Tags...> /*meta*/,
    const size_t first_component = 0) {
  tuples::TaggedTuple<::Tags::PatchView<Tags>...> result{};
  size_t component = first_component;
  const size_t points = view.extent(0);
  tmpl::for_each<tmpl::list<Tags...>>(
      [&view, &result, &component,
       points]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        auto& tensor = get<::Tags::PatchView<Tag>>(result);
        for (size_t i = 0; i < tensor.size(); ++i) {
          tensor[i] = Kokkos::View<double**, Kokkos::LayoutStride>{
              Kokkos::subview(view, Kokkos::ALL(), component).data(),
              Kokkos::LayoutStride(points, 1, 1, points)};
          ++component;
        }
      });
  ASSERT(component <= view.extent(1),
         "The tags have more components than the view");
  return result;
}

// ---------------------------------------------------------------------------
// One launch over several segments in their own allocations ("grouped")

constexpr size_t chunk_size = 128;

// The functors of all segments in device memory, and which segment each chunk
// of `chunk_size` threads works on
template <typename SegmentFunctor>
struct Grouped {
  Kokkos::View<const char*> functors;
  Kokkos::View<const uint32_t*> chunk_segments;
  Kokkos::View<const size_t*> first_threads;
  Kokkos::View<const size_t*> sizes;

  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const uint32_t s = chunk_segments(k / chunk_size);
    const size_t local = k - first_threads(s);
    if (local < sizes(s)) {
      // The functor was copied byte by byte into device memory, as Kokkos
      // copies a functor to the device for a launch
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
      const auto& functor = *reinterpret_cast<const SegmentFunctor*>(
          &functors(s * sizeof(SegmentFunctor)));
      functor(local);
    }
  }
};

// The same, but each team (one per chunk) first copies its segment's functor
// into shared memory (team scratch), so that its threads read the views of
// the functor from there instead of from device memory, as a launch reads them
// from the kernel parameters
template <typename SegmentFunctor>
struct GroupedShared {
  using Team = Kokkos::TeamPolicy<Exec>::member_type;
  Kokkos::View<const char*> functors;
  Kokkos::View<const uint32_t*> chunk_segments;
  Kokkos::View<const size_t*> first_threads;
  Kokkos::View<const size_t*> sizes;

  KOKKOS_FUNCTION void operator()(const Team& team) const {
    const auto chunk = static_cast<size_t>(team.league_rank());
    const uint32_t s = chunk_segments(chunk);
    static_assert(sizeof(SegmentFunctor) % sizeof(uint64_t) == 0 and
                  alignof(SegmentFunctor) <= alignof(uint64_t));
    constexpr size_t words = sizeof(SegmentFunctor) / sizeof(uint64_t);
    auto* const shared = static_cast<uint64_t*>(
        team.team_scratch(0).get_shmem(sizeof(SegmentFunctor)));
    const Kokkos::View<uint64_t*, Kokkos::MemoryUnmanaged> copy{shared, words};
    const char* const bytes = &functors(s * sizeof(SegmentFunctor));
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    const auto* const data = reinterpret_cast<const uint64_t*>(bytes);
    const Kokkos::View<const uint64_t*, Kokkos::MemoryUnmanaged> source{data,
                                                                        words};
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, words),
                         [&](const size_t word) { copy(word) = source(word); });
    team.team_barrier();
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    const auto& functor = *reinterpret_cast<const SegmentFunctor*>(shared);
    const size_t first = chunk * chunk_size - first_threads(s);
    const size_t size = sizes(s);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, chunk_size),
                         [&](const size_t k) {
                           if (first + k < size) {
                             functor(first + k);
                           }
                         });
  }
};

// A launch of the `functors` (one per segment, `sizes` threads each) in one
// kernel. The `functors` must stay alive while the launch is used, since the
// copies in device memory refer to the same data.
template <typename SegmentFunctor>
class GroupedLaunch {
 public:
  GroupedLaunch(const Exec& exec, std::vector<SegmentFunctor> functors,
                const std::vector<size_t>& sizes)
      : host_functors_(std::move(functors)) {
    const size_t count = host_functors_.size();
    const Kokkos::View<char*> device_functors{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "patch execution functors"),
        count * sizeof(SegmentFunctor)};
    const auto host_bytes = Kokkos::create_mirror_view(device_functors);
    for (size_t s = 0; s < count; ++s) {
      // NOLINTNEXTLINE(bugprone-undefined-memory-manipulation)
      std::memcpy(&host_bytes(s * sizeof(SegmentFunctor)), &host_functors_[s],
                  sizeof(SegmentFunctor));
    }
    Kokkos::deep_copy(exec, device_functors, host_bytes);
    std::vector<uint32_t> chunk_segments{};
    const Kokkos::View<size_t*> first_threads{"first threads", count};
    const Kokkos::View<size_t*> device_sizes{"sizes", count};
    const auto host_first_threads = Kokkos::create_mirror_view(first_threads);
    const auto host_sizes = Kokkos::create_mirror_view(device_sizes);
    for (size_t s = 0; s < count; ++s) {
      host_first_threads(s) = chunk_segments.size() * chunk_size;
      host_sizes(s) = sizes[s];
      const size_t chunks = (sizes[s] + chunk_size - 1) / chunk_size;
      chunk_segments.insert(chunk_segments.end(), chunks,
                            static_cast<uint32_t>(s));
    }
    threads_ = chunk_segments.size() * chunk_size;
    const Kokkos::View<uint32_t*> device_chunks{"chunk segments",
                                                chunk_segments.size()};
    const auto host_chunks = Kokkos::create_mirror_view(device_chunks);
    for (size_t k = 0; k < chunk_segments.size(); ++k) {
      host_chunks(k) = chunk_segments[k];
    }
    Kokkos::deep_copy(exec, device_chunks, host_chunks);
    Kokkos::deep_copy(exec, first_threads, host_first_threads);
    Kokkos::deep_copy(exec, device_sizes, host_sizes);
    exec.fence("patch execution grouped launch");
    functor_ = Grouped<SegmentFunctor>{.functors = device_functors,
                                       .chunk_segments = device_chunks,
                                       .first_threads = first_threads,
                                       .sizes = device_sizes};
    shared_functor_ =
        GroupedShared<SegmentFunctor>{.functors = device_functors,
                                      .chunk_segments = device_chunks,
                                      .first_threads = first_threads,
                                      .sizes = device_sizes};
    // A team per chunk, of at most `chunk_size` threads (one on host
    // backends, where the team's thread loops over the chunk)
    Kokkos::TeamPolicy<Exec> policy(
        exec, static_cast<int>(chunk_segments.size()), Kokkos::AUTO);
    team_size_ = std::min(
        static_cast<int>(chunk_size),
        policy.set_scratch_size(0, Kokkos::PerTeam(sizeof(SegmentFunctor)))
            .team_size_max(shared_functor_, Kokkos::ParallelForTag{}));
  }

  void launch(const Exec& exec) const {
    Kokkos::parallel_for("patch execution grouped", Policy(exec, 0, threads_),
                         functor_);
  }

  // The launch with each team's functor in shared memory
  void launch_shared(const Exec& exec) const {
    Kokkos::parallel_for(
        "patch execution grouped shared",
        Kokkos::TeamPolicy<Exec>(exec, static_cast<int>(threads_ / chunk_size),
                                 team_size_)
            .set_scratch_size(0, Kokkos::PerTeam(sizeof(SegmentFunctor))),
        shared_functor_);
  }

 private:
  std::vector<SegmentFunctor> host_functors_;
  Grouped<SegmentFunctor> functor_{};
  GroupedShared<SegmentFunctor> shared_functor_{};
  size_t threads_ = 0;
  int team_size_ = 1;
};

// ---------------------------------------------------------------------------
// Experiment "launch": kernels

// How a kernel runs on the segments
struct LaunchKernel {
  std::string name;
  double bytes = 0.0;
  // Enqueue the kernel on the segment `s`, in the arena or not
  std::function<void(const Exec&, size_t, bool)> segment;
  // Enqueue one launch over all segments in their own allocations, if the
  // kernel has it, reading the functors from device memory or (`shared`)
  // from shared memory
  std::function<void(const Exec&)> grouped;
  std::function<void(const Exec&)> grouped_shared;
  // Enqueue one launch over the whole arena
  std::function<void(const Exec&)> arena_range;
  // Set the results to NaN
  std::function<void(const Exec&)> clear_results;
  // Copy the results (not in the arena) to the reference
  std::function<void(const Exec&)> keep_reference;
  // The largest difference of the results (in the arena or not) from the
  // reference
  std::function<double(const Exec&, bool)> difference;
};

// Adds the result handling of `results` to the `kernel`
void add_results(const gsl::not_null<LaunchKernel*> kernel, const Exec& exec,
                 const std::shared_ptr<Segmented>& results) {
  auto reference = std::make_shared<Segmented>(
      exec, results->sizes(), results->components(), "reference");
  kernel->clear_results = [results](const Exec& local_exec) {
    results->set(local_exec, std::numeric_limits<double>::quiet_NaN());
  };
  kernel->keep_reference = [results, reference](const Exec& local_exec) {
    copy_segments(local_exec, *reference, *results);
  };
  kernel->difference = [results, reference](const Exec& local_exec,
                                            const bool in_arena) {
    return max_difference(local_exec, *results, in_arena, *reference);
  };
}

// y = u + a0 h0 + a1 h1 + a2 h2 over a contiguous span of values
struct TimeStepperSpan {
  Unmanaged1D y;
  ConstUnmanaged1D u;
  ConstUnmanaged1D h0;
  ConstUnmanaged1D h1;
  ConstUnmanaged1D h2;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    y(k) = u(k) + 0.25 * h0(k) - 0.5 * h1(k) + 1.25 * h2(k);
  }
};

// The same over the (point, component) values of a segment of the arena
struct TimeStepperSegment {
  Strided2D y;
  ConstStrided2D u;
  ConstStrided2D h0;
  ConstStrided2D h1;
  ConstStrided2D h2;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = y.extent(0);
    const size_t c = k / points;
    const size_t i = k - c * points;
    y(i, c) = u(i, c) + 0.25 * h0(i, c) - 0.5 * h1(i, c) + 1.25 * h2(i, c);
  }
};

// Random values in [-1, 1] for the time stepper
struct TimeStepperValue : db::SimpleTag {
  using type = Scalar<DataVector>;
};

// With `indexed`, the launches on the segments in their own allocations also
// index (point, component) instead of looping over their spans, as the
// launches on the segments of the arena must
LaunchKernel time_stepper(const Exec& exec, const Settings& settings,
                          const std::vector<size_t>& sizes,
                          const gsl::not_null<std::mt19937*> generator,
                          const bool indexed) {
  const size_t components = settings.time_stepper_components;
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  std::array<std::shared_ptr<Segmented>, 4> inputs{};
  for (auto& input : inputs) {
    input = std::make_shared<Segmented>(exec, sizes, components, "history");
    // Each component from its own random tile
    Variables<tmpl::list<TimeStepperValue>> values{settings.tile_points *
                                                   components};
    fill_with_random_values(make_not_null(&values), generator,
                            make_not_null(&distribution));
    const Kokkos::View<double**, Kokkos::LayoutLeft> tile_values{
        Kokkos::view_alloc(exec, "patch execution tile"), settings.tile_points,
        components};
    const auto host_tile = Kokkos::create_mirror_view(tile_values);
    const gsl::span<const double> random_values{values.data(), values.size()};
    for (size_t k = 0; k < random_values.size(); ++k) {
      host_tile(k % settings.tile_points, k / settings.tile_points) =
          random_values[k];
    }
    Kokkos::deep_copy(exec, tile_values, host_tile);
    input->set(exec, 0.0);
    tile(exec, input->arena(), tile_values, 0);
    for (size_t s = 0; s < sizes.size(); ++s) {
      const size_t shift = (37 * s) % settings.tile_points;
      tile(exec, input->segment(s, false), tile_values, shift);
      tile(exec, input->segment(s, true), tile_values, shift);
    }
    exec.fence("patch execution time stepper fill");
  }
  auto results = std::make_shared<Segmented>(exec, sizes, components, "y");
  results->set(exec, 0.0);
  LaunchKernel kernel{};
  kernel.name = indexed ? "time_stepper_indexed" : "time_stepper";
  size_t total = 0;
  for (const size_t size : sizes) {
    total += size;
  }
  kernel.bytes = 8.0 * 5.0 * static_cast<double>(total * components);
  const auto span_functor = [inputs, results](const size_t s) {
    return TimeStepperSpan{.y = results->span(s),
                           .u = inputs[0]->span(s),
                           .h0 = inputs[1]->span(s),
                           .h1 = inputs[2]->span(s),
                           .h2 = inputs[3]->span(s)};
  };
  const auto segment_functor = [inputs, results](const size_t s,
                                                 const bool in_arena) {
    return TimeStepperSegment{.y = results->segment(s, in_arena),
                              .u = inputs[0]->segment(s, in_arena),
                              .h0 = inputs[1]->segment(s, in_arena),
                              .h1 = inputs[2]->segment(s, in_arena),
                              .h2 = inputs[3]->segment(s, in_arena)};
  };
  kernel.segment = [span_functor, segment_functor, indexed](
                       const Exec& local_exec, const size_t s,
                       const bool in_arena) {
    if (in_arena or indexed) {
      const auto functor = segment_functor(s, in_arena);
      Kokkos::parallel_for(
          "patch execution time stepper segment",
          Policy(local_exec, 0, functor.y.extent(0) * functor.y.extent(1)),
          functor);
    } else {
      const auto functor = span_functor(s);
      Kokkos::parallel_for("patch execution time stepper span",
                           Policy(local_exec, 0, functor.y.extent(0)), functor);
    }
  };
  if (indexed) {
    std::vector<TimeStepperSegment> functors{};
    std::vector<size_t> values{};
    for (size_t s = 0; s < sizes.size(); ++s) {
      functors.push_back(segment_functor(s, false));
      values.push_back(sizes[s] * components);
    }
    auto grouped = std::make_shared<GroupedLaunch<TimeStepperSegment>>(
        exec, std::move(functors), values);
    kernel.grouped = [grouped](const Exec& local_exec) {
      grouped->launch(local_exec);
    };
    kernel.grouped_shared = [grouped](const Exec& local_exec) {
      grouped->launch_shared(local_exec);
    };
  } else {
    std::vector<TimeStepperSpan> functors{};
    std::vector<size_t> spans{};
    for (size_t s = 0; s < sizes.size(); ++s) {
      functors.push_back(span_functor(s));
      spans.push_back(functors.back().y.extent(0));
    }
    auto grouped = std::make_shared<GroupedLaunch<TimeStepperSpan>>(
        exec, std::move(functors), spans);
    kernel.grouped = [grouped](const Exec& local_exec) {
      grouped->launch(local_exec);
    };
    kernel.grouped_shared = [grouped](const Exec& local_exec) {
      grouped->launch_shared(local_exec);
    };
  }
  kernel.arena_range = [inputs, results](const Exec& local_exec) {
    const auto y = results->arena_span();
    Kokkos::parallel_for("patch execution time stepper arena",
                         Policy(local_exec, 0, y.extent(0)),
                         TimeStepperSpan{.y = y,
                                         .u = inputs[0]->arena_span(),
                                         .h0 = inputs[1]->arena_span(),
                                         .h1 = inputs[2]->arena_span(),
                                         .h2 = inputs[3]->arena_span()});
  };
  add_results(make_not_null(&kernel), exec, results);
  return kernel;
}

// GH time derivative
using GhDevice = gh::TimeDerivativeOnDevice;
using gh_return_tags =
    tmpl::list<::Tags::dt<GhDevice::spacetime_metric_tag>,
               ::Tags::dt<GhDevice::pi_tag>, ::Tags::dt<GhDevice::phi_tag>>;
using gh_argument_tags =
    tmpl::list<GhDevice::deriv<GhDevice::spacetime_metric_tag>,
               GhDevice::deriv<GhDevice::pi_tag>,
               GhDevice::deriv<GhDevice::phi_tag>,
               GhDevice::spacetime_metric_tag, GhDevice::pi_tag,
               GhDevice::phi_tag, gh::Tags::ConstraintGamma0,
               gh::Tags::ConstraintGamma1, gh::Tags::ConstraintGamma2>;

// Random GH arguments with a spacetime metric close to Minkowski
Variables<gh_argument_tags> gh_arguments(
    const gsl::not_null<std::mt19937*> generator, const size_t points) {
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  Variables<gh_argument_tags> args{points};
  fill_with_random_values(make_not_null(&args), generator,
                          make_not_null(&distribution));
  auto& spacetime_metric = get<GhDevice::spacetime_metric_tag>(args);
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = a; b < 4; ++b) {
      spacetime_metric.get(a, b) *= 0.1;
    }
    spacetime_metric.get(a, a) += a == 0 ? -1.0 : 1.0;
  }
  for (auto* gamma : {&get(get<gh::Tags::ConstraintGamma0>(args)),
                      &get(get<gh::Tags::ConstraintGamma1>(args)),
                      &get(get<gh::Tags::ConstraintGamma2>(args))}) {
    *gamma = abs(*gamma);
  }
  return args;
}

// The GH time derivative of the results and arguments in `views`
void apply_gh(const Exec& exec, GhDevice& time_derivative,
              const Strided2D& results, const Strided2D& arguments) {
  const auto result = patch_views(results, gh_return_tags{});
  const auto args = patch_views(arguments, gh_argument_tags{});
  const auto arg = [&args]<typename Tag>(Tag /*meta*/) -> const auto& {
    return get<::Tags::PatchView<Tag>>(args);
  };
  time_derivative.apply(
      exec, get<::Tags::PatchView<tmpl::at_c<gh_return_tags, 0>>>(result),
      get<::Tags::PatchView<tmpl::at_c<gh_return_tags, 1>>>(result),
      get<::Tags::PatchView<tmpl::at_c<gh_return_tags, 2>>>(result),
      arg(tmpl::at_c<gh_argument_tags, 0>{}),
      arg(tmpl::at_c<gh_argument_tags, 1>{}),
      arg(tmpl::at_c<gh_argument_tags, 2>{}),
      arg(GhDevice::spacetime_metric_tag{}), arg(GhDevice::pi_tag{}),
      arg(GhDevice::phi_tag{}), arg(gh::Tags::ConstraintGamma0{}),
      arg(gh::Tags::ConstraintGamma1{}), arg(gh::Tags::ConstraintGamma2{}),
      std::nullopt, std::nullopt, std::nullopt);
}

LaunchKernel gh_time_derivative(const Exec& exec, const Settings& settings,
                                const std::vector<size_t>& sizes,
                                const gsl::not_null<std::mt19937*> generator) {
  constexpr size_t result_components = number_of_components<gh_return_tags>;
  constexpr size_t argument_components = number_of_components<gh_argument_tags>;
  auto arguments = std::make_shared<Segmented>(exec, sizes, argument_components,
                                               "gh arguments");
  fill(exec, *arguments, gh_arguments(generator, settings.tile_points));
  auto results =
      std::make_shared<Segmented>(exec, sizes, result_components, "gh results");
  results->set(exec, 0.0);
  // One time derivative (with its own intermediate results) per segment and
  // storage, as per patch
  auto separate = std::make_shared<std::vector<GhDevice>>(sizes.size());
  auto in_arena = std::make_shared<std::vector<GhDevice>>(sizes.size());
  auto whole = std::make_shared<GhDevice>();
  LaunchKernel kernel{};
  kernel.name = "gh_time_derivative";
  size_t total = 0;
  for (const size_t size : sizes) {
    total += size;
  }
  kernel.bytes = 8.0 * static_cast<double>(total) *
                 static_cast<double>(argument_components + result_components);
  kernel.segment = [arguments, results, separate, in_arena](
                       const Exec& local_exec, const size_t s,
                       const bool arena) {
    apply_gh(local_exec, arena ? (*in_arena)[s] : (*separate)[s],
             results->segment(s, arena), arguments->segment(s, arena));
  };
  kernel.arena_range = [arguments, results, whole](const Exec& local_exec) {
    apply_gh(local_exec, *whole, results->arena(), arguments->arena());
  };
  add_results(make_not_null(&kernel), exec, results);
  return kernel;
}

// Random Valencia arguments in [0.1, 1] with spatial metrics close to flat
template <typename TagsList>
Variables<TagsList> valencia_arguments(
    const gsl::not_null<std::mt19937*> generator, const size_t points) {
  std::uniform_real_distribution<> distribution(0.1, 1.0);
  Variables<TagsList> args{points};
  fill_with_random_values(make_not_null(&args), generator,
                          make_not_null(&distribution));
  tmpl::for_each<TagsList>([&args]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    if constexpr (std::is_same_v<Tag, gr::Tags::SpatialMetric<DataVector, 3>> or
                  std::is_same_v<
                      Tag, gr::Tags::InverseSpatialMetric<DataVector, 3>>) {
      auto& metric = get<Tag>(args);
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = i; j < 3; ++j) {
          metric.get(i, j) *= 0.1;
        }
        metric.get(i, i) += 1.0;
      }
    }
  });
  return args;
}

// The functor of `apply_pointwise_on_device` for `Function` on the results
// and arguments in the (point, component) views
template <typename Function>
auto pointwise_functor(const Exec& exec, const Strided2D& results,
                       const Strided2D& arguments) {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  const auto result_views = patch_views(results, return_tags{});
  const auto argument_views = patch_views(arguments, argument_tags{});
  return ApplyPointwiseOnDevice_detail::make_functor<Function>(
      result_views, argument_tags{},
      [&]<typename... ArgumentTags>(tmpl::list<ArgumentTags...> /*meta*/) {
        return make_device_arguments<ArgumentTags...>(
            exec, get<::Tags::PatchView<ArgumentTags>>(argument_views)...);
      }(argument_tags{}),
      results.extent(0));
}

// `apply_pointwise_on_device`'s launch of `Function` on the views
template <typename Function>
void apply_pointwise(const Exec& exec, const Strided2D& results,
                     const Strided2D& arguments) {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  const auto result_views = patch_views(results, return_tags{});
  const auto argument_views = patch_views(arguments, argument_tags{});
  ApplyPointwiseOnDevice_detail::apply_on_batch<Function>(
      exec, result_views, results.extent(0), 1, argument_tags{},
      [&]<typename... ArgumentTags>(tmpl::list<ArgumentTags...> /*meta*/) {
        return make_device_arguments<ArgumentTags...>(
            exec, get<::Tags::PatchView<ArgumentTags>>(argument_views)...);
      }(argument_tags{}));
}

template <typename Function>
LaunchKernel pointwise(const Exec& exec, const Settings& settings,
                       const std::string& name,
                       const std::vector<size_t>& sizes,
                       const gsl::not_null<std::mt19937*> generator) {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  constexpr size_t result_components = number_of_components<return_tags>;
  constexpr size_t argument_components = number_of_components<argument_tags>;
  auto arguments = std::make_shared<Segmented>(exec, sizes, argument_components,
                                               name + " arguments");
  fill(exec, *arguments,
       valencia_arguments<argument_tags>(generator, settings.tile_points));
  auto results = std::make_shared<Segmented>(exec, sizes, result_components,
                                             name + " results");
  results->set(exec, 0.0);
  LaunchKernel kernel{};
  kernel.name = name;
  size_t total = 0;
  for (const size_t size : sizes) {
    total += size;
  }
  kernel.bytes = 8.0 * static_cast<double>(total) *
                 static_cast<double>(argument_components + result_components);
  kernel.segment = [arguments, results](const Exec& local_exec, const size_t s,
                                        const bool in_arena) {
    apply_pointwise<Function>(local_exec, results->segment(s, in_arena),
                              arguments->segment(s, in_arena));
  };
  using FunctorType = decltype(pointwise_functor<Function>(
      exec, results->segment(0, false), arguments->segment(0, false)));
  std::vector<FunctorType> functors{};
  for (size_t s = 0; s < sizes.size(); ++s) {
    functors.push_back(pointwise_functor<Function>(
        exec, results->segment(s, false), arguments->segment(s, false)));
    // The functor indexes the views of the segment as a single element
    REQUIRE(functors.back().all_points_as_one_element);
  }
  exec.fence("patch execution functors");
  auto grouped = std::make_shared<GroupedLaunch<FunctorType>>(
      exec, std::move(functors), sizes);
  kernel.grouped = [grouped](const Exec& local_exec) {
    grouped->launch(local_exec);
  };
  kernel.grouped_shared = [grouped](const Exec& local_exec) {
    grouped->launch_shared(local_exec);
  };
  kernel.arena_range = [arguments, results](const Exec& local_exec) {
    apply_pointwise<Function>(local_exec, results->arena(), arguments->arena());
  };
  add_results(make_not_null(&kernel), exec, results);
  return kernel;
}

// ---------------------------------------------------------------------------
// Experiment "launch": segment sets and variants

struct SegmentSet {
  std::string name;
  std::vector<size_t> sizes;
};

std::vector<SegmentSet> segment_sets(const Settings& settings) {
  std::vector<SegmentSet> result{};
  for (const size_t points : settings.uniform_points) {
    for (const size_t segments : settings.uniform_segments) {
      if (segments > points) {
        continue;
      }
      std::vector<size_t> sizes(segments, points / segments);
      sizes[0] += points % segments;
      result.push_back({"uniform_S" + std::to_string(segments) + "_N" +
                            std::to_string(points),
                        std::move(sizes)});
    }
  }
  // Round 50's BNS patches (dg256): the FD patch, the cube patches, the
  // shells, the filled and the hollow cylinders
  std::vector<size_t> bns{1107288, 87808, 87808,  87808, 87808, 87808,
                          87808,   2744,  118104, 33000, 39200};
  for (size_t& size : bns) {
    size = std::max(size_t{1}, static_cast<size_t>(static_cast<double>(size) *
                                                   settings.bns_scale));
  }
  result.push_back({"bns_r50", bns});
  std::vector<size_t> split{};
  for (const size_t size : bns) {
    for (size_t part = 0; part < 4; ++part) {
      split.push_back(
          std::max(size_t{1}, size / 4 + (part < size % 4 ? 1 : 0)));
    }
  }
  result.push_back({"bns_r50_split4", std::move(split)});
  // Segments of different meshes (p refinement), each with about the same
  // number of points
  for (const size_t segments : settings.mesh_segments) {
    std::mt19937 generator{
        static_cast<std::mt19937::result_type>(1234 + segments)};
    std::uniform_int_distribution<size_t> extent_distribution(
        settings.mesh_extents[0], settings.mesh_extents[1]);
    const double target = static_cast<double>(settings.mesh_points) /
                          static_cast<double>(segments);
    std::vector<size_t> sizes{};
    for (size_t s = 0; s < segments; ++s) {
      const size_t extent = extent_distribution(generator);
      const size_t mesh_points = extent * extent * extent;
      const auto elements =
          std::max(size_t{1}, static_cast<size_t>(std::lround(
                                  target / static_cast<double>(mesh_points))));
      sizes.push_back(elements * mesh_points);
    }
    result.push_back({"meshes_M" + std::to_string(segments), sizes});
  }
  return result;
}

void time_launches(const gsl::not_null<Recorder*> recorder,
                   const Settings& settings,
                   const gsl::not_null<Streams*> streams, const Exec& exec,
                   const LaunchKernel& kernel, const SegmentSet& set) {
  const size_t segments = set.sizes.size();
  size_t points = 0;
  for (const size_t size : set.sizes) {
    points += size;
  }
  std::vector<size_t> stream_counts{};
  for (const size_t count : settings.streams) {
    const size_t effective = std::min(count, segments);
    if (std::ranges::find(stream_counts, effective) == stream_counts.end()) {
      stream_counts.push_back(effective);
    }
  }
  for (const size_t stream_count : stream_counts) {
    const auto& instances = streams->instances(stream_count);
    LaunchThreads& threads = streams->threads(stream_count);
    std::vector<Variant> variants{};
    const auto per_segment = [&kernel, &exec, segments](const bool in_arena) {
      return [&kernel, &exec, segments, in_arena]() {
        const auto start = std::chrono::steady_clock::now();
        for (size_t s = 0; s < segments; ++s) {
          kernel.segment(exec, s, in_arena);
        }
        return milliseconds_since(start);
      };
    };
    const auto on_streams = [&kernel, &instances,
                             segments](const bool in_arena) {
      return [&kernel, &instances, segments, in_arena]() {
        const auto start = std::chrono::steady_clock::now();
        for (size_t s = 0; s < segments; ++s) {
          kernel.segment(instances[s % instances.size()], s, in_arena);
        }
        const double enqueued = milliseconds_since(start);
        fence_all(instances);
        return enqueued;
      };
    };
    variants.push_back({"seq", per_segment(false)});
    variants.push_back({"streams", on_streams(false)});
    variants.push_back(
        {"threads", [&kernel, &threads, segments]() {
           return threads.run([&kernel, &threads, segments](
                                  const size_t t, const Exec& instance) {
             for (size_t s = t; s < segments; s += threads.size()) {
               kernel.segment(instance, s, false);
             }
           });
         }});
    if (kernel.grouped) {
      variants.push_back({"grouped", [&kernel, &exec]() {
                            const auto start = std::chrono::steady_clock::now();
                            kernel.grouped(exec);
                            return milliseconds_since(start);
                          }});
      variants.push_back({"grouped_shared", [&kernel, &exec]() {
                            const auto start = std::chrono::steady_clock::now();
                            kernel.grouped_shared(exec);
                            return milliseconds_since(start);
                          }});
    }
    variants.push_back({"arena_seq", per_segment(true)});
    variants.push_back({"arena_streams", on_streams(true)});
    for (const std::string name : {"arena_range", "arena_range_null"}) {
      variants.push_back({name, [&kernel, &exec]() {
                            const auto start = std::chrono::steady_clock::now();
                            kernel.arena_range(exec);
                            return milliseconds_since(start);
                          }});
    }
    std::erase_if(variants, [&settings](const Variant& variant) {
      return variant.name != "seq" and
             not settings.variant_selected(variant.name);
    });
    // The first variant ("seq") is the reference; each variant's results
    // start as NaN, so a variant that misses a value fails
    std::vector<double> differences(variants.size(), 0.0);
    if (settings.check) {
      for (size_t v = 0; v < variants.size(); ++v) {
        kernel.clear_results(exec);
        exec.fence("patch execution check");
        variants[v].run();
        Kokkos::fence("patch execution check");
        if (v == 0) {
          kernel.keep_reference(exec);
        }
        differences[v] =
            kernel.difference(exec, variants[v].name.starts_with("arena"));
      }
      exec.fence("patch execution check");
    }
    recorder->time({.experiment = "launch",
                    .kernel = kernel.name,
                    .case_name = set.name,
                    .segments = segments,
                    .points = points,
                    .streams = stream_count,
                    .bytes = kernel.bytes},
                   variants, differences);
  }
}

void launch_experiment(const gsl::not_null<Recorder*> recorder,
                       const Settings& settings,
                       const gsl::not_null<Streams*> streams, const Exec& exec,
                       const gsl::not_null<std::mt19937*> generator) {
  using LaunchKernelFactory = std::function<LaunchKernel(
      const Exec&, const Settings&, const std::vector<size_t>&,
      gsl::not_null<std::mt19937*>)>;
  const std::vector<std::pair<std::string, LaunchKernelFactory>> kernels{
      {"time_stepper",
       [](const Exec& local_exec, const Settings& local_settings,
          const std::vector<size_t>& sizes,
          const gsl::not_null<std::mt19937*> local_generator) {
         return time_stepper(local_exec, local_settings, sizes, local_generator,
                             false);
       }},
      {"time_stepper_indexed",
       [](const Exec& local_exec, const Settings& local_settings,
          const std::vector<size_t>& sizes,
          const gsl::not_null<std::mt19937*> local_generator) {
         return time_stepper(local_exec, local_settings, sizes, local_generator,
                             true);
       }},
      {"gh_time_derivative", gh_time_derivative},
      {"compute_fluxes",
       [](const Exec& local_exec, const Settings& local_settings,
          const std::vector<size_t>& sizes,
          const gsl::not_null<std::mt19937*> local_generator) {
         return pointwise<grmhd::ValenciaDivClean::ComputeFluxes>(
             local_exec, local_settings, "compute_fluxes", sizes,
             local_generator);
       }},
      {"conservative_from_primitive",
       [](const Exec& local_exec, const Settings& local_settings,
          const std::vector<size_t>& sizes,
          const gsl::not_null<std::mt19937*> local_generator) {
         return pointwise<grmhd::ValenciaDivClean::ConservativeFromPrimitive>(
             local_exec, local_settings, "conservative_from_primitive", sizes,
             local_generator);
       }}};
  for (const auto& set : segment_sets(settings)) {
    if (not settings.case_selected(set.name)) {
      continue;
    }
    for (const auto& [name, factory] : kernels) {
      if (not settings.kernel_selected(name)) {
        continue;
      }
      const auto kernel = factory(exec, settings, set.sizes, generator);
      time_launches(recorder, settings, streams, exec, kernel, set);
    }
  }
}

// ---------------------------------------------------------------------------
// Experiment "exchange"

using packaged_data_tags = grmhd::GhValenciaDivClean::packaged_data_tags;

// The (face point) of the neighbor's face that the point `f` of a face of
// `extent` x `extent` points reads, in one of the 8 orientations of a square
KOKKOS_FUNCTION size_t oriented_point(const size_t f, const size_t extent,
                                      const size_t orientation) {
  size_t a = f % extent;
  size_t b = f / extent;
  if ((orientation & 1) != 0) {
    a = extent - 1 - a;
  }
  if ((orientation & 2) != 0) {
    b = extent - 1 - b;
  }
  if ((orientation & 4) != 0) {
    const size_t swap = a;
    a = b;
    b = swap;
  }
  return a + extent * b;
}

// Interleaves the bits of the three indices (the Z curve)
uint64_t z_curve_index(const std::array<size_t, 3>& index) {
  uint64_t result = 0;
  for (size_t bit = 0; bit < 20; ++bit) {
    for (size_t d = 0; d < 3; ++d) {
      result |= static_cast<uint64_t>((gsl::at(index, d) >> bit) & 1)
                << (3 * bit + d);
    }
  }
  return result;
}

// A periodic lattice of elements in patches, and the faces each patch reads
struct Lattice {
  Lattice(const std::array<size_t, 3>& extents, const size_t patches) {
    const size_t elements = extents[0] * extents[1] * extents[2];
    const auto index_of = [&extents](const size_t e) {
      return std::array<size_t, 3>{e % extents[0],
                                   (e / extents[0]) % extents[1],
                                   e / (extents[0] * extents[1])};
    };
    std::vector<size_t> order(elements);
    for (size_t e = 0; e < elements; ++e) {
      order[e] = e;
    }
    std::ranges::sort(order, [&index_of](const size_t a, const size_t b) {
      return z_curve_index(index_of(a)) < z_curve_index(index_of(b));
    });
    patch_of.resize(elements);
    slot_of.resize(elements);
    elements_of.resize(patches);
    for (size_t k = 0; k < elements; ++k) {
      // Pieces whose sizes differ by at most one
      const size_t patch = k * patches / elements;
      patch_of[order[k]] = patch;
      slot_of[order[k]] = elements_of[patch].size();
      elements_of[patch].push_back(order[k]);
    }
    neighbors.resize(elements);
    for (size_t e = 0; e < elements; ++e) {
      const auto index = index_of(e);
      for (size_t direction = 0; direction < 6; ++direction) {
        const size_t d = direction / 2;
        auto neighbor = index;
        gsl::at(neighbor, d) =
            (gsl::at(index, d) + gsl::at(extents, d) +
             (direction % 2 == 0 ? gsl::at(extents, d) - 1 : 1)) %
            gsl::at(extents, d);
        gsl::at(neighbors[e], direction) =
            neighbor[0] + extents[0] * (neighbor[1] + extents[1] * neighbor[2]);
      }
    }
  }

  std::vector<size_t> patch_of{};
  std::vector<size_t> slot_of{};
  std::vector<std::vector<size_t>> elements_of{};
  std::vector<std::array<size_t, 6>> neighbors{};
};

// A face that a patch reads: from where (a contiguous run of `face_points`
// values for each component, `component_stride` apart) into which face of
// which patch's exterior data
struct FaceRead {
  const double* source = nullptr;
  size_t source_size = 0;
  size_t source_component_stride = 0;
  double* destination = nullptr;
  size_t destination_size = 0;
  size_t destination_component_stride = 0;
  uint32_t orientation = 0;
};

// Reads the faces `reads` (one thread per point, component and face)
struct ReadFaces {
  Kokkos::View<const FaceRead*> reads;
  size_t extent;
  size_t components;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t face_points = extent * extent;
    const size_t f = k % face_points;
    const size_t c = (k / face_points) % components;
    const FaceRead& read = reads(k / (face_points * components));
    const ConstUnmanaged1D source{read.source, read.source_size};
    const Unmanaged1D destination{read.destination, read.destination_size};
    destination(f + c * read.destination_component_stride) =
        source(oriented_point(f, extent, read.orientation) +
               c * read.source_component_stride);
  }
};

// The data of the faces of a patch: (face point, component, face), the face
// `6 * slot + direction`
Strided3D face_batch(const Kokkos::View<double*>& allocation,
                     const size_t face_points, const size_t components,
                     const size_t faces) {
  return Strided3D{allocation.data(),
                   Kokkos::LayoutStride(face_points, 1, components,
                                        component_stride(face_points * faces),
                                        faces, face_points)};
}

Kokkos::View<double*> allocate_face_batch(const Exec& exec,
                                          const size_t face_points,
                                          const size_t components,
                                          const size_t faces,
                                          const std::string& label) {
  return Kokkos::View<double*>{
      Kokkos::view_alloc(exec, label),
      component_stride(face_points * faces) * components};
}

// Fills the packaged data with values that differ between all points,
// components, faces and patches
struct FillFaces {
  Strided3D faces;
  size_t patch;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = faces.extent(0);
    const size_t components = faces.extent(1);
    const size_t f = k % points;
    const size_t c = (k / points) % components;
    const size_t face = k / (points * components);
    faces(f, c, face) = 1.0 + 1.0e-3 * static_cast<double>(f) +
                        1.0e-6 * static_cast<double>(c) +
                        1.0e-2 * static_cast<double>(face) +
                        1.0e3 * static_cast<double>(patch);
  }
};

// The view of the run of `size` values at `data`
template <typename T>
Kokkos::View<T*, Kokkos::MemoryUnmanaged> run_at(T* const data,
                                                 const size_t size) {
  return Kokkos::View<T*, Kokkos::MemoryUnmanaged>{data, size};
}

class Exchange {
 public:
  Exchange(const Exec& exec, const Settings& settings, const size_t extent,
           const size_t number_of_patches)
      : extent_(extent),
        face_points_(extent * extent),
        lattice_(settings.lattice, number_of_patches) {
    const size_t patches = number_of_patches;
    // Each patch's packaged data, exterior data and outbox (one of the two
    // buffers of each: the patches alternate between them every substep, which
    // doesn't change the work of a substep)
    for (size_t p = 0; p < patches; ++p) {
      const size_t faces = 6 * lattice_.elements_of[p].size();
      packaged_.push_back(allocate_face_batch(exec, face_points_, components_,
                                              faces, "packaged"));
      exterior_.push_back(allocate_face_batch(exec, face_points_, components_,
                                              faces, "exterior"));
      Kokkos::parallel_for("patch execution fill faces",
                           Policy(exec, 0, face_points_ * components_ * faces),
                           FillFaces{.faces = packaged(p), .patch = p});
    }
    // The faces of each patch that patches read: in the same patch (`own`)
    // or in another (through the outbox), and where they are in the outbox
    std::vector<std::vector<FaceRead>> own(patches);
    std::vector<std::vector<FaceRead>> direct(patches);
    std::vector<std::vector<FaceRead>> inter(patches);
    std::vector<std::vector<size_t>> outbox_faces(patches);
    std::vector<std::vector<size_t>> outbox_index_of_face(patches);
    for (size_t p = 0; p < patches; ++p) {
      outbox_index_of_face[p].assign(6 * lattice_.elements_of[p].size(),
                                     std::numeric_limits<size_t>::max());
    }
    // The writer's faces with neighbors in other patches go to its outbox
    for (size_t e = 0; e < lattice_.patch_of.size(); ++e) {
      const size_t p = lattice_.patch_of[e];
      for (size_t direction = 0; direction < 6; ++direction) {
        const size_t neighbor = gsl::at(lattice_.neighbors[e], direction);
        if (lattice_.patch_of[neighbor] != p) {
          const size_t face = 6 * lattice_.slot_of[e] + direction;
          outbox_index_of_face[p][face] = outbox_faces[p].size();
          outbox_faces[p].push_back(face);
        }
      }
    }
    for (size_t p = 0; p < patches; ++p) {
      outboxes_.emplace_back(Kokkos::view_alloc(exec, "outbox"),
                             std::max(size_t{1}, face_points_ * components_ *
                                                     outbox_faces[p].size()));
    }
    std::vector<std::vector<std::vector<FaceRead>>> outbox_reads(patches);
    for (size_t p = 0; p < patches; ++p) {
      outbox_reads[p].resize(patches);
    }
    std::mt19937 orientations{12345};
    for (size_t e = 0; e < lattice_.patch_of.size(); ++e) {
      const size_t p = lattice_.patch_of[e];
      for (size_t direction = 0; direction < 6; ++direction) {
        const size_t neighbor = gsl::at(lattice_.neighbors[e], direction);
        const size_t q = lattice_.patch_of[neighbor];
        const size_t face = 6 * lattice_.slot_of[e] + direction;
        // The neighbor's face that touches this one
        const size_t neighbor_face =
            6 * lattice_.slot_of[neighbor] + (direction ^ 1);
        const auto orientation = static_cast<uint32_t>(orientations() % 8);
        const FaceRead from_packaged{
            .source = face_run(packaged_[q], q, neighbor_face).data(),
            .source_size = face_run(packaged_[q], q, neighbor_face).extent(0),
            .source_component_stride = packaged(q).stride(1),
            .destination = face_run(exterior_[p], p, face).data(),
            .destination_size = face_run(exterior_[p], p, face).extent(0),
            .destination_component_stride = exterior(p).stride(1),
            .orientation = orientation};
        direct[p].push_back(from_packaged);
        if (q == p) {
          own[p].push_back(from_packaged);
        } else {
          inter[p].push_back(from_packaged);
          // In the writer's outbox the data of each face is indexed by face
          // point and component
          const size_t j = outbox_index_of_face[q][neighbor_face];
          FaceRead from_outbox = from_packaged;
          const auto run = Kokkos::subview(
              outboxes_[q], std::pair{j * face_points_ * components_,
                                      (j + 1) * face_points_ * components_});
          from_outbox.source = run.data();
          from_outbox.source_size = run.extent(0);
          from_outbox.source_component_stride = face_points_;
          outbox_reads[p][q].push_back(from_outbox);
        }
      }
    }
    for (size_t p = 0; p < patches; ++p) {
      own_reads_.push_back(to_device(exec, own[p]));
      inter_reads_.push_back(to_device(exec, inter[p]));
      direct_reads_.push_back(to_device(exec, direct[p]));
      std::vector<FaceRead> all_outbox_reads{};
      std::vector<Kokkos::View<const FaceRead*>> by_writer{};
      for (size_t q = 0; q < patches; ++q) {
        if (not outbox_reads[p][q].empty()) {
          by_writer.push_back(to_device(exec, outbox_reads[p][q]));
          all_outbox_reads.insert(all_outbox_reads.end(),
                                  outbox_reads[p][q].begin(),
                                  outbox_reads[p][q].end());
        }
      }
      outbox_reads_by_writer_.push_back(std::move(by_writer));
      outbox_reads_.push_back(to_device(exec, all_outbox_reads));
      // The outbox writes, as reads from the packaged data into the outbox
      std::vector<FaceRead> writes{};
      for (size_t j = 0; j < outbox_faces[p].size(); ++j) {
        const auto run = Kokkos::subview(
            outboxes_[p], std::pair{j * face_points_ * components_,
                                    (j + 1) * face_points_ * components_});
        const auto source = face_run(packaged_[p], p, outbox_faces[p][j]);
        writes.push_back(
            FaceRead{.source = source.data(),
                     .source_size = source.extent(0),
                     .source_component_stride = packaged(p).stride(1),
                     .destination = run.data(),
                     .destination_size = run.extent(0),
                     .destination_component_stride = face_points_,
                     .orientation = 0});
      }
      outbox_writes_.push_back(to_device(exec, writes));
      inter_faces_ += outbox_faces[p].size();
    }
    std::vector<FaceRead> all_direct{};
    for (const auto& reads : direct) {
      all_direct.insert(all_direct.end(), reads.begin(), reads.end());
    }
    all_direct_reads_ = to_device(exec, all_direct);
    exec.fence("patch execution exchange");
  }

  size_t number_of_patches() const { return packaged_.size(); }
  size_t number_of_faces() const { return all_direct_reads_.extent(0); }
  size_t inter_patch_faces() const { return inter_faces_; }
  size_t values() const {
    return number_of_faces() * face_points_ * components_;
  }

  // Enqueue reading the `reads` on `exec`
  void read(const Exec& exec,
            const Kokkos::View<const FaceRead*>& reads) const {
    if (reads.extent(0) == 0) {
      return;
    }
    Kokkos::parallel_for(
        "patch execution read faces",
        Policy(exec, 0, reads.extent(0) * face_points_ * components_),
        ReadFaces{
            .reads = reads, .extent = extent_, .components = components_});
  }

  // The variants, with the patches on the `instances`
  void outbox(const std::vector<Exec>& instances) const {
    for (size_t p = 0; p < number_of_patches(); ++p) {
      read(instances[p % instances.size()], outbox_writes_[p]);
    }
    // The device wait before the notices
    fence_all(instances);
    for (size_t p = 0; p < number_of_patches(); ++p) {
      const auto& exec = instances[p % instances.size()];
      read(exec, own_reads_[p]);
      for (const auto& reads : outbox_reads_by_writer_[p]) {
        read(exec, reads);
      }
    }
  }
  void outbox_table(const std::vector<Exec>& instances) const {
    for (size_t p = 0; p < number_of_patches(); ++p) {
      read(instances[p % instances.size()], outbox_writes_[p]);
    }
    fence_all(instances);
    for (size_t p = 0; p < number_of_patches(); ++p) {
      const auto& exec = instances[p % instances.size()];
      read(exec, own_reads_[p]);
      read(exec, outbox_reads_[p]);
    }
  }
  void direct(const std::vector<Exec>& instances) const {
    for (size_t p = 0; p < number_of_patches(); ++p) {
      const auto& exec = instances[p % instances.size()];
      read(exec, own_reads_[p]);
      read(exec, inter_reads_[p]);
    }
  }
  void direct_merged(const std::vector<Exec>& instances) const {
    for (size_t p = 0; p < number_of_patches(); ++p) {
      read(instances[p % instances.size()], direct_reads_[p]);
    }
  }
  void direct_global(const Exec& exec) const { read(exec, all_direct_reads_); }

  void clear(const Exec& exec) const {
    for (const auto& exterior : exterior_) {
      Kokkos::deep_copy(exec, exterior,
                        std::numeric_limits<double>::quiet_NaN());
    }
  }
  // Keeps the exterior data as the reference
  void keep_reference(const Exec& exec) {
    reference_.clear();
    for (const auto& exterior : exterior_) {
      reference_.emplace_back(
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "reference"),
          exterior.extent(0));
      Kokkos::deep_copy(exec, reference_.back(), exterior);
    }
  }
  // The largest difference of the exterior data from the reference (only the
  // values, not the padding)
  double difference(const Exec& exec) const {
    double result = 0.0;
    for (size_t p = 0; p < number_of_patches(); ++p) {
      const size_t faces = 6 * lattice_.elements_of[p].size();
      const auto a = face_batch(exterior_[p], face_points_, components_, faces);
      const auto b =
          face_batch(reference_[p], face_points_, components_, faces);
      double patch_result = 0.0;
      Kokkos::parallel_reduce(
          "patch execution difference",
          Policy(exec, 0, a.extent(0) * a.extent(1) * a.extent(2)),
          MaxDifference3D{.a = a, .b = b}, Kokkos::Max<double>(patch_result));
      result = std::max(result, patch_result);
    }
    return result;
  }

 private:
  Strided3D packaged(const size_t p) const {
    return face_batch(packaged_[p], face_points_, components_,
                      6 * lattice_.elements_of[p].size());
  }
  Strided3D exterior(const size_t p) const {
    return face_batch(exterior_[p], face_points_, components_,
                      6 * lattice_.elements_of[p].size());
  }
  // The values of the face `face` of patch `p`'s face batch `allocation`, from
  // its first value to its last
  Unmanaged1D face_run(const Kokkos::View<double*>& allocation, const size_t p,
                       const size_t face) const {
    const auto batch = face_batch(allocation, face_points_, components_,
                                  6 * lattice_.elements_of[p].size());
    const auto first =
        Kokkos::subview(batch, Kokkos::ALL(), Kokkos::ALL(), face);
    return Unmanaged1D{first.data(),
                       (components_ - 1) * batch.stride(1) + face_points_};
  }
  static Kokkos::View<const FaceRead*> to_device(
      const Exec& exec, const std::vector<FaceRead>& reads) {
    const Kokkos::View<FaceRead*> result{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "face reads"),
        reads.size()};
    const auto host = Kokkos::create_mirror_view(result);
    for (size_t k = 0; k < reads.size(); ++k) {
      host(k) = reads[k];
    }
    Kokkos::deep_copy(exec, result, host);
    exec.fence("patch execution face reads");
    return result;
  }

  size_t extent_;
  size_t face_points_;
  size_t components_ = number_of_components<packaged_data_tags>;
  Lattice lattice_;
  size_t inter_faces_ = 0;
  std::vector<Kokkos::View<double*>> packaged_{};
  std::vector<Kokkos::View<double*>> exterior_{};
  std::vector<Kokkos::View<double*>> outboxes_{};
  std::vector<Kokkos::View<double*>> reference_{};
  // For each patch: the reads of its faces from its own packaged data, of
  // the faces of other patches directly from their packaged data, of all its
  // faces directly, of the faces of other patches from their outboxes (all,
  // and by writer), and the writes of its outbox
  std::vector<Kokkos::View<const FaceRead*>> own_reads_{};
  std::vector<Kokkos::View<const FaceRead*>> inter_reads_{};
  std::vector<Kokkos::View<const FaceRead*>> direct_reads_{};
  std::vector<Kokkos::View<const FaceRead*>> outbox_reads_{};
  std::vector<std::vector<Kokkos::View<const FaceRead*>>>
      outbox_reads_by_writer_{};
  std::vector<Kokkos::View<const FaceRead*>> outbox_writes_{};
  // The reads of all faces of all patches directly
  Kokkos::View<const FaceRead*> all_direct_reads_{};
};

void exchange_experiment(const gsl::not_null<Recorder*> recorder,
                         const Settings& settings,
                         const gsl::not_null<Streams*> streams,
                         const Exec& exec) {
  for (const size_t extent : settings.exchange_extents) {
    const std::string kernel = "exchange_n" + std::to_string(extent);
    if (not settings.kernel_selected(kernel) and
        not settings.kernel_selected("exchange")) {
      continue;
    }
    for (const size_t patches : settings.exchange_patches) {
      const size_t elements =
          settings.lattice[0] * settings.lattice[1] * settings.lattice[2];
      if (patches > elements) {
        continue;
      }
      const std::string case_name = "lattice_P" + std::to_string(patches);
      if (not settings.case_selected(case_name)) {
        continue;
      }
      Exchange exchange{exec, settings, extent, patches};
      for (const size_t requested : settings.exchange_streams) {
        const size_t stream_count = std::min(requested, patches);
        const auto& instances = streams->instances(stream_count);
        const auto timed = [&instances](const auto& run) {
          return [&instances, run]() {
            const auto start = std::chrono::steady_clock::now();
            run(instances);
            const double enqueued = milliseconds_since(start);
            fence_all(instances);
            return enqueued;
          };
        };
        std::vector<Variant> variants{
            {"outbox",
             timed([&exchange](const std::vector<Exec>& local_instances) {
               exchange.outbox(local_instances);
             })},
            {"outbox_table",
             timed([&exchange](const std::vector<Exec>& local_instances) {
               exchange.outbox_table(local_instances);
             })},
            {"direct",
             timed([&exchange](const std::vector<Exec>& local_instances) {
               exchange.direct(local_instances);
             })},
            {"direct_merged",
             timed([&exchange](const std::vector<Exec>& local_instances) {
               exchange.direct_merged(local_instances);
             })},
            {"direct_global",
             timed([&exchange](const std::vector<Exec>& local_instances) {
               exchange.direct_global(local_instances[0]);
             })}};
        std::erase_if(variants, [&settings](const Variant& variant) {
          return variant.name != "outbox" and
                 not settings.variant_selected(variant.name);
        });
        std::vector<double> differences(variants.size(), 0.0);
        if (settings.check) {
          for (size_t v = 0; v < variants.size(); ++v) {
            exchange.clear(exec);
            exec.fence("patch execution check");
            variants[v].run();
            Kokkos::fence("patch execution check");
            if (v == 0) {
              exchange.keep_reference(exec);
            }
            differences[v] = exchange.difference(exec);
          }
        }
        recorder->time(
            {.experiment = "exchange",
             .kernel = kernel,
             .case_name = case_name + "_inter" +
                          std::to_string(exchange.inter_patch_faces()),
             .segments = patches,
             .points = exchange.values(),
             .streams = stream_count,
             .bytes = 16.0 * static_cast<double>(exchange.values())},
            variants, differences);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Experiment "graphs": a chain of kernels per segment (as the work of a patch
// in a substep), launched as today's patches do (per segment, on streams or
// threads), as CUDA graphs (captured once, then launched with one call), or
// as one launch per kernel over an arena (the batched ideal)

#ifdef KOKKOS_ENABLE_CUDA
// A CUDA graph captured from launches on streams, and its executable form
class CudaGraph {
 public:
  CudaGraph() = default;
  CudaGraph(const CudaGraph&) = delete;
  CudaGraph& operator=(const CudaGraph&) = delete;
  CudaGraph(CudaGraph&&) = delete;
  CudaGraph& operator=(CudaGraph&&) = delete;
  ~CudaGraph() {
    if (executable_ != nullptr) {
      cudaGraphExecDestroy(executable_);
    }
    if (graph_ != nullptr) {
      cudaGraphDestroy(graph_);
    }
  }

  // One graph of the launches of `launch(exec)` on the stream of `exec`,
  // captured in the calling thread only
  template <typename Launch>
  void capture_serial(const Kokkos::Cuda& exec, const Launch& launch) {
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaStreamBeginCapture(
        exec.cuda_stream(), cudaStreamCaptureModeThreadLocal));
    launch(exec);
    KOKKOS_IMPL_CUDA_SAFE_CALL(
        cudaStreamEndCapture(exec.cuda_stream(), &graph_));
    instantiate();
  }

  // One graph with an independent branch for each `launches[b](exec)`, each
  // captured on the stream of `exec`
  template <typename Launch>
  void capture_branches(const Kokkos::Cuda& exec,
                        const std::vector<Launch>& launches) {
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaGraphCreate(&graph_, 0));
    for (const auto& launch : launches) {
      cudaGraph_t branch = nullptr;
      KOKKOS_IMPL_CUDA_SAFE_CALL(cudaStreamBeginCapture(
          exec.cuda_stream(), cudaStreamCaptureModeThreadLocal));
      launch(exec);
      KOKKOS_IMPL_CUDA_SAFE_CALL(
          cudaStreamEndCapture(exec.cuda_stream(), &branch));
      cudaGraphNode_t node = nullptr;
      KOKKOS_IMPL_CUDA_SAFE_CALL(
          cudaGraphAddChildGraphNode(&node, graph_, nullptr, 0, branch));
      KOKKOS_IMPL_CUDA_SAFE_CALL(cudaGraphDestroy(branch));
    }
    instantiate();
  }

  // Launch the graph on the stream of `exec`
  void launch(const Kokkos::Cuda& exec) const {
    KOKKOS_IMPL_CUDA_SAFE_CALL(
        cudaGraphLaunch(executable_, exec.cuda_stream()));
  }

  size_t number_of_nodes() const {
    size_t count = 0;
    KOKKOS_IMPL_CUDA_SAFE_CALL(cudaGraphGetNodes(graph_, nullptr, &count));
    return count;
  }

 private:
  void instantiate() {
    KOKKOS_IMPL_CUDA_SAFE_CALL(
        cudaGraphInstantiateWithFlags(&executable_, graph_, 0));
  }

  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t executable_ = nullptr;
};
#endif  // KOKKOS_ENABLE_CUDA

void graphs_experiment(const gsl::not_null<Recorder*> recorder,
                       const Settings& settings,
                       const gsl::not_null<Streams*> streams, const Exec& exec,
                       const gsl::not_null<std::mt19937*> generator) {
  std::vector<SegmentSet> sets{};
  for (const size_t points : settings.graph_points) {
    for (const size_t segments : settings.graph_segments) {
      if (segments > points) {
        continue;
      }
      std::vector<size_t> sizes(segments, points / segments);
      sizes[0] += points % segments;
      sets.push_back({"uniform_S" + std::to_string(segments) + "_N" +
                          std::to_string(points),
                      std::move(sizes)});
    }
  }
  for (const auto& set : segment_sets(settings)) {
    if (set.name.starts_with("meshes_M64") or
        (settings.mesh_segments.size() == 1 and
         set.name.starts_with("meshes"))) {
      sets.push_back(set);
    }
  }
  for (const auto& set : sets) {
    if (not settings.case_selected(set.name)) {
      continue;
    }
    // The kernels of the chain: each segment's chain is `repeats` times
    // (conservative from primitive, fluxes, time stepper), as the work of a
    // patch is a chain of different kernels
    std::vector<LaunchKernel> kernels{};
    kernels.push_back(
        pointwise<grmhd::ValenciaDivClean::ConservativeFromPrimitive>(
            exec, settings, "conservative_from_primitive", set.sizes,
            generator));
    kernels.push_back(pointwise<grmhd::ValenciaDivClean::ComputeFluxes>(
        exec, settings, "compute_fluxes", set.sizes, generator));
    kernels.push_back(
        time_stepper(exec, settings, set.sizes, generator, false));
    const size_t segments = set.sizes.size();
    const size_t repeats = settings.graph_repeats;
    size_t points = 0;
    for (const size_t size : set.sizes) {
      points += size;
    }
    double bytes = 0.0;
    for (const auto& kernel : kernels) {
      bytes += static_cast<double>(repeats) * kernel.bytes;
    }
    const auto chain = [&kernels, repeats](const Exec& local_exec,
                                           const size_t s) {
      for (size_t r = 0; r < repeats; ++r) {
        for (const auto& kernel : kernels) {
          kernel.segment(local_exec, s, false);
        }
      }
    };
    const size_t stream_count = std::min(settings.graph_streams, segments);
    const auto& instances = streams->instances(stream_count);
    LaunchThreads& threads = streams->threads(std::min(segments, size_t{64}));
    const auto timed = [](const auto& run) {
      return [run]() {
        const auto start = std::chrono::steady_clock::now();
        run();
        return milliseconds_since(start);
      };
    };
    std::vector<Variant> variants{};
    variants.push_back({"seq", timed([&chain, &exec, segments]() {
                          for (size_t s = 0; s < segments; ++s) {
                            chain(exec, s);
                          }
                        })});
    variants.push_back({"streams", timed([&chain, &instances, segments]() {
                          for (size_t s = 0; s < segments; ++s) {
                            chain(instances[s % instances.size()], s);
                          }
                          fence_all(instances);
                        })});
    variants.push_back(
        {"threads", [&chain, &threads, segments]() {
           return threads.run([&chain, &threads, segments](
                                  const size_t t, const Exec& instance) {
             for (size_t s = t; s < segments; s += threads.size()) {
               chain(instance, s);
             }
           });
         }});
    variants.push_back({"range", timed([&kernels, &exec, repeats]() {
                          for (size_t r = 0; r < repeats; ++r) {
                            for (const auto& kernel : kernels) {
                              kernel.arena_range(exec);
                            }
                          }
                        })});
#ifdef KOKKOS_ENABLE_CUDA
    // Captured once (after the warmup of the launches above, e.g. of
    // Kokkos' first-launch setup), on a stream of its own
    std::shared_ptr<CudaGraph> serial_graph{};
    std::shared_ptr<CudaGraph> branch_graph{};
    std::optional<Exec> capture_exec{};
    if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) {
      for (const auto& variant : variants) {
        variant.run();
      }
      Kokkos::fence("patch execution before capture");
      capture_exec = make_instances(1).front();
      const auto capture_start = std::chrono::steady_clock::now();
      serial_graph = std::make_shared<CudaGraph>();
      serial_graph->capture_serial(*capture_exec,
                                   [&chain, segments](const Exec& local_exec) {
                                     for (size_t s = 0; s < segments; ++s) {
                                       chain(local_exec, s);
                                     }
                                   });
      const double serial_capture_ms = milliseconds_since(capture_start);
      std::vector<std::function<void(const Exec&)>> branches{};
      for (size_t s = 0; s < segments; ++s) {
        branches.emplace_back(
            [&chain, s](const Exec& local_exec) { chain(local_exec, s); });
      }
      const auto branch_start = std::chrono::steady_clock::now();
      branch_graph = std::make_shared<CudaGraph>();
      branch_graph->capture_branches(*capture_exec, branches);
      Parallel::printf(
          "graphs %s: capture and instantiation %f ms (serial, %zu nodes), "
          "%f ms (%zu branches)\n",
          set.name, serial_capture_ms, serial_graph->number_of_nodes(),
          milliseconds_since(branch_start), segments);
      variants.push_back({"graph_seq", timed([serial_graph, &capture_exec]() {
                            serial_graph->launch(*capture_exec);
                          })});
      variants.push_back(
          {"graph_branches", timed([branch_graph, &capture_exec]() {
             branch_graph->launch(*capture_exec);
           })});
      // A graph per segment (as a graph per patch in today's design),
      // launched from a thread per segment (up to 64, each fencing its
      // stream, as the patches) or from one thread onto the streams
      std::vector<std::shared_ptr<CudaGraph>> segment_graphs{};
      const auto segment_start = std::chrono::steady_clock::now();
      for (size_t s = 0; s < segments; ++s) {
        segment_graphs.push_back(std::make_shared<CudaGraph>());
        segment_graphs.back()->capture_serial(
            *capture_exec,
            [&chain, s](const Exec& local_exec) { chain(local_exec, s); });
      }
      Parallel::printf(
          "graphs %s: capture and instantiation %f ms (%zu "
          "graphs of a segment each)\n",
          set.name, milliseconds_since(segment_start), segments);
      variants.push_back(
          {"graph_threads", [segment_graphs, &threads, segments]() {
             return threads.run([&segment_graphs, &threads, segments](
                                    const size_t t, const Exec& instance) {
               for (size_t s = t; s < segments; s += threads.size()) {
                 segment_graphs[s]->launch(instance);
               }
             });
           }});
      variants.push_back(
          {"graph_streams", timed([segment_graphs, &instances, segments]() {
             for (size_t s = 0; s < segments; ++s) {
               segment_graphs[s]->launch(instances[s % instances.size()]);
             }
             fence_all(instances);
           })});
    }
#endif  // KOKKOS_ENABLE_CUDA
    std::erase_if(variants, [&settings](const Variant& variant) {
      return variant.name != "seq" and
             not settings.variant_selected(variant.name);
    });
    // The results of each variant (all kernels) against those of "seq"; each
    // variant's results start as NaN
    std::vector<double> differences(variants.size(), 0.0);
    if (settings.check) {
      for (size_t v = 0; v < variants.size(); ++v) {
        for (const auto& kernel : kernels) {
          kernel.clear_results(exec);
        }
        Kokkos::fence("patch execution check");
        variants[v].run();
        Kokkos::fence("patch execution check");
        const bool in_arena = variants[v].name == "range";
        for (const auto& kernel : kernels) {
          if (v == 0) {
            kernel.keep_reference(exec);
          }
          differences[v] =
              std::max(differences[v], kernel.difference(exec, in_arena));
        }
      }
      exec.fence("patch execution check");
    }
    recorder->time({.experiment = "graphs",
                    .kernel = "chain_x" + std::to_string(repeats),
                    .case_name = set.name,
                    .segments = segments,
                    .points = points,
                    .streams = stream_count,
                    .bytes = bytes},
                   variants, differences);
  }
}

// ---------------------------------------------------------------------------
// Experiment "meshes": kernels on elements of different meshes in one patch

using PartialDerivativesKokkos_detail::MeshStages;
using DerivativeMember = PartialDerivativesKokkos_detail::Member;

// The extents of each element of a mix of meshes (in any order)
struct MeshMix {
  std::string name;
  std::vector<std::array<size_t, 3>> extents;
};

// The mixes of `elements` elements (see the experiment's description). The
// random draws depend only on the number of elements, so each pass and each
// derived mix has the same elements.
std::vector<MeshMix> mesh_mixes(const Settings& settings,
                                const size_t elements) {
  const auto [lowest, highest] = settings.mix_extents;
  std::vector<MeshMix> result{};
  result.reserve(settings.mix_uniform_extents.size() + 4);
  for (const size_t n : settings.mix_uniform_extents) {
    result.push_back({"uniform_" + std::to_string(n),
                      std::vector<std::array<size_t, 3>>(elements, {n, n, n})});
  }
  std::mt19937 generator{
      static_cast<std::mt19937::result_type>(1234567 + elements)};
  std::uniform_int_distribution<size_t> extent{lowest, highest};
  std::vector<std::array<size_t, 3>> random(elements);
  for (auto& element : random) {
    element = {extent(generator), extent(generator), extent(generator)};
  }
  const std::string range =
      std::to_string(lowest) + "_" + std::to_string(highest);
  result.push_back({"random_" + range, random});
  // Rounded up to even extents (at most `highest + 1`)
  std::vector<std::array<size_t, 3>> even = random;
  for (auto& element : even) {
    for (size_t& n : element) {
      n += n % 2;
    }
  }
  result.push_back({"even_" + range, std::move(even)});
  // Isotropic, the largest extent of each element
  std::vector<std::array<size_t, 3>> isotropic = random;
  for (auto& element : isotropic) {
    const size_t n = *std::ranges::max_element(element);
    element = {n, n, n};
  }
  result.push_back({"iso_" + range, std::move(isotropic)});
  // Half the elements of the smallest and half of the largest mesh
  std::vector<std::array<size_t, 3>> bimodal(elements);
  for (size_t e = 0; e < elements; ++e) {
    const size_t n = e % 2 == 0 ? lowest : highest;
    bimodal[e] = {n, n, n};
  }
  result.push_back({"bimodal_" + range, std::move(bimodal)});
  return result;
}

// A value in [-1, 1) that looks random, of the index `k`
KOKKOS_FUNCTION double hashed_value(const size_t k) {
  uint64_t x = (static_cast<uint64_t>(k) + 1) * 0x9E3779B97F4A7C15ULL;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 32;
  return static_cast<double>(x >> 11) * 0x1.0p-52 - 1.0;
}

struct FillHashed {
  Unmanaged1D values;
  double offset;
  double scale;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    values(k) = offset + scale * hashed_value(k);
  }
};

// The elements of a mix in one patch: sorted by mesh (the distinct meshes
// sorted by their number of points), each mesh's elements one after the other
// in a segment of an arena (each segment starting at a multiple of 16
// points) with one component stride for all, as the segments of a flat
// `PatchVariables`. Also the points of the faces of all elements (each
// element's 6 faces one after the other, in the order of the elements) and
// the arena point of each face point.
class MeshElements {
 public:
  MeshElements(const Exec& exec, const MeshMix& mix) {
    std::vector<std::array<size_t, 3>> sorted = mix.extents;
    const auto points_of = [](const std::array<size_t, 3>& extents) {
      return extents[0] * extents[1] * extents[2];
    };
    std::ranges::sort(sorted, [&points_of](const auto& a, const auto& b) {
      return points_of(a) != points_of(b) ? points_of(a) < points_of(b) : a < b;
    });
    number_of_elements_ = sorted.size();
    std::vector<uint32_t> element_mesh(number_of_elements_);
    std::vector<size_t> element_offset(number_of_elements_);
    for (size_t e = 0; e < number_of_elements_; ++e) {
      if (e == 0 or sorted[e] != sorted[e - 1]) {
        meshes_.emplace_back(sorted[e], Spectral::Basis::Legendre,
                             Spectral::Quadrature::GaussLobatto);
        first_element_.push_back(e);
        element_count_.push_back(0);
        points_ = aligned(points_);
        segment_offset_.push_back(points_);
      }
      ++element_count_.back();
      element_mesh[e] = static_cast<uint32_t>(meshes_.size() - 1);
      element_offset[e] = points_;
      points_ += points_of(sorted[e]);
      element_points_ += points_of(sorted[e]);
    }
    stride_ = component_stride(points_);
    // The faces in the order of the elements
    std::vector<size_t> face_volume_point{};
    for (size_t e = 0; e < number_of_elements_; ++e) {
      if (e == 0 or element_mesh[e] != element_mesh[e - 1]) {
        face_first_.push_back(face_volume_point.size());
      }
      const auto& n = sorted[e];
      for (size_t d = 0; d < 3; ++d) {
        const size_t d1 = (d + 1) % 3;
        const size_t d2 = (d + 2) % 3;
        for (const size_t side : {size_t{0}, gsl::at(n, d) - 1}) {
          for (size_t j = 0; j < gsl::at(n, d2); ++j) {
            for (size_t i = 0; i < gsl::at(n, d1); ++i) {
              std::array<size_t, 3> index{};
              gsl::at(index, d) = side;
              gsl::at(index, d1) = i;
              gsl::at(index, d2) = j;
              face_volume_point.push_back(element_offset[e] + index[0] +
                                          n[0] * (index[1] + n[1] * index[2]));
            }
          }
        }
      }
    }
    face_first_.push_back(face_volume_point.size());
    face_points_ = face_volume_point.size();
    face_stride_ = component_stride(face_points_);
    element_mesh_ = to_device(exec, "mesh elements meshes", element_mesh);
    element_offset_ = to_device(exec, "mesh elements offsets", element_offset);
    face_volume_point_ =
        to_device(exec, "mesh elements face points", face_volume_point);
    exec.fence("mesh elements");
  }

  size_t number_of_elements() const { return number_of_elements_; }
  size_t number_of_meshes() const { return meshes_.size(); }
  const Mesh<3>& mesh(const size_t m) const { return meshes_[m]; }
  size_t first_element(const size_t m) const { return first_element_[m]; }
  size_t element_count(const size_t m) const { return element_count_[m]; }
  // The arena point of the first point of mesh `m`'s first element
  size_t segment_offset(const size_t m) const { return segment_offset_[m]; }
  // The points of the arena (with the padding between the segments) and of
  // the elements
  size_t points() const { return points_; }
  size_t element_points() const { return element_points_; }
  size_t stride() const { return stride_; }
  // The first face point of mesh `m`'s elements (and the number of face
  // points at `m = number_of_meshes()`)
  size_t face_first(const size_t m) const { return face_first_[m]; }
  size_t face_points() const { return face_points_; }
  size_t face_stride() const { return face_stride_; }
  const Kokkos::View<uint32_t*>& element_mesh() const { return element_mesh_; }
  const Kokkos::View<size_t*>& element_offset() const {
    return element_offset_;
  }
  const Kokkos::View<size_t*>& face_volume_point() const {
    return face_volume_point_;
  }

  // The segment of mesh `m` of `components` components in the arena `data`
  // (with this stride), indexed (point, component, element)
  Strided3D segment(const Kokkos::View<double*>& data, const size_t m,
                    const size_t components) const {
    const size_t n = meshes_[m].number_of_grid_points();
    return Strided3D{
        Kokkos::subview(data, std::pair{segment_offset_[m], data.extent(0)})
            .data(),
        Kokkos::LayoutStride(n, 1, components, stride_, element_count_[m], n)};
  }

 private:
  template <typename T>
  static Kokkos::View<T*> to_device(const Exec& exec, const std::string& label,
                                    const std::vector<T>& values) {
    const Kokkos::View<T*> result{Kokkos::view_alloc(exec, label),
                                  values.size()};
    const auto host = Kokkos::create_mirror_view(result);
    for (size_t k = 0; k < values.size(); ++k) {
      host(k) = values[k];
    }
    Kokkos::deep_copy(exec, result, host);
    exec.fence("mesh elements");
    return result;
  }

  size_t number_of_elements_ = 0;
  std::vector<Mesh<3>> meshes_{};
  std::vector<size_t> first_element_{};
  std::vector<size_t> element_count_{};
  std::vector<size_t> segment_offset_{};
  size_t points_ = 0;
  size_t element_points_ = 0;
  size_t stride_ = 0;
  std::vector<size_t> face_first_{};
  size_t face_points_ = 0;
  size_t face_stride_ = 0;
  Kokkos::View<uint32_t*> element_mesh_{};
  Kokkos::View<size_t*> element_offset_{};
  Kokkos::View<size_t*> face_volume_point_{};
};

// The partial derivatives of the elements `first_element` on (one team per
// source component and element) with each element's mesh from the table:
// the same work of a team as `DevicePartialDerivatives` (see
// `partial_derivatives_of_source`), with the data in the arena. With
// `shared_stages`, each team first copies its mesh's stages into shared
// memory.
struct VariableDerivatives {
  Kokkos::View<const MeshStages*> meshes;
  Kokkos::View<const double*> data;
  Kokkos::View<const uint32_t*> element_mesh;
  Kokkos::View<const size_t*> element_offset;
  Kokkos::View<const int**> results_of_source;
  Kokkos::Array<size_t, 9> jacobian_components;
  ConstUnmanaged1D u;
  ConstUnmanaged1D inverse_jacobian;
  Unmanaged1D derivatives;
  size_t stride = 0;
  size_t number_of_sources = 0;
  size_t first_element = 0;
  int level = 0;
  bool shared_stages = false;

  KOKKOS_FUNCTION void operator()(const DerivativeMember& team) const {
    const auto league_rank = static_cast<size_t>(team.league_rank());
    const size_t source = league_rank % number_of_sources;
    const size_t e = first_element + league_rank / number_of_sources;
    const size_t offset = element_offset(e);
    const MeshStages* stages = &meshes(element_mesh(e));
    if (shared_stages) {
      auto* const copy = static_cast<MeshStages*>(
          team.team_scratch(0).get_shmem(sizeof(MeshStages)));
      Kokkos::single(Kokkos::PerTeam(team), [&]() { *copy = *stages; });
      team.team_barrier();
      stages = copy;
    }
    PartialDerivativesKokkos_detail::partial_derivatives_of_source(
        team, *stages, data, level, source, results_of_source,
        jacobian_components,
        [&](const uint32_t p) { return u(source * stride + offset + p); },
        [&](const uint32_t p, const size_t component) {
          return inverse_jacobian(component * stride + offset + p);
        },
        [&](const uint32_t p, const size_t c, const double value) {
          derivatives(c * stride + offset + p) = value;
        });
  }
};

// Copies the face points `first` on of all components from the volume, each
// thread one face point (as the gathers of the patches, through a table)
struct FaceSlice {
  ConstUnmanaged1D u;
  Unmanaged1D faces;
  Kokkos::View<const size_t*> face_volume_point;
  size_t stride = 0;
  size_t face_stride = 0;
  size_t components = 0;
  size_t first = 0;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t point = face_volume_point(first + k);
    for (size_t c = 0; c < components; ++c) {
      faces(c * face_stride + first + k) = u(c * stride + point);
    }
  }
};

// The largest difference between the element points of two arenas of the
// `elements` (NaN counts as infinitely different)
double max_difference(const Exec& exec, const MeshElements& elements,
                      const size_t components, const Kokkos::View<double*>& a,
                      const Kokkos::View<double*>& b) {
  double result = 0.0;
  for (size_t m = 0; m < elements.number_of_meshes(); ++m) {
    const ConstStrided3D segment_a = elements.segment(a, m, components);
    const ConstStrided3D segment_b = elements.segment(b, m, components);
    double difference = 0.0;
    Kokkos::parallel_reduce(
        "patch execution mesh difference",
        Policy(exec, 0,
               segment_a.extent(0) * segment_a.extent(1) * segment_a.extent(2)),
        MaxDifference3D{.a = segment_a, .b = segment_b},
        Kokkos::Max<double>(difference));
    result = std::max(result, difference);
  }
  return result;
}

// The derivative kernels of a mix: `per_mesh(exec, m)` launches the
// production `DevicePartialDerivatives` of mesh `m` on its segment, and
// `variable(exec, first_mesh, end_mesh, shared_stages)` one launch over the
// elements of those meshes with the table of meshes
class MixDerivatives {
 public:
  MixDerivatives(const Exec& exec, const MeshElements& elements,
                 const size_t sources)
      : elements_(&elements), sources_(sources) {
    std::vector<std::array<size_t, 2>> components{};
    for (size_t source = 0; source < sources; ++source) {
      for (size_t d = 0; d < 3; ++d) {
        components.push_back({d, source});
      }
    }
    const size_t stride = elements.stride();
    u_ = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "mix u"),
        stride * sources};
    inverse_jacobian_ = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "mix inverse jacobian"),
        stride * 9};
    derivatives_ = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "mix derivatives"),
        stride * 3 * sources};
    Kokkos::parallel_for(
        "patch execution mix fill", Policy(exec, 0, u_.extent(0)),
        FillHashed{.values = Unmanaged1D{u_.data(), u_.extent(0)},
                   .offset = 0.0,
                   .scale = 1.0});
    // Inverse Jacobians in [0.5, 1.5)
    Kokkos::parallel_for(
        "patch execution mix fill",
        Policy(exec, 0, inverse_jacobian_.extent(0)),
        FillHashed{.values = Unmanaged1D{inverse_jacobian_.data(),
                                         inverse_jacobian_.extent(0)},
                   .offset = 1.0,
                   .scale = 0.5});
    // The production derivatives of each mesh, and the table of all meshes'
    // stages with their matrices in one array
    std::vector<MeshStages> host_stages{};
    std::vector<double> data{};
    buffer_points_.clear();
    for (size_t m = 0; m < elements.number_of_meshes(); ++m) {
      per_mesh_.emplace_back(elements.mesh(m), components);
      const DeviceLogicalDerivatives logical{elements.mesh(m)};
      MeshStages stages = static_cast<const MeshStages&>(logical.stages());
      const auto base = static_cast<uint32_t>(data.size());
      const auto host_data = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, logical.stages().data);
      for (size_t k = 0; k < host_data.extent(0); ++k) {
        data.push_back(host_data(k));
      }
      const uint32_t number_of_stages = stages.number_of_stages[0] +
                                        stages.number_of_stages[1] +
                                        stages.number_of_stages[2];
      for (uint32_t s = 0; s < number_of_stages; ++s) {
        stages.stages[s].matrix_offset += base;
        if (stages.stages[s].scale_offset >= 0) {
          stages.stages[s].scale_offset += static_cast<int32_t>(base);
        }
      }
      buffer_points_.push_back(stages.buffer_points);
      host_stages.push_back(stages);
    }
    const Kokkos::View<MeshStages*> meshes{
        Kokkos::view_alloc(exec, "mix stages"), host_stages.size()};
    const auto host_meshes = Kokkos::create_mirror_view(meshes);
    for (size_t m = 0; m < host_stages.size(); ++m) {
      host_meshes(m) = host_stages[m];
    }
    Kokkos::deep_copy(exec, meshes, host_meshes);
    meshes_ = meshes;
    const Kokkos::View<double*> device_data{
        Kokkos::view_alloc(exec, "mix stage data"), data.size()};
    const auto host_device_data = Kokkos::create_mirror_view(device_data);
    for (size_t k = 0; k < data.size(); ++k) {
      host_device_data(k) = data[k];
    }
    Kokkos::deep_copy(exec, device_data, host_device_data);
    data_ = device_data;
    // As the production derivatives' table
    const Kokkos::View<int**> results{"mix results of source", sources, 3};
    const auto host_results = Kokkos::create_mirror_view(results);
    for (size_t c = 0; c < components.size(); ++c) {
      host_results(components[c][1], components[c][0]) = static_cast<int>(c);
    }
    Kokkos::deep_copy(exec, results, host_results);
    results_of_source_ = results;
    exec.fence("mix derivatives");
  }

  size_t sources() const { return sources_; }
  const Kokkos::View<double*>& derivative_view() const { return derivatives_; }

  void per_mesh(const Exec& exec, const size_t m) {
    per_mesh_[m].apply(exec, elements_->segment(derivatives_, m, 3 * sources_),
                       elements_->segment(u_, m, sources_),
                       elements_->segment(inverse_jacobian_, m, 9));
  }

  // With the `element_mesh` table (default: the elements')
  void variable(const Exec& exec, const size_t first_mesh,
                const size_t end_mesh, const bool shared_stages,
                const std::optional<Kokkos::View<uint32_t*>>& element_mesh =
                    std::nullopt) const {
    const size_t first_element = elements_->first_element(first_mesh);
    const size_t end_element = end_mesh == elements_->number_of_meshes()
                                   ? elements_->number_of_elements()
                                   : elements_->first_element(end_mesh);
    uint32_t buffer_points = 0;
    for (size_t m = first_mesh; m < end_mesh; ++m) {
      buffer_points = std::max(buffer_points, buffer_points_[m]);
    }
    const auto [policy, level] = PartialDerivativesKokkos_detail::team_policy(
        exec, sources_ * (end_element - first_element), buffer_points,
        DerivativeScratch::Automatic,
        PartialDerivativesKokkos_detail::partial_derivatives_buffers,
        shared_stages ? sizeof(MeshStages) + 64 : 0);
    const size_t stride = elements_->stride();
    Kokkos::parallel_for(
        "patch execution variable derivatives", policy,
        VariableDerivatives{
            .meshes = meshes_,
            .data = data_,
            .element_mesh = element_mesh.value_or(elements_->element_mesh()),
            .element_offset = elements_->element_offset(),
            .results_of_source = results_of_source_,
            .jacobian_components =
                PartialDerivativesKokkos_detail::inverse_jacobian_components(),
            .u = ConstUnmanaged1D{u_.data(), u_.extent(0)},
            .inverse_jacobian = ConstUnmanaged1D{inverse_jacobian_.data(),
                                                 inverse_jacobian_.extent(0)},
            .derivatives =
                Unmanaged1D{derivatives_.data(), derivatives_.extent(0)},
            .stride = stride,
            .number_of_sources = sources_,
            .first_element = first_element,
            .level = level,
            .shared_stages = shared_stages});
  }

  // The bytes the kernel must move at least: the sources and the inverse
  // Jacobian read, the derivatives written
  double bytes() const {
    return static_cast<double>((4 * sources_ + 9) *
                               elements_->element_points() * sizeof(double));
  }

 private:
  const MeshElements* elements_;
  size_t sources_;
  Kokkos::View<double*> u_{};
  Kokkos::View<double*> inverse_jacobian_{};
  Kokkos::View<double*> derivatives_{};
  std::vector<DevicePartialDerivatives> per_mesh_{};
  std::vector<uint32_t> buffer_points_{};
  Kokkos::View<const MeshStages*> meshes_{};
  Kokkos::View<const double*> data_{};
  Kokkos::View<const int**> results_of_source_{};
};

// The bins of meshes (sorted by points) whose number of points rounds up to
// the same power of two: the first mesh of each bin, and the number of meshes
std::vector<size_t> mesh_bins(const MeshElements& elements) {
  std::vector<size_t> result{};
  size_t previous_bin = 0;
  for (size_t m = 0; m < elements.number_of_meshes(); ++m) {
    const size_t bin = std::bit_ceil(elements.mesh(m).number_of_grid_points());
    if (m == 0 or bin != previous_bin) {
      result.push_back(m);
    }
    previous_bin = bin;
  }
  result.push_back(elements.number_of_meshes());
  return result;
}

void meshes_experiment(const gsl::not_null<Recorder*> recorder,
                       const Settings& settings,
                       const gsl::not_null<Streams*> streams,
                       const Exec& exec) {
  for (const size_t number_of_elements : settings.mix_elements) {
    for (const auto& mix : mesh_mixes(settings, number_of_elements)) {
      if (not settings.case_selected(mix.name)) {
        continue;
      }
      const MeshElements elements{exec, mix};
      const size_t meshes = elements.number_of_meshes();
      const auto& instances =
          streams->instances(std::min(settings.mix_streams, meshes));
      LaunchThreads& threads = streams->threads(std::min(meshes, size_t{64}));
      const std::vector<size_t> bins = mesh_bins(elements);
      const auto timed = [](const auto& run) {
        return [run]() {
          const auto start = std::chrono::steady_clock::now();
          run();
          return milliseconds_since(start);
        };
      };
      const auto case_name =
          mix.name + "_E" + std::to_string(number_of_elements);
      // The meshes of the mix, for the summary's estimate of its time
      std::stringstream histogram{};
      for (size_t m = 0; m < meshes; ++m) {
        const auto& extents = elements.mesh(m).extents();
        histogram << ' ' << extents[0] << 'x' << extents[1] << 'x' << extents[2]
                  << ':' << elements.element_count(m);
      }
      Parallel::printf("meshes %s:%s\n", case_name, histogram.str());

      // The per-mesh variants of a kernel `per_mesh(exec, m)`, which keep
      // copies of it (it is often a temporary)
      const auto per_mesh_variants =
          [&](const std::function<void(const Exec&, size_t)> per_mesh) {
            std::vector<Variant> variants{};
            variants.push_back(
                {"per_mesh_seq", timed([per_mesh, &exec, meshes]() {
                   for (size_t m = 0; m < meshes; ++m) {
                     per_mesh(exec, m);
                   }
                 })});
            variants.push_back(
                {"per_mesh_streams", timed([per_mesh, &instances, meshes]() {
                   for (size_t m = 0; m < meshes; ++m) {
                     per_mesh(instances[m % instances.size()], m);
                   }
                   fence_all(instances);
                 })});
            variants.push_back(
                {"per_mesh_threads", [per_mesh, &threads, meshes]() {
                   return threads.run(
                       [&per_mesh, &threads, meshes](const size_t t,
                                                     const Exec& instance) {
                         for (size_t m = t; m < meshes; m += threads.size()) {
                           per_mesh(instance, m);
                         }
                       });
                 }});
            return variants;
          };
      // Checks (on the elements' points) each variant against the first,
      // with the results set to NaN before each run
      const auto differences_of = [&](const std::vector<Variant>& variants,
                                      const Kokkos::View<double*>& results_view,
                                      const Kokkos::View<double*>& reference,
                                      const size_t components) {
        std::vector<double> differences(variants.size(), 0.0);
        if (not settings.check) {
          return differences;
        }
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (size_t v = 0; v < variants.size(); ++v) {
          Kokkos::deep_copy(exec, results_view, nan);
          Kokkos::fence("patch execution check");
          variants[v].run();
          Kokkos::fence("patch execution check");
          if (v == 0) {
            Kokkos::deep_copy(exec, reference, results_view);
          }
          differences[v] = max_difference(exec, elements, components,
                                          results_view, reference);
        }
        exec.fence("patch execution check");
        return differences;
      };
      // The first variant (the reference) and the selected ones
      const auto keep_selected = [&settings](std::vector<Variant>* variants) {
        const std::string reference = variants->front().name;
        std::erase_if(*variants,
                      [&settings, &reference](const Variant& variant) {
                        return variant.name != reference and
                               not settings.variant_selected(variant.name);
                      });
      };

      if (settings.kernel_selected("partial_derivatives")) {
        MixDerivatives derivatives{exec, elements, settings.mix_components};
        // The production kernel once per mesh (the reference of the check),
        // then the benchmark's kernel (the same work of a team) launched per
        // mesh or once
        std::vector<Variant> variants{};
        variants.push_back(
            {"production_seq", timed([&derivatives, &exec, meshes]() {
               for (size_t m = 0; m < meshes; ++m) {
                 derivatives.per_mesh(exec, m);
               }
             })});
        for (auto& variant : per_mesh_variants(
                 [&derivatives](const Exec& local_exec, const size_t m) {
                   derivatives.variable(local_exec, m, m + 1, false);
                 })) {
          variants.push_back(std::move(variant));
        }
        variants.push_back({"variable", timed([&derivatives, &exec, meshes]() {
                              derivatives.variable(exec, 0, meshes, false);
                            })});
        variants.push_back(
            {"variable_shared", timed([&derivatives, &exec, meshes]() {
               derivatives.variable(exec, 0, meshes, true);
             })});
        variants.push_back({"binned", timed([&derivatives, &exec, &bins]() {
                              for (size_t b = 0; b + 1 < bins.size(); ++b) {
                                derivatives.variable(exec, bins[b], bins[b + 1],
                                                     false);
                              }
                            })});
        variants.push_back(
            {"variable_null", timed([&derivatives, &exec, meshes]() {
               derivatives.variable(exec, 0, meshes, false);
             })});
        keep_selected(&variants);
        const size_t components = 3 * derivatives.sources();
        const Kokkos::View<double*> reference{
            Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                               "mix reference"),
            derivatives.derivative_view().extent(0)};
        const auto differences = differences_of(
            variants, derivatives.derivative_view(), reference, components);
        if (settings.check and meshes > 1) {
          // The check notices an element with the wrong mesh: the last
          // element (of the largest mesh) gets the first (smallest) mesh
          const Kokkos::View<uint32_t*> mutated{
              Kokkos::view_alloc(exec, "mix mutated meshes"),
              elements.number_of_elements()};
          Kokkos::deep_copy(exec, mutated, elements.element_mesh());
          Kokkos::deep_copy(
              exec, Kokkos::subview(mutated, elements.number_of_elements() - 1),
              uint32_t{0});
          Kokkos::deep_copy(exec, derivatives.derivative_view(),
                            std::numeric_limits<double>::quiet_NaN());
          derivatives.variable(exec, 0, meshes, false, mutated);
          exec.fence("patch execution mutation");
          CAPTURE(case_name);
          CHECK(max_difference(exec, elements, components,
                               derivatives.derivative_view(), reference) > 0.0);
        }
        recorder->time({.experiment = "meshes",
                        .kernel = "partial_derivatives",
                        .case_name = case_name,
                        .segments = meshes,
                        .points = elements.element_points(),
                        .streams = instances.size(),
                        .bytes = derivatives.bytes()},
                       variants, differences);
      }

      if (settings.kernel_selected("face_slice")) {
        const size_t components = settings.mix_components;
        const Kokkos::View<double*> u{
            Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "mix u"),
            elements.stride() * components};
        Kokkos::parallel_for(
            "patch execution mix fill", Policy(exec, 0, u.extent(0)),
            FillHashed{.values = Unmanaged1D{u.data(), u.extent(0)},
                       .offset = 0.0,
                       .scale = 1.0});
        const Kokkos::View<double*> faces{
            Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "mix faces"),
            elements.face_stride() * components};
        const auto slice = [&elements, &u, &faces, components](
                               const Exec& local_exec, const size_t first_mesh,
                               const size_t end_mesh) {
          const size_t first = elements.face_first(first_mesh);
          Kokkos::parallel_for(
              "patch execution face slice",
              Policy(local_exec, 0, elements.face_first(end_mesh) - first),
              FaceSlice{.u = ConstUnmanaged1D{u.data(), u.extent(0)},
                        .faces = Unmanaged1D{faces.data(), faces.extent(0)},
                        .face_volume_point = elements.face_volume_point(),
                        .stride = elements.stride(),
                        .face_stride = elements.face_stride(),
                        .components = components,
                        .first = first});
        };
        auto variants =
            per_mesh_variants([&slice](const Exec& local_exec, const size_t m) {
              slice(local_exec, m, m + 1);
            });
        variants.push_back({"variable", timed([&slice, &exec, meshes]() {
                              slice(exec, 0, meshes);
                            })});
        variants.push_back({"variable_null", timed([&slice, &exec, meshes]() {
                              slice(exec, 0, meshes);
                            })});
        keep_selected(&variants);
        // The faces are compared as one segment of all face points
        std::vector<double> differences(variants.size(), 0.0);
        if (settings.check) {
          const Kokkos::View<double*> reference{
              Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                 "mix face reference"),
              faces.extent(0)};
          const Kokkos::LayoutStride layout(elements.face_points(), 1,
                                            components, elements.face_stride());
          for (size_t v = 0; v < variants.size(); ++v) {
            Kokkos::deep_copy(exec, faces,
                              std::numeric_limits<double>::quiet_NaN());
            Kokkos::fence("patch execution check");
            variants[v].run();
            Kokkos::fence("patch execution check");
            if (v == 0) {
              Kokkos::deep_copy(exec, reference, faces);
            }
            differences[v] =
                max_difference(exec, ConstStrided2D{faces.data(), layout},
                               ConstStrided2D{reference.data(), layout});
          }
          exec.fence("patch execution check");
        }
        recorder->time({.experiment = "meshes",
                        .kernel = "face_slice",
                        .case_name = case_name,
                        .segments = meshes,
                        .points = elements.element_points(),
                        .streams = instances.size(),
                        .bytes = static_cast<double>(
                            (2 * components * sizeof(double) + sizeof(size_t)) *
                            elements.face_points())},
                       variants, differences);
      }
    }
  }
}
void run_experiments(const Settings& settings) {
  // NaNs and overflow in the synthetic data don't matter for the timing
  const ScopedFpeState disable_fpes{false};
  const Exec exec{};
  Recorder recorder{settings};
  Streams streams{};
  MAKE_GENERATOR(generator);
  for (size_t pass = 0; pass < settings.passes; ++pass) {
    recorder.set_pass(pass);
    if (settings.runs("launch")) {
      launch_experiment(make_not_null(&recorder), settings,
                        make_not_null(&streams), exec,
                        make_not_null(&generator));
    }
    if (settings.runs("graphs")) {
      graphs_experiment(make_not_null(&recorder), settings,
                        make_not_null(&streams), exec,
                        make_not_null(&generator));
    }
    if (settings.runs("exchange")) {
      exchange_experiment(make_not_null(&recorder), settings,
                          make_not_null(&streams), exec);
    }
    if (settings.runs("meshes")) {
      meshes_experiment(make_not_null(&recorder), settings,
                        make_not_null(&streams), exec);
    }
  }
}
}  // namespace

// [[TimeOut, 30]]
SPECTRE_TEST_CASE("Unit.Evolution.Patches.PatchExecution.Kokkos",
                  "[Unit][Evolution][Kokkos]") {
  const auto settings = benchmark_settings();
  run_experiments(settings.benchmark ? settings : check_settings());
}
