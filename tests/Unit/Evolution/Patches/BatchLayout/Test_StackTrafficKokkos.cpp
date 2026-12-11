// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Evolution/Patches/BatchLayout/StackTrafficKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.tpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

// Benchmarks of kernels with and without local memory (stack) traffic, each
// as the "old" and "new" variant of the same computation in one executable:
// - "compute_fluxes" and "conservative_from_primitive": the ValenciaDivClean
//   pointwise functions through `apply_pointwise_on_device`'s functor, old
//   calling their explicit instantiations (StackTrafficOutOfLine.cpp, which
//   doesn't include the .tpp files; every tensor goes through the stack), new
//   inlining them (this file includes the .tpp files);
// - "apply_first" and "apply_last": `DeviceApplyMatrices`' kernel applying a
//   matrix in the first or last dimension, old reading the grid point index
//   from an array with the dimension known only at run time (local memory),
//   new selecting it;
// - "mesh_velocity_fluxes": the moving-mesh term of the GhValenciaDivClean
//   volume fluxes, old reading the mesh velocity from an array with a run-time
//   index, new selecting it.
// The ctest run checks on tiny batches that old and new agree (to roundoff:
// inlining can change which operations are fused). The benchmarks run if
// `SPECTRE_STACK_TRAFFIC_BENCHMARK` is set; `SPECTRE_STACK_TRAFFIC_KERNELS`,
// `..._POINTS_PER_ELEMENT` and `..._VARIANTS` (comma separated) restrict
// them, `..._REPEATS` (default 21), `..._WARMUPS` (default 3), `..._PASSES`
// (default 3) and `..._OUTPUT` (default stack_traffic.csv) set the timing and
// the CSV file. The timed runs of old and new alternate.
namespace {
namespace vdc = grmhd::ValenciaDivClean;

// The inlined variants: wrappers with their own names, as in
// StackTrafficOutOfLine.cpp
template <typename Function>
struct Inline {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  template <typename... Args>
  KOKKOS_FUNCTION static void apply(Args&&... args) {
    Function::apply(std::forward<Args>(args)...);
  }
};

template <typename Function, typename Results, typename Arguments>
void apply_inline(const Kokkos::DefaultExecutionSpace& exec, Results& results,
                  const Arguments& arguments) {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  [&]<typename... ResultTags, typename... ArgumentTags>(
      tmpl::list<ResultTags...> /*meta*/,
      tmpl::list<ArgumentTags...> /*meta*/) {
    ApplyPointwiseOnDevice_detail::apply_on_batch<Inline<Function>>(
        exec,
        tuples::TaggedTuple<::Tags::BatchView<ResultTags>...>{
            get<::Tags::BatchView<ResultTags>>(results)...},
        results.number_of_grid_points(), results.number_of_elements(),
        argument_tags{},
        make_device_arguments<ArgumentTags...>(
            exec, get<::Tags::BatchView<ArgumentTags>>(arguments)...));
  }(return_tags{}, argument_tags{});
}

using Storage = Kokkos::View<double***, Kokkos::LayoutLeft>;
using StridedView = Kokkos::View<double***, Kokkos::LayoutStride>;
using ConstStridedView = Kokkos::View<const double***, Kokkos::LayoutStride>;

// Values in [0.1, 1] that differ between points, components and elements
struct Fill {
  Storage view;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = view.extent(0);
    const size_t components = view.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t e = k / (points * components);
    view(i, c, e) =
        0.1 + 0.009 * static_cast<double>((7 * i + 13 * c + 3 * e) % 101);
  }
};

void fill(const Kokkos::DefaultExecutionSpace& exec, const Storage& view) {
  Kokkos::parallel_for(
      "stack traffic fill",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, view.size()),
      Fill{view});
}

// The largest difference relative to the largest value
double relative_difference(const Kokkos::DefaultExecutionSpace& exec,
                           const Storage& a, const Storage& b) {
  double difference = 0.0;
  double largest = 0.0;
  Kokkos::parallel_reduce(
      "stack traffic difference",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, a.size()),
      KOKKOS_LAMBDA(const size_t k, double& local) {
        const double value = Kokkos::abs(a.data()[k] - b.data()[k]);
        // NaN counts as a difference
        local = value == value ? Kokkos::max(local, value)
                               : Kokkos::Experimental::infinity_v<double>;
      },
      Kokkos::Max<double>(difference));
  Kokkos::parallel_reduce(
      "stack traffic largest",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, a.size()),
      KOKKOS_LAMBDA(const size_t k, double& local) {
        local = Kokkos::max(local, Kokkos::abs(a.data()[k]));
      },
      Kokkos::Max<double>(largest));
  return largest > 0.0 ? difference / largest : difference;
}

// `DeviceApplyMatrices`' kernel applying `matrices` in `dimension`, with the
// grid point index in an array (`Select` false, as before) or selected
template <bool Select>
struct ApplyInDimension {
  StridedView destination;
  ConstStridedView source;
  Kokkos::View<double***, Kokkos::LayoutRight> matrices;
  Kokkos::View<size_t*> source_components;
  Kokkos::View<double*> scale;
  size_t dimension;
  size_t mode_dimension;
  size_t scale_dimension;
  size_t number_of_points;
  size_t number_of_components;
  size_t extent_0;
  size_t extent_1;
  size_t source_extent_0;
  size_t source_extent_1;
  size_t source_stride;
  size_t columns;
  bool select_components;
  bool one_matrix;
  bool scaled;

  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t point = k % number_of_points;
    const size_t component = (k / number_of_points) % number_of_components;
    const size_t element = k / (number_of_points * number_of_components);
    const size_t index_0 = point % extent_0;
    const size_t index_1 = (point / extent_0) % extent_1;
    const size_t index_2 = point / (extent_0 * extent_1);
    if constexpr (Select) {
      const auto index = [index_0, index_1, index_2](const size_t d) {
        return d == 0 ? index_0 : (d == 1 ? index_1 : index_2);
      };
      store(point, component, element, index_0, index_1, index_2,
            index(dimension), one_matrix ? 0 : index(mode_dimension),
            [&index, this]() { return index(scale_dimension); });
    } else {
      const Kokkos::Array<size_t, 3> index{index_0, index_1, index_2};
      store(point, component, element, index_0, index_1, index_2,
            index[dimension], one_matrix ? 0 : index[mode_dimension],
            [&index, this]() { return index[scale_dimension]; });
    }
  }

  template <typename ScaleIndex>
  KOKKOS_FUNCTION void store(const size_t point, const size_t component,
                             const size_t element, const size_t index_0,
                             const size_t index_1, const size_t index_2,
                             const size_t row, const size_t matrix,
                             const ScaleIndex& scale_index) const {
    const size_t first_source_point =
        (dimension == 0 ? 0 : index_0) +
        source_extent_0 * ((dimension == 1 ? 0 : index_1) +
                           source_extent_1 * (dimension == 2 ? 0 : index_2));
    const size_t source_component =
        select_components ? source_components(component) : component;
    double result = 0.0;
    for (size_t column = 0; column < columns; ++column) {
      result += matrices(matrix, row, column) *
                source(first_source_point + column * source_stride,
                       source_component, element);
    }
    if (scaled) {
      result *= scale(scale_index());
    }
    destination(point, component, element) = result;
  }
};

// The kernel applying the one `matrices` in the first or `last` dimension of
// cubes, as `DeviceApplyMatrices` does
template <bool Select>
ApplyInDimension<Select> make_apply(
    const Storage& destination, const Storage& source,
    const Kokkos::View<double***, Kokkos::LayoutRight>& matrices,
    const bool last) {
  const size_t extent = matrices.extent(2);
  ApplyInDimension<Select> result{};
  result.destination = destination;
  result.source = source;
  result.matrices = matrices;
  result.dimension = last ? 2 : 0;
  result.mode_dimension = 0;
  result.scale_dimension = 0;
  result.number_of_points = destination.extent(0);
  result.number_of_components = destination.extent(1);
  result.extent_0 = extent;
  result.extent_1 = extent;
  result.source_extent_0 = extent;
  result.source_extent_1 = extent;
  result.source_stride = last ? extent * extent : 1;
  result.columns = extent;
  result.select_components = false;
  result.one_matrix = true;
  result.scaled = false;
  return result;
}

// The moving-mesh term of the GhValenciaDivClean volume fluxes, with the mesh
// velocity in an array (`Select` false, as before) or selected
template <bool Select>
struct MeshVelocityFluxes {
  Storage fluxes;
  Storage evolved;
  Storage mesh_velocity;
  Kokkos::View<size_t**> components;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = fluxes.extent(0);
    const size_t i = k % points;
    const size_t e = k / points;
    if constexpr (Select) {
      const double velocity_x = mesh_velocity(i, 0, e);
      const double velocity_y = mesh_velocity(i, 1, e);
      const double velocity_z = mesh_velocity(i, 2, e);
      for (size_t c = 0; c < components.extent(0); ++c) {
        const size_t d = components(c, 1);
        const double velocity =
            d == 0 ? velocity_x : (d == 1 ? velocity_y : velocity_z);
        fluxes(i, c, e) -= evolved(i, components(c, 0), e) * velocity;
      }
    } else {
      const Kokkos::Array<double, 3> velocity{mesh_velocity(i, 0, e),
                                              mesh_velocity(i, 1, e),
                                              mesh_velocity(i, 2, e)};
      for (size_t c = 0; c < components.extent(0); ++c) {
        fluxes(i, c, e) -=
            evolved(i, components(c, 0), e) * velocity[components(c, 1)];
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Settings and timing

std::optional<std::string> environment(const std::string& name) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value =
      std::getenv(("SPECTRE_STACK_TRAFFIC_" + name).c_str());
  if (value == nullptr) {
    return std::nullopt;
  }
  return std::string{value};
}

bool listed(const std::string& name, const std::string& value) {
  const auto list = environment(name);
  if (not list.has_value()) {
    return true;
  }
  return ("," + *list + ",").find("," + value + ",") != std::string::npos;
}

struct Settings {
  bool benchmark = false;
  size_t repeats = 1;
  size_t passes = 1;
  size_t warmups = 0;
  size_t total_points = 128;
  std::vector<size_t> pointwise_sizes{8, 27};
  std::vector<size_t> cube_extents{3};
  std::string output{};
};

Settings make_settings() {
  Settings settings{};
  if (not environment("BENCHMARK").has_value()) {
    return settings;
  }
  const auto number = [](const std::string& name, const size_t fallback) {
    const auto value = environment(name);
    return value.has_value() ? static_cast<size_t>(std::stod(*value))
                             : fallback;
  };
  settings.benchmark = true;
  settings.repeats = number("REPEATS", 21);
  settings.passes = number("PASSES", 3);
  settings.warmups = number("WARMUPS", 3);
  settings.total_points = number("POINTS", size_t{1} << 21);
  settings.pointwise_sizes = {49, 216, 343, 1331, 2197};
  settings.cube_extents = {6, 7, 8};
  settings.output = environment("OUTPUT").value_or("stack_traffic.csv");
  return settings;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  return n % 2 == 1 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

class Recorder {
 public:
  explicit Recorder(const Settings& settings) : settings_(&settings) {
    if (not settings.output.empty()) {
      file_.open(settings.output, std::ios::app);
      file_ << "pass,kernel,points_per_element,elements,components,variant,"
               "median_ms,minimum_ms,relative_difference\n";
    }
  }
  void set_pass(const size_t pass) { pass_ = pass; }

  // Checks that `old_run` and `new_run` agree (their results compared by
  // `difference` after one run of each) and times them, alternating
  void time(const Kokkos::DefaultExecutionSpace& exec,
            const std::string& kernel, const size_t points,
            const size_t elements, const size_t components,
            const std::function<void()>& old_run,
            const std::function<void()>& new_run,
            const std::function<double()>& difference) {
    old_run();
    new_run();
    const double relative = difference();
    CAPTURE(kernel);
    CAPTURE(points);
    CHECK(relative <= 1.0e-12);
    const std::array<std::pair<std::string, const std::function<void()>*>, 2>
        variants{{{"old", &old_run}, {"new", &new_run}}};
    std::array<std::vector<double>, 2> times{};
    for (size_t w = 0; w < settings_->warmups; ++w) {
      old_run();
      new_run();
    }
    exec.fence();
    for (size_t r = 0; r < settings_->repeats; ++r) {
      for (size_t j = 0; j < 2; ++j) {
        const size_t v = (r + j) % 2;
        if (not listed("VARIANTS", variants[v].first)) {
          continue;
        }
        const auto start = std::chrono::steady_clock::now();
        (*variants[v].second)();
        exec.fence();
        const auto stop = std::chrono::steady_clock::now();
        times[v].push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
      }
    }
    if (not file_.is_open()) {
      return;
    }
    for (size_t v = 0; v < 2; ++v) {
      if (times[v].empty()) {
        continue;
      }
      file_ << pass_ << ',' << kernel << ',' << points << ',' << elements << ','
            << components << ',' << variants[v].first << ',' << median(times[v])
            << ',' << *std::min_element(times[v].begin(), times[v].end()) << ','
            << relative << '\n';
    }
    file_.flush();
  }

 private:
  const Settings* settings_;
  std::ofstream file_{};
  size_t pass_ = 0;
};

bool selected(const std::string& kernel, const size_t points) {
  return listed("KERNELS", kernel) and
         listed("POINTS_PER_ELEMENT", std::to_string(points));
}

// ---------------------------------------------------------------------------
// Experiments

template <typename Function, typename Results, typename Arguments,
          typename OutOfLine>
void pointwise(const gsl::not_null<Recorder*> recorder,
               const Settings& settings,
               const Kokkos::DefaultExecutionSpace& exec,
               const std::string& kernel, const OutOfLine& out_of_line) {
  for (const size_t points : settings.pointwise_sizes) {
    if (not selected(kernel, points)) {
      continue;
    }
    const size_t elements = std::max(size_t{1}, settings.total_points / points);
    Arguments arguments{exec, points, elements};
    fill(exec, arguments.view());
    Results old_results{exec, points, elements};
    Results new_results{exec, points, elements};
    recorder->time(
        exec, kernel, points, elements,
        Arguments::number_of_independent_components,
        [&]() { out_of_line(exec, old_results, arguments); },
        [&]() { apply_inline<Function>(exec, new_results, arguments); },
        [&]() {
          return relative_difference(exec, old_results.view(),
                                     new_results.view());
        });
  }
}

void apply_in_dimension(const gsl::not_null<Recorder*> recorder,
                        const Settings& settings,
                        const Kokkos::DefaultExecutionSpace& exec) {
  constexpr size_t components = 50;
  for (const size_t extent : settings.cube_extents) {
    const size_t points = extent * extent * extent;
    for (const bool last : {false, true}) {
      const std::string kernel = last ? "apply_last" : "apply_first";
      if (not selected(kernel, points)) {
        continue;
      }
      const size_t elements =
          std::max(size_t{1}, settings.total_points / points);
      const Storage source{"stack traffic source", points, components,
                           elements};
      const Storage old_result{"stack traffic old", points, components,
                               elements};
      const Storage new_result{"stack traffic new", points, components,
                               elements};
      fill(exec, source);
      const Kokkos::View<double***, Kokkos::LayoutRight> matrices{
          "stack traffic matrices", 1, extent, extent};
      Kokkos::parallel_for(
          "stack traffic matrix",
          Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0,
                                                         extent * extent),
          KOKKOS_LAMBDA(const size_t k) {
            matrices(0, k / extent, k % extent) =
                0.1 * static_cast<double>((k * 7) % 13) - 0.6;
          });
      const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
          exec, 0, points * components * elements);
      recorder->time(
          exec, kernel, points, elements, components,
          [&]() {
            Kokkos::parallel_for(
                "stack traffic apply old", policy,
                make_apply<false>(old_result, source, matrices, last));
          },
          [&]() {
            Kokkos::parallel_for(
                "stack traffic apply new", policy,
                make_apply<true>(new_result, source, matrices, last));
          },
          [&]() { return relative_difference(exec, old_result, new_result); });
    }
  }
}

void mesh_velocity_fluxes(const gsl::not_null<Recorder*> recorder,
                          const Settings& settings,
                          const Kokkos::DefaultExecutionSpace& exec) {
  const std::string kernel = "mesh_velocity_fluxes";
  // The 10 ValenciaDivClean variables and their fluxes in 3 dimensions
  constexpr size_t variables = 10;
  constexpr size_t fluxes = 3 * variables;
  const Kokkos::View<size_t**> components{"stack traffic components", fluxes,
                                          2};
  Kokkos::parallel_for(
      "stack traffic components",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, fluxes),
      KOKKOS_LAMBDA(const size_t c) {
        components(c, 0) = c / 3;
        components(c, 1) = c % 3;
      });
  for (const size_t points : settings.pointwise_sizes) {
    if (not selected(kernel, points)) {
      continue;
    }
    const size_t elements = std::max(size_t{1}, settings.total_points / points);
    const Storage evolved{"stack traffic evolved", points, variables, elements};
    const Storage mesh_velocity{"stack traffic mesh velocity", points, 3,
                                elements};
    const Storage old_fluxes{"stack traffic old", points, fluxes, elements};
    const Storage new_fluxes{"stack traffic new", points, fluxes, elements};
    fill(exec, evolved);
    fill(exec, mesh_velocity);
    fill(exec, old_fluxes);
    fill(exec, new_fluxes);
    const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
        exec, 0, points * elements);
    recorder->time(
        exec, kernel, points, elements, fluxes,
        [&]() {
          Kokkos::parallel_for(
              "stack traffic mesh velocity old", policy,
              MeshVelocityFluxes<false>{old_fluxes, evolved, mesh_velocity,
                                        components});
        },
        [&]() {
          Kokkos::parallel_for(
              "stack traffic mesh velocity new", policy,
              MeshVelocityFluxes<true>{new_fluxes, evolved, mesh_velocity,
                                       components});
        },
        [&]() { return relative_difference(exec, old_fluxes, new_fluxes); });
  }
}
}  // namespace

// [[TimeOut, 10]]
SPECTRE_TEST_CASE("Unit.Evolution.Patches.StackTraffic.Kokkos",
                  "[Unit][Evolution]") {
  // Overflow or NaNs in the synthetic data don't matter for the timing
  const ScopedFpeState disable_fpes{false};
  const auto settings = make_settings();
  const Kokkos::DefaultExecutionSpace exec{};
  Recorder recorder{settings};
  for (size_t pass = 0; pass < settings.passes; ++pass) {
    recorder.set_pass(pass);
    pointwise<vdc::ComputeFluxes, StackTraffic_detail::FluxResults,
              StackTraffic_detail::FluxArguments>(
        make_not_null(&recorder), settings, exec, "compute_fluxes",
        StackTraffic_detail::compute_fluxes_out_of_line);
    pointwise<vdc::ConservativeFromPrimitive,
              StackTraffic_detail::ConservativeResults,
              StackTraffic_detail::ConservativeArguments>(
        make_not_null(&recorder), settings, exec, "conservative_from_primitive",
        StackTraffic_detail::conservative_from_primitive_out_of_line);
    apply_in_dimension(make_not_null(&recorder), settings, exec);
    mesh_velocity_fluxes(make_not_null(&recorder), settings, exec);
  }
}
