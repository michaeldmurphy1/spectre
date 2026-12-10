// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

// Benchmarks of the layout of batches of elements on the device (a lab for
// the question whether `BatchedVariables` should be a flat `Variables`).
//
// The data of `components` tensor components of `elements` elements with
// `points` grid points each is indexed (point, component, element) in one of
// three layouts, which differ only in the strides:
// - element-major: as `BatchedVariables`, strides (1, points, points *
//   components), so the data of each element is contiguous;
// - flat: as a flat `Variables` of all points of all elements, strides (1,
//   points * elements, points), so each component is contiguous;
// - padded: element-major, but each (component, element) run of points starts
//   at a multiple of 16 doubles (128 bytes), which separates the effect of the
//   alignment of the runs from that of the stride between components.
// With one component, element-major and flat are the same layout, which
// measures the noise.
//
// All kernels take the same strided views in all layouts, so they run the
// same code, and every configuration checks that all layouts give bitwise the
// same results as element-major.
//
// The ctest run only checks this on tiny batches. The benchmarks run if the
// environment variable `SPECTRE_BATCH_LAYOUT_EXPERIMENTS` lists experiments
// (comma separated, "all" for all):
// - streaming: thread per grid point, looping over the components:
//   "sum_broadcast" (reads all, writes their sum into all) and "axpy" (y = 2 x
//   + y per component, as a time stepper update);
// - mdrange: "sum_broadcast" with round 55's 2D MDRange policy over (point,
//   element) instead of the 1D range of `apply_pointwise_on_device`;
// - reduction: "element_max", a team per element reduces over all points and
//   components (as the RDMP and TCI data);
// - faces: "face_lower_xi" and "face_upper_zeta", gather a face of every
//   element (strided and contiguous) into a face batch in the same layout;
// - derivatives: "logical_derivatives" (`DeviceLogicalDerivatives`, a team
//   per component and element) of Legendre Gauss-Lobatto meshes and
//   "partial_derivatives" (`DevicePartialDerivatives` of 50 components with
//   an inverse Jacobian);
// - pointwise: "gh_time_derivative" (`gh::TimeDerivativeOnDevice`, static
//   mesh; its internal cache stays element-major), "compute_fluxes" and
//   "conservative_from_primitive" (ValenciaDivClean, through
//   `apply_pointwise_on_device`'s functor).
// The streaming, mdrange, reduction, faces and logical_derivatives
// experiments sweep the number of components with a fixed amount of input
// data (`..._GIGABYTES`, default 1, much larger than the L2 cache), the others
// use `..._POINTS` (default 2^21) grid points in total.
//
// Other environment variables (all `SPECTRE_BATCH_LAYOUT_...`):
// `POINTS_PER_ELEMENT`, `COMPONENTS`, `KERNELS`, `LAYOUTS` (comma separated
// values or substrings that restrict the configurations), `REPEATS` (timed
// runs per layout, default 21), `WARMUPS` (default 3), `PASSES` (repetitions
// of everything, default 2), `CHECK` (0 skips the comparison of the layouts,
// e.g. for a profiler) and `OUTPUT` (the CSV file, default
// batch_layout.csv). The timed runs of the layouts are interleaved, with the
// order rotated each round, so that drifts of the clock affect all equally.
namespace {
enum class Layout { ElementMajor, Flat, Padded };
constexpr std::array all_layouts{Layout::ElementMajor, Layout::Flat,
                                 Layout::Padded};
constexpr size_t number_of_layouts = all_layouts.size();

std::string layout_name(const Layout layout) {
  switch (layout) {
    case Layout::ElementMajor:
      return "element-major";
    case Layout::Flat:
      return "flat";
    case Layout::Padded:
      return "padded";
    default:
      ERROR("Unknown layout");
  }
}

using StridedView = Kokkos::View<double***, Kokkos::LayoutStride>;
using ConstStridedView = Kokkos::View<const double***, Kokkos::LayoutStride>;

// The points of a (component, element) run in the padded layout: a multiple
// of 16 doubles (128 bytes)
size_t padded_points(const size_t points) { return (points + 15) / 16 * 16; }

// The data of a batch in one of the layouts, as a strided view indexed
// (point, component, element) of one allocation
struct Batch {
  Batch() = default;
  Batch(const Kokkos::DefaultExecutionSpace& exec, const Layout layout_in,
        const size_t points, const size_t components, const size_t elements)
      : layout(layout_in) {
    std::array<size_t, 3> strides{};
    size_t size = 0;
    switch (layout) {
      case Layout::ElementMajor:
        strides = {1, points, points * components};
        size = points * components * elements;
        break;
      case Layout::Flat:
        strides = {1, points * elements, points};
        size = points * components * elements;
        break;
      case Layout::Padded:
        strides = {1, padded_points(points),
                   padded_points(points) * components};
        size = padded_points(points) * components * elements;
        break;
      default:
        ERROR("Unknown layout");
    }
    allocation = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, "batch layout benchmark"), size};
    view = StridedView{allocation.data(),
                       Kokkos::LayoutStride(points, strides[0], components,
                                            strides[1], elements, strides[2])};
  }

  size_t points() const { return view.extent(0); }
  size_t components() const { return view.extent(1); }
  size_t elements() const { return view.extent(2); }

  Layout layout = Layout::ElementMajor;
  Kokkos::View<double*> allocation{};
  StridedView view{};
};

// The tensors of component views (point, element) of the `Tags`, which are
// the components of the `batch` from `first_component` on in their order
template <typename... Tags>
tuples::TaggedTuple<::Tags::BatchView<Tags>...> batch_views(
    const Batch& batch, tmpl::list<Tags...> /*meta*/,
    const size_t first_component = 0) {
  tuples::TaggedTuple<::Tags::BatchView<Tags>...> result{};
  size_t component = first_component;
  tmpl::for_each<tmpl::list<Tags...>>(
      [&batch, &result, &component]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        auto& tensor = get<::Tags::BatchView<Tag>>(result);
        for (size_t i = 0; i < tensor.size(); ++i) {
          tensor[i] = Kokkos::subview(batch.view, Kokkos::ALL(), component,
                                      Kokkos::ALL());
          ++component;
        }
      });
  ASSERT(component <= batch.components(),
         "The tags have " << component - first_component
                          << " components, but the batch only "
                          << batch.components() - first_component
                          << " from the first one on");
  return result;
}

template <typename TagsList>
constexpr size_t number_of_components =
    Variables<TagsList>::number_of_independent_components;

// Fills the batch with values that differ between points, components and
// elements
struct Fill {
  StridedView view;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = view.extent(0);
    const size_t components = view.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t e = k / (points * components);
    view(i, c, e) =
        1.0 + 1.0e-3 * static_cast<double>((7 * i + 13 * c + 3 * e) % 101);
  }
};

void fill(const Kokkos::DefaultExecutionSpace& exec, const Batch& batch) {
  Kokkos::parallel_for(
      "batch layout fill",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
          exec, 0, batch.points() * batch.components() * batch.elements()),
      Fill{batch.view});
}

// Copies the element 0 of `source` to all elements of `destination`
struct Replicate {
  StridedView destination;
  ConstStridedView source;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = destination.extent(0);
    const size_t components = destination.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t e = k / (points * components);
    destination(i, c, e) = source(i, c, 0);
  }
};

// The host `variables` of one element in all elements of the `batch`
template <typename TagsList>
void replicate(const Kokkos::DefaultExecutionSpace& exec, const Batch& batch,
               const Variables<TagsList>& variables) {
  const size_t points = variables.number_of_grid_points();
  ASSERT(points == batch.points() and
             variables.number_of_independent_components == batch.components(),
         "The variables don't fit the batch");
  const Kokkos::View<double***, Kokkos::LayoutLeft> element{
      Kokkos::view_alloc(exec, "batch layout element"), points,
      batch.components(), 1};
  const auto host_element = Kokkos::create_mirror_view(element);
  for (size_t j = 0; j < variables.size(); ++j) {
    host_element.data()[j] = variables.data()[j];
  }
  Kokkos::deep_copy(exec, element, host_element);
  Kokkos::parallel_for(
      "batch layout replicate",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
          exec, 0, batch.points() * batch.components() * batch.elements()),
      Replicate{batch.view, element});
  // `host_element` is freed on return
  exec.fence();
}

// The largest absolute difference between two batches of the same shape
struct MaxDifference {
  ConstStridedView a;
  ConstStridedView b;
  KOKKOS_FUNCTION void operator()(const size_t k, double& result) const {
    const size_t points = a.extent(0);
    const size_t components = a.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t e = k / (points * components);
    const double difference = Kokkos::abs(a(i, c, e) - b(i, c, e));
    // NaN counts as different
    if (not(difference <= result)) {
      result = difference == difference
                   ? difference
                   : Kokkos::Experimental::infinity_v<double>;
    }
  }
};

double max_difference(const Kokkos::DefaultExecutionSpace& exec, const Batch& a,
                      const Batch& b) {
  ASSERT(a.points() == b.points() and a.components() == b.components() and
             a.elements() == b.elements(),
         "The batches have different shapes");
  double result = 0.0;
  Kokkos::parallel_reduce(
      "batch layout difference",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
          exec, 0, a.points() * a.components() * a.elements()),
      MaxDifference{a.view, b.view}, Kokkos::Max<double>(result));
  return result;
}

double max_difference(const Kokkos::DefaultExecutionSpace& exec,
                      const Kokkos::View<double*>& a,
                      const Kokkos::View<double*>& b) {
  double result = 0.0;
  Kokkos::parallel_reduce(
      "batch layout difference",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, a.extent(0)),
      KOKKOS_LAMBDA(const size_t k, double& local) {
        const double difference = Kokkos::abs(a(k) - b(k));
        if (not(difference <= local)) {
          local = difference == difference
                      ? difference
                      : Kokkos::Experimental::infinity_v<double>;
        }
      },
      Kokkos::Max<double>(result));
  return result;
}

// ---------------------------------------------------------------------------
// Synthetic kernels

// Thread per grid point (the flat index of `apply_pointwise_on_device`):
// sums all components of `source` and writes the sum into all components of
// `destination`
struct SumBroadcast {
  ConstStridedView source;
  StridedView destination;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = source.extent(0);
    apply(k % points, k / points);
  }
  // For the MDRange policy over (point, element)
  KOKKOS_FUNCTION void operator()(const size_t i, const size_t e) const {
    apply(i, e);
  }
  KOKKOS_FUNCTION void apply(const size_t i, const size_t e) const {
    double sum = 0.0;
    for (size_t c = 0; c < source.extent(1); ++c) {
      sum += source(i, c, e);
    }
    for (size_t c = 0; c < destination.extent(1); ++c) {
      destination(i, c, e) = sum;
    }
  }
};

// Thread per grid point: y = 2 x + y for each component
struct Axpy {
  ConstStridedView x;
  StridedView y;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = x.extent(0);
    const size_t i = k % points;
    const size_t e = k / points;
    for (size_t c = 0; c < x.extent(1); ++c) {
      y(i, c, e) = 2.0 * x(i, c, e) + y(i, c, e);
    }
  }
};

// Team per element: the largest absolute value over all points and
// components, with consecutive threads at consecutive points
struct ElementMax {
  using Member = Kokkos::TeamPolicy<>::member_type;
  ConstStridedView u;
  Kokkos::View<double*> result;
  KOKKOS_FUNCTION void operator()(const Member& team) const {
    const auto e = static_cast<size_t>(team.league_rank());
    const size_t points = u.extent(0);
    double element_max = 0.0;
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, points * u.extent(1)),
        [&](const size_t j, double& local) {
          local = Kokkos::max(local, Kokkos::abs(u(j % points, j / points, e)));
        },
        Kokkos::Max<double>(element_max));
    Kokkos::single(Kokkos::PerTeam(team), [&]() { result(e) = element_max; });
  }
};

// Thread per face point: copies all components of the lower xi face (points
// `extent` apart) or the upper zeta face (contiguous) of a cube of `extent`^3
// points
template <bool UpperZeta>
struct FaceGather {
  ConstStridedView volume;
  StridedView face;
  size_t extent;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t face_points = extent * extent;
    const size_t f = k % face_points;
    const size_t e = k / face_points;
    const size_t i =
        UpperZeta ? extent * extent * (extent - 1) + f : extent * f;
    for (size_t c = 0; c < volume.extent(1); ++c) {
      face(f, c, e) = volume(i, c, e);
    }
  }
};

// ---------------------------------------------------------------------------
// Settings, timing and output

std::optional<std::string> environment(const std::string& name) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value =
      std::getenv(("SPECTRE_BATCH_LAYOUT_" + name).c_str());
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
  std::vector<std::string> points_per_element{};
  std::vector<std::string> components{};
  std::vector<std::string> kernels{};
  std::vector<std::string> layouts{};
  size_t repeats = 21;
  size_t warmups = 3;
  size_t passes = 2;
  bool check = true;
  // Bytes of input data of the sweeps over the number of components
  double sweep_bytes = 1.073741824e9;
  // Grid points of the derivatives with an inverse Jacobian and the pointwise
  // functions
  size_t total_points = size_t{1} << 21;
  // The sizes
  std::vector<size_t> sizes{36, 49, 64, 125, 216, 343, 512, 3375, 4913};
  std::vector<size_t> cube_extents{5, 6, 7, 8, 15, 17};
  std::vector<size_t> derivative_extents{5, 6, 7, 8};
  std::vector<size_t> component_counts{1, 2, 5, 10, 20, 50, 150};
  std::vector<size_t> mdrange_sizes{49, 343, 4913};
  std::string output = "batch_layout.csv";

  bool runs(const std::string& experiment) const {
    return std::find(experiments.begin(), experiments.end(), experiment) !=
               experiments.end() or
           std::find(experiments.begin(), experiments.end(), "all") !=
               experiments.end();
  }
  static bool matches(const std::vector<std::string>& selection,
                      const std::string& value, const bool exact) {
    return selection.empty() or
           std::any_of(selection.begin(), selection.end(),
                       [&value, exact](const std::string& entry) {
                         return exact ? entry == value
                                      : value.find(entry) != std::string::npos;
                       });
  }
  bool selected(const std::string& kernel, const size_t points,
                const size_t number_of_components) const {
    return matches(kernels, kernel, false) and
           matches(points_per_element, std::to_string(points), true) and
           matches(components, std::to_string(number_of_components), true);
  }
  bool selected(const Layout layout) const {
    return matches(layouts, layout_name(layout), true);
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
  settings.points_per_element = list("POINTS_PER_ELEMENT");
  settings.components = list("COMPONENTS");
  settings.kernels = list("KERNELS");
  settings.layouts = list("LAYOUTS");
  const auto number = [](const std::string& name, const double fallback) {
    const auto value = environment(name);
    return value.has_value() ? std::stod(*value) : fallback;
  };
  settings.repeats = static_cast<size_t>(number("REPEATS", 21.0));
  settings.warmups = static_cast<size_t>(number("WARMUPS", 3.0));
  settings.passes = static_cast<size_t>(number("PASSES", 2.0));
  settings.check = number("CHECK", 1.0) != 0.0;
  settings.sweep_bytes = number("GIGABYTES", 1.073741824) * 1.0e9;
  settings.total_points = static_cast<size_t>(
      number("POINTS", static_cast<double>(settings.total_points)));
  settings.output = environment("OUTPUT").value_or(settings.output);
  return settings;
}

// Tiny batches for the ctest run, which only checks that the layouts agree
Settings check_settings() {
  Settings settings{};
  settings.experiments = {"all"};
  settings.repeats = 1;
  settings.warmups = 0;
  settings.passes = 1;
  settings.sweep_bytes = 8.0 * 3.0 * 125.0;
  settings.total_points = 3 * 125;
  settings.sizes = {9, 27};
  settings.cube_extents = {3};
  settings.derivative_extents = {3, 4};
  settings.component_counts = {1, 3};
  settings.mdrange_sizes = {9};
  settings.output = "";
  return settings;
}

struct Statistics {
  double median = 0.0;
  double lower_quartile = 0.0;
  double upper_quartile = 0.0;
  double minimum = 0.0;
};

Statistics statistics(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  const auto quantile = [&times](const double q) {
    const double position = q * static_cast<double>(times.size() - 1);
    const auto below = static_cast<size_t>(position);
    const size_t above = std::min(below + 1, times.size() - 1);
    const double weight = position - static_cast<double>(below);
    return (1.0 - weight) * times[below] + weight * times[above];
  };
  return {quantile(0.5), quantile(0.25), quantile(0.75), times.front()};
}

class Recorder {
 public:
  explicit Recorder(const Settings& settings) : settings_(&settings) {
    if (not settings.output.empty()) {
      file_.open(settings.output, std::ios::app);
      file_ << "pass,experiment,kernel,points_per_element,elements,components,"
               "layout,median_ms,lower_quartile_ms,upper_quartile_ms,"
               "minimum_ms,bytes,max_difference\n";
    }
  }

  void set_pass(const size_t pass) { pass_ = pass; }

  // Times the `runs` of the layouts (`std::nullopt` for layouts that are not
  // selected), interleaved, and records them with the `differences` of their
  // results from element-major
  void time(const Kokkos::DefaultExecutionSpace& exec,
            const std::string& experiment, const std::string& kernel,
            const size_t points, const size_t elements, const size_t components,
            const double bytes,
            const std::array<std::optional<std::function<void()>>,
                             number_of_layouts>& runs,
            const std::array<double, number_of_layouts>& differences) {
    std::array<std::vector<double>, number_of_layouts> times{};
    for (size_t l = 0; l < number_of_layouts; ++l) {
      if (runs[l].has_value()) {
        for (size_t w = 0; w < settings_->warmups; ++w) {
          (*runs[l])();
        }
      }
    }
    exec.fence();
    for (size_t r = 0; r < settings_->repeats; ++r) {
      for (size_t j = 0; j < number_of_layouts; ++j) {
        const size_t l = (r + j) % number_of_layouts;
        if (not runs[l].has_value()) {
          continue;
        }
        const auto start = std::chrono::steady_clock::now();
        (*runs[l])();
        exec.fence();
        const auto stop = std::chrono::steady_clock::now();
        times[l].push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
      }
    }
    for (size_t l = 0; l < number_of_layouts; ++l) {
      // The results of all layouts are the same as element-major's
      CHECK(differences[l] == 0.0);
      if (not file_.is_open() or times[l].empty()) {
        continue;
      }
      const auto result = statistics(times[l]);
      file_ << pass_ << ',' << experiment << ',' << kernel << ',' << points
            << ',' << elements << ',' << components << ','
            << layout_name(gsl::at(all_layouts, l)) << ',' << result.median
            << ',' << result.lower_quartile << ',' << result.upper_quartile
            << ',' << result.minimum << ',' << bytes << ',' << differences[l]
            << '\n';
    }
    file_.flush();
  }

 private:
  const Settings* settings_;
  std::ofstream file_{};
  size_t pass_ = 0;
};

// The runs of the selected layouts and the differences of their results from
// element-major. `run(l)` runs the kernel on the data of layout `l`, and
// `difference(l)` returns the difference of its results from element-major's
// after one run of each.
template <typename Run, typename Difference>
void time_layouts(const gsl::not_null<Recorder*> recorder,
                  const Settings& settings,
                  const Kokkos::DefaultExecutionSpace& exec,
                  const std::string& experiment, const std::string& kernel,
                  const size_t points, const size_t elements,
                  const size_t components, const double bytes, const Run& run,
                  const Difference& difference) {
  std::array<std::optional<std::function<void()>>, number_of_layouts> runs{};
  std::array<double, number_of_layouts> differences{};
  for (size_t l = 0; l < number_of_layouts; ++l) {
    if (settings.selected(gsl::at(all_layouts, l))) {
      gsl::at(runs, l) = [&run, l]() { run(l); };
    }
  }
  if (settings.check) {
    for (size_t l = 0; l < number_of_layouts; ++l) {
      run(l);
    }
    for (size_t l = 1; l < number_of_layouts; ++l) {
      gsl::at(differences, l) = difference(l);
    }
  }
  recorder->time(exec, experiment, kernel, points, elements, components, bytes,
                 runs, differences);
}

// The batches of all layouts
std::array<Batch, number_of_layouts> make_batches(
    const Kokkos::DefaultExecutionSpace& exec, const size_t points,
    const size_t components, const size_t elements) {
  std::array<Batch, number_of_layouts> result{};
  for (size_t l = 0; l < number_of_layouts; ++l) {
    gsl::at(result, l) =
        Batch{exec, gsl::at(all_layouts, l), points, components, elements};
  }
  return result;
}

// The number of elements with `points` grid points each that hold about
// `total_points` grid points
size_t elements_for(const double total_points, const size_t points) {
  return std::max(size_t{1}, static_cast<size_t>(total_points /
                                                 static_cast<double>(points)));
}

// ---------------------------------------------------------------------------
// Experiments

void streaming(const gsl::not_null<Recorder*> recorder,
               const Settings& settings,
               const Kokkos::DefaultExecutionSpace& exec, const bool mdrange) {
  const std::string experiment = mdrange ? "mdrange" : "streaming";
  const std::vector<std::string> kernels =
      mdrange ? std::vector<std::string>{"sum_broadcast_mdrange"}
              : std::vector<std::string>{"sum_broadcast", "axpy"};
  for (const auto& kernel : kernels) {
    for (const size_t points :
         mdrange ? settings.mdrange_sizes : settings.sizes) {
      for (const size_t components :
           mdrange ? std::vector<size_t>{std::min(
                         size_t{50}, settings.component_counts.back())}
                   : settings.component_counts) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto inputs = make_batches(exec, points, components, elements);
        auto outputs = make_batches(exec, points, components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(inputs, l));
          fill(exec, gsl::at(outputs, l));
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          const auto& input = gsl::at(inputs, l).view;
          const auto& output = gsl::at(outputs, l).view;
          if (kernel == "axpy") {
            Kokkos::parallel_for("batch layout axpy",
                                 Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
                                     exec, 0, points * elements),
                                 Axpy{input, output});
          } else if (mdrange) {
            Kokkos::parallel_for("batch layout sum_broadcast_mdrange",
                                 Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                     exec, {0, 0}, {points, elements}),
                                 SumBroadcast{input, output});
          } else {
            Kokkos::parallel_for("batch layout sum_broadcast",
                                 Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
                                     exec, 0, points * elements),
                                 SumBroadcast{input, output});
          }
        };
        // Axpy accumulates, so its check runs once on freshly filled data
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(outputs, l), outputs[0]);
        };
        const double values = static_cast<double>(points * elements) *
                              static_cast<double>(components);
        time_layouts(recorder, settings, exec, experiment, kernel, points,
                     elements, components,
                     8.0 * values * (kernel == "axpy" ? 3.0 : 2.0), run,
                     difference);
      }
    }
  }
}

void reduction(const gsl::not_null<Recorder*> recorder,
               const Settings& settings,
               const Kokkos::DefaultExecutionSpace& exec) {
  const std::string kernel = "element_max";
  for (const size_t points : settings.sizes) {
    for (const size_t components : settings.component_counts) {
      if (not settings.selected(kernel, points, components)) {
        continue;
      }
      const size_t elements = elements_for(
          settings.sweep_bytes / (8.0 * static_cast<double>(components)),
          points);
      auto inputs = make_batches(exec, points, components, elements);
      std::array<Kokkos::View<double*>, number_of_layouts> outputs{};
      for (size_t l = 0; l < number_of_layouts; ++l) {
        fill(exec, gsl::at(inputs, l));
        gsl::at(outputs, l) = Kokkos::View<double*>{
            Kokkos::view_alloc(exec, "batch layout element max"), elements};
      }
      exec.fence();
      const auto run = [&](const size_t l) {
        Kokkos::parallel_for(
            "batch layout element_max",
            Kokkos::TeamPolicy<>(exec, static_cast<int>(elements),
                                 Kokkos::AUTO),
            ElementMax{gsl::at(inputs, l).view, gsl::at(outputs, l)});
      };
      const auto difference = [&](const size_t l) {
        return max_difference(exec, gsl::at(outputs, l), outputs[0]);
      };
      time_layouts(recorder, settings, exec, "reduction", kernel, points,
                   elements, components,
                   8.0 * static_cast<double>(points * elements) *
                       static_cast<double>(components),
                   run, difference);
    }
  }
}

void faces(const gsl::not_null<Recorder*> recorder, const Settings& settings,
           const Kokkos::DefaultExecutionSpace& exec) {
  for (const bool upper_zeta : {false, true}) {
    const std::string kernel = upper_zeta ? "face_upper_zeta" : "face_lower_xi";
    for (const size_t extent : settings.cube_extents) {
      const size_t points = extent * extent * extent;
      for (const size_t components : settings.component_counts) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto volumes = make_batches(exec, points, components, elements);
        auto face_batches =
            make_batches(exec, extent * extent, components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(volumes, l));
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
              exec, 0, extent * extent * elements);
          if (upper_zeta) {
            Kokkos::parallel_for(
                "batch layout face_upper_zeta", policy,
                FaceGather<true>{gsl::at(volumes, l).view,
                                 gsl::at(face_batches, l).view, extent});
          } else {
            Kokkos::parallel_for(
                "batch layout face_lower_xi", policy,
                FaceGather<false>{gsl::at(volumes, l).view,
                                  gsl::at(face_batches, l).view, extent});
          }
        };
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(face_batches, l),
                                face_batches[0]);
        };
        time_layouts(recorder, settings, exec, "faces", kernel, points,
                     elements, components,
                     2.0 * 8.0 * static_cast<double>(extent * extent) *
                         static_cast<double>(elements * components),
                     run, difference);
      }
    }
  }
}

void derivatives(const gsl::not_null<Recorder*> recorder,
                 const Settings& settings,
                 const Kokkos::DefaultExecutionSpace& exec) {
  for (const size_t extent : settings.derivative_extents) {
    const Mesh<3> mesh{extent, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
    const size_t points = mesh.number_of_grid_points();
    {
      const std::string kernel = "logical_derivatives";
      DeviceLogicalDerivatives logical_derivatives{mesh};
      for (const size_t components : settings.component_counts) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto inputs = make_batches(exec, points, components, elements);
        auto outputs = make_batches(exec, points, 3 * components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(inputs, l));
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          logical_derivatives.apply(exec, gsl::at(outputs, l).view,
                                    gsl::at(inputs, l).view);
        };
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(outputs, l), outputs[0]);
        };
        time_layouts(recorder, settings, exec, "derivatives", kernel, points,
                     elements, components,
                     4.0 * 8.0 * static_cast<double>(points * elements) *
                         static_cast<double>(components),
                     run, difference);
      }
    }
    {
      // The 50 evolved components of GH, with an inverse Jacobian in the
      // same layout
      const std::string kernel = "partial_derivatives";
      const size_t components =
          std::min(size_t{50}, settings.component_counts.back());
      if (not settings.selected(kernel, points, components)) {
        continue;
      }
      std::vector<std::array<size_t, 2>> derivative_components{};
      for (size_t source = 0; source < components; ++source) {
        for (size_t d = 0; d < 3; ++d) {
          derivative_components.push_back({d, source});
        }
      }
      DevicePartialDerivatives partial_derivatives{mesh, derivative_components};
      const size_t elements =
          elements_for(static_cast<double>(settings.total_points), points);
      auto inputs = make_batches(exec, points, components, elements);
      auto jacobians = make_batches(exec, points, 9, elements);
      auto outputs = make_batches(exec, points, 3 * components, elements);
      for (size_t l = 0; l < number_of_layouts; ++l) {
        fill(exec, gsl::at(inputs, l));
        fill(exec, gsl::at(jacobians, l));
      }
      exec.fence();
      const auto run = [&](const size_t l) {
        partial_derivatives.apply(exec, gsl::at(outputs, l).view,
                                  gsl::at(inputs, l).view,
                                  gsl::at(jacobians, l).view);
      };
      const auto difference = [&](const size_t l) {
        return max_difference(exec, gsl::at(outputs, l), outputs[0]);
      };
      time_layouts(recorder, settings, exec, "derivatives", kernel, points,
                   elements, components,
                   8.0 * static_cast<double>(points * elements) *
                       static_cast<double>(4 * components + 9),
                   run, difference);
    }
  }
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

template <typename Function>
void pointwise_function(const gsl::not_null<Recorder*> recorder,
                        const Settings& settings,
                        const Kokkos::DefaultExecutionSpace& exec,
                        const std::string& kernel,
                        const gsl::not_null<std::mt19937*> generator) {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  constexpr size_t result_components = number_of_components<return_tags>;
  constexpr size_t argument_components = number_of_components<argument_tags>;
  for (const size_t points : settings.sizes) {
    if (not settings.selected(kernel, points, argument_components)) {
      continue;
    }
    const size_t elements =
        elements_for(static_cast<double>(settings.total_points), points);
    auto arguments = make_batches(exec, points, argument_components, elements);
    auto results = make_batches(exec, points, result_components, elements);
    const auto element_arguments =
        valencia_arguments<argument_tags>(generator, points);
    for (size_t l = 0; l < number_of_layouts; ++l) {
      replicate(exec, gsl::at(arguments, l), element_arguments);
    }
    const auto run = [&](const size_t l) {
      const auto result_views = batch_views(gsl::at(results, l), return_tags{});
      const auto argument_views =
          batch_views(gsl::at(arguments, l), argument_tags{});
      ApplyPointwiseOnDevice_detail::apply_on_batch<Function>(
          exec, result_views, points, elements, argument_tags{},
          [&]<typename... ArgumentTags>(tmpl::list<ArgumentTags...> /*meta*/) {
            return make_device_arguments<ArgumentTags...>(
                exec, get<::Tags::BatchView<ArgumentTags>>(argument_views)...);
          }(argument_tags{}));
    };
    const auto difference = [&](const size_t l) {
      return max_difference(exec, gsl::at(results, l), results[0]);
    };
    time_layouts(
        recorder, settings, exec, "pointwise", kernel, points, elements,
        argument_components,
        8.0 * static_cast<double>(points * elements) *
            static_cast<double>(argument_components + result_components),
        run, difference);
  }
}

void gh_time_derivative(const gsl::not_null<Recorder*> recorder,
                        const Settings& settings,
                        const Kokkos::DefaultExecutionSpace& exec,
                        const gsl::not_null<std::mt19937*> generator) {
  const std::string kernel = "gh_time_derivative";
  constexpr size_t result_components = number_of_components<gh_return_tags>;
  constexpr size_t argument_components = number_of_components<gh_argument_tags>;
  for (const size_t points : settings.sizes) {
    if (not settings.selected(kernel, points, argument_components)) {
      continue;
    }
    const size_t elements =
        elements_for(static_cast<double>(settings.total_points), points);
    auto arguments = make_batches(exec, points, argument_components, elements);
    auto results = make_batches(exec, points, result_components, elements);
    const auto element_arguments = gh_arguments(generator, points);
    for (size_t l = 0; l < number_of_layouts; ++l) {
      replicate(exec, gsl::at(arguments, l), element_arguments);
    }
    GhDevice time_derivative{};
    const auto run = [&](const size_t l) {
      const auto result = batch_views(gsl::at(results, l), gh_return_tags{});
      const auto args = batch_views(gsl::at(arguments, l), gh_argument_tags{});
      const auto arg = [&args]<typename Tag>(Tag /*meta*/) -> const auto& {
        return get<::Tags::BatchView<Tag>>(args);
      };
      time_derivative.apply(
          exec, get<::Tags::BatchView<tmpl::at_c<gh_return_tags, 0>>>(result),
          get<::Tags::BatchView<tmpl::at_c<gh_return_tags, 1>>>(result),
          get<::Tags::BatchView<tmpl::at_c<gh_return_tags, 2>>>(result),
          arg(tmpl::at_c<gh_argument_tags, 0>{}),
          arg(tmpl::at_c<gh_argument_tags, 1>{}),
          arg(tmpl::at_c<gh_argument_tags, 2>{}),
          arg(GhDevice::spacetime_metric_tag{}), arg(GhDevice::pi_tag{}),
          arg(GhDevice::phi_tag{}), arg(gh::Tags::ConstraintGamma0{}),
          arg(gh::Tags::ConstraintGamma1{}), arg(gh::Tags::ConstraintGamma2{}),
          std::nullopt);
    };
    const auto difference = [&](const size_t l) {
      return max_difference(exec, gsl::at(results, l), results[0]);
    };
    time_layouts(
        recorder, settings, exec, "pointwise", kernel, points, elements,
        argument_components,
        8.0 * static_cast<double>(points * elements) *
            static_cast<double>(argument_components + result_components),
        run, difference);
  }
}

void run_experiments(const Settings& settings) {
  // NaNs and overflow in the synthetic data don't matter for the timing
  const ScopedFpeState disable_fpes{false};
  const Kokkos::DefaultExecutionSpace exec{};
  Recorder recorder{settings};
  MAKE_GENERATOR(generator);
  for (size_t pass = 0; pass < settings.passes; ++pass) {
    recorder.set_pass(pass);
    if (settings.runs("streaming")) {
      streaming(make_not_null(&recorder), settings, exec, false);
    }
    if (settings.runs("mdrange")) {
      streaming(make_not_null(&recorder), settings, exec, true);
    }
    if (settings.runs("reduction")) {
      reduction(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("faces")) {
      faces(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("derivatives")) {
      derivatives(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("pointwise")) {
      gh_time_derivative(make_not_null(&recorder), settings, exec,
                         make_not_null(&generator));
      pointwise_function<grmhd::ValenciaDivClean::ComputeFluxes>(
          make_not_null(&recorder), settings, exec, "compute_fluxes",
          make_not_null(&generator));
      pointwise_function<grmhd::ValenciaDivClean::ConservativeFromPrimitive>(
          make_not_null(&recorder), settings, exec,
          "conservative_from_primitive", make_not_null(&generator));
    }
  }
}
}  // namespace

// [[TimeOut, 10]]
SPECTRE_TEST_CASE("Unit.Evolution.Patches.BatchLayout.Kokkos",
                  "[Unit][Evolution]") {
  const auto settings = benchmark_settings();
  run_experiments(settings.benchmark ? settings : check_settings());
}
