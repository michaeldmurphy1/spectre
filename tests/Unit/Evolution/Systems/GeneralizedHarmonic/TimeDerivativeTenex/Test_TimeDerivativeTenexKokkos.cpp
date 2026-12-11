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
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Expressions/AtPointKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Harmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivative.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeTenex/TimeDerivativeTenex.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Factory.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

// The GH time derivative written with tensor expressions
// (TimeDerivativeTenex.hpp, the three kernels of `gh::TimeDerivativeOnDevice`
// with the leaves read at a grid point of the batches) compared with the
// hand-written kernels of `gh::TimeDerivativeOnDevice` (harmonic gauge, static
// mesh).
//
// The ctest run checks that all variants agree with `gh::TimeDerivative` on
// the host. The benchmark runs if the environment variable
// `SPECTRE_GH_TENEX_VARIANTS` lists variants (comma separated, "all" for all):
// - hand: `gh::TimeDerivativeOnDevice`;
// - tenex: the tensor-expression kernels with all optimizations: the metric
//   and `dt_pi` kernels capped at 168 registers per thread (as the
//   hand-written `dt_pi`), `dt_pi` evaluated separately for the components
//   with time indices, and the cached lapse, shift, inverse spatial metric,
//   gauge constraint and Christoffel contraction read once per thread in
//   `dt_pi` and `dt_phi`;
// - tenex_unchecked: as tenex, but the leaves skip the bounds check that
//   `tenex::at_point` does in builds with SPECTRE_DEBUG (the hand-written
//   kernels don't check bounds);
// - tenex_metric_uncapped: as tenex, without the register cap of the metric
//   kernel;
// - tenex_round1_kernels: the kernels of the first benchmark (only `dt_pi`
//   capped, nothing split or read once), with the cheaper bounds check.
//
// Other environment variables (all `SPECTRE_GH_TENEX_...`):
// `POINTS_PER_ELEMENT` (comma separated, default 125,343,512,4913),
// `TOTAL_POINTS` (grid points of all elements, default 2.5 million, about the
// 504 FD elements of 17^3 cells of the BNS runs), `REPEATS` (timed runs per
// variant, default 21), `WARMUPS` (default 3), `PASSES` (repetitions of
// everything, default 3), `CHECK` (0 skips the comparison with the
// hand-written kernels, e.g. for a profiler) and `OUTPUT` (the CSV file,
// default gh_tenex.csv). The timed runs of the variants are interleaved, with
// the order rotated each round, so that drifts of the clock affect all
// equally.
namespace {
constexpr size_t dim = 3;
using Device = gh::TimeDerivativeOnDevice;
using Host = gh::TimeDerivative<gh::Solutions::all_solutions<dim>, dim>;
template <typename Tag>
using Batch = Device::Batch<Tag>;

using return_tags =
    tmpl::list<::Tags::dt<Device::spacetime_metric_tag>,
               ::Tags::dt<Device::pi_tag>, ::Tags::dt<Device::phi_tag>>;
using argument_tags =
    tmpl::list<Device::deriv<Device::spacetime_metric_tag>,
               Device::deriv<Device::pi_tag>, Device::deriv<Device::phi_tag>,
               Device::spacetime_metric_tag, Device::pi_tag, Device::phi_tag,
               gh::Tags::ConstraintGamma0, gh::Tags::ConstraintGamma1,
               gh::Tags::ConstraintGamma2>;
using cache_tags = Device::cache_tags;

// The batches that the kernels read and write
struct Arguments {
  Batch<::Tags::dt<Device::spacetime_metric_tag>> dt_spacetime_metric;
  Batch<::Tags::dt<Device::pi_tag>> dt_pi;
  Batch<::Tags::dt<Device::phi_tag>> dt_phi;
  Batch<Device::deriv<Device::spacetime_metric_tag>> d_spacetime_metric;
  Batch<Device::deriv<Device::pi_tag>> d_pi;
  Batch<Device::deriv<Device::phi_tag>> d_phi;
  Batch<Device::spacetime_metric_tag> spacetime_metric;
  Batch<Device::pi_tag> pi;
  Batch<Device::phi_tag> phi;
  Batch<gh::Tags::ConstraintGamma0> gamma0;
  Batch<gh::Tags::ConstraintGamma1> gamma1;
  Batch<gh::Tags::ConstraintGamma2> gamma2;
  // The cache between the kernels
  Batch<gr::Tags::Lapse<DataVector>> lapse;
  Batch<gr::Tags::Shift<DataVector, dim>> shift;
  Batch<gr::Tags::InverseSpatialMetric<DataVector, dim>> inverse_spatial_metric;
  Batch<Device::ChristoffelContraction> christoffel_contraction;
  Batch<gh::Tags::GaugeConstraint<DataVector, dim, Frame::Inertial>>
      gauge_constraint;
  size_t number_of_points;
};

// The choices of a variant of the tensor-expression kernels
template <bool Checked, bool CapMetric, bool CapDtPi, bool StorePi2Up,
          bool StorePhi1Up, bool StorePhi3Up, bool StorePhi1UpInDtPhi,
          bool SplitTimeComponents, bool LoadCache>
struct TenexOptions {
  // The bounds checks of `tenex::at_point` (in builds with SPECTRE_DEBUG)
  static constexpr bool checked = Checked;
  // At most 168 registers per thread (3 blocks of 128 threads per
  // multiprocessor), as the hand-written `dt_pi` kernel
  static constexpr bool cap_metric = CapMetric;
  static constexpr bool cap_dt_pi = CapDtPi;
  // Contractions kept in registers instead of recomputed where they are used
  // (see `gh_tenex::dt_pi_kernel` and `gh_tenex::dt_phi_kernel`)
  static constexpr bool store_pi_2_up = StorePi2Up;
  static constexpr bool store_phi_1_up = StorePhi1Up;
  static constexpr bool store_phi_3_up = StorePhi3Up;
  static constexpr bool store_phi_1_up_in_dt_phi = StorePhi1UpInDtPhi;
  // See `gh_tenex::dt_pi_kernel`
  static constexpr bool split_time_components = SplitTimeComponents;
  static constexpr bool load_cache = LoadCache;
};

// A grid point of a batch as a leaf of a tensor expression, with the bounds
// checks of `tenex::at_point` (in builds with SPECTRE_DEBUG) if `Checked`
template <bool Checked, typename BatchTensor>
KOKKOS_FORCEINLINE_FUNCTION tenex::AtPoint<BatchTensor> leaf(
    const BatchTensor& batch, const size_t point, const size_t element) {
  if constexpr (Checked) {
    return tenex::at_point(batch, point, element);
  } else {
    return tenex::AtPoint<BatchTensor>{batch, point, element};
  }
}

template <typename Options>
struct TenexMetricKernel {
  Arguments a;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    constexpr bool checked = Options::checked;
    const size_t i = k % a.number_of_points;
    const size_t e = k / a.number_of_points;
    gh_tenex::Temporaries<double> temps{1};
    gh_tenex::metric_kernel<double>(
        make_not_null(&temps), leaf<checked>(a.dt_spacetime_metric, i, e),
        leaf<checked>(a.lapse, i, e), leaf<checked>(a.shift, i, e),
        leaf<checked>(a.inverse_spatial_metric, i, e),
        leaf<checked>(a.christoffel_contraction, i, e),
        leaf<checked>(a.gauge_constraint, i, e),
        leaf<checked>(a.spacetime_metric, i, e), leaf<checked>(a.pi, i, e),
        leaf<checked>(a.phi, i, e), leaf<checked>(a.d_spacetime_metric, i, e),
        leaf<checked>(a.gamma1, i, e));
  }
};

template <typename Options>
struct TenexDtPiKernel {
  Arguments a;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    constexpr bool checked = Options::checked;
    const size_t i = k % a.number_of_points;
    const size_t e = k / a.number_of_points;
    gh_tenex::Temporaries<double> temps{1};
    gh_tenex::dt_pi_kernel<double, Options::store_pi_2_up,
                           Options::store_phi_1_up, Options::store_phi_3_up,
                           Options::split_time_components, Options::load_cache>(
        make_not_null(&temps), leaf<checked>(a.dt_pi, i, e),
        leaf<checked>(a.spacetime_metric, i, e), leaf<checked>(a.pi, i, e),
        leaf<checked>(a.phi, i, e), leaf<checked>(a.d_spacetime_metric, i, e),
        leaf<checked>(a.d_pi, i, e), leaf<checked>(a.d_phi, i, e),
        leaf<checked>(a.gamma0, i, e), leaf<checked>(a.gamma1, i, e),
        leaf<checked>(a.gamma2, i, e), leaf<checked>(a.lapse, i, e),
        leaf<checked>(a.shift, i, e),
        leaf<checked>(a.inverse_spatial_metric, i, e),
        leaf<checked>(a.christoffel_contraction, i, e),
        leaf<checked>(a.gauge_constraint, i, e));
  }
};

template <typename Options>
struct TenexDtPhiKernel {
  Arguments a;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    constexpr bool checked = Options::checked;
    const size_t i = k % a.number_of_points;
    const size_t e = k / a.number_of_points;
    gh_tenex::Temporaries<double> temps{1};
    gh_tenex::dt_phi_kernel<double, Options::store_phi_1_up_in_dt_phi,
                            Options::load_cache>(
        make_not_null(&temps), leaf<checked>(a.dt_phi, i, e),
        leaf<checked>(a.pi, i, e), leaf<checked>(a.phi, i, e),
        leaf<checked>(a.d_spacetime_metric, i, e), leaf<checked>(a.d_pi, i, e),
        leaf<checked>(a.d_phi, i, e), leaf<checked>(a.gamma2, i, e),
        leaf<checked>(a.lapse, i, e), leaf<checked>(a.shift, i, e),
        leaf<checked>(a.inverse_spatial_metric, i, e));
  }
};

template <bool Capped, typename Kernel>
void launch(const char* const name, const Kokkos::DefaultExecutionSpace& exec,
            const size_t total, const Kernel& kernel) {
  if constexpr (Capped) {
    Kokkos::parallel_for(
        name,
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                            Kokkos::LaunchBounds<128, 3>>(exec, 0, total),
        kernel);
  } else {
    Kokkos::parallel_for(name, Kokkos::RangePolicy<>(exec, 0, total), kernel);
  }
}

// The tensor-expression kernels on batches of elements, with a cache between
// the kernels as `gh::TimeDerivativeOnDevice`
template <typename Options>
class TenexTimeDerivative {
 public:
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             const BatchedVariables<return_tags>& results,
             const BatchedVariables<argument_tags>& arguments) {
    const size_t number_of_points = arguments.number_of_grid_points();
    const size_t number_of_elements = arguments.number_of_elements();
    if (cache_.number_of_grid_points() != number_of_points or
        cache_.number_of_elements() != number_of_elements) {
      cache_ = BatchedVariables<cache_tags>{exec, number_of_points,
                                            number_of_elements};
    }
    const auto result = [&results]<typename Tag>(Tag /*meta*/) {
      return get<::Tags::BatchView<Tag>>(results);
    };
    const auto argument = [&arguments]<typename Tag>(Tag /*meta*/) {
      return get<::Tags::BatchView<Tag>>(arguments);
    };
    const auto cached = [this]<typename Tag>(Tag /*meta*/) {
      return get<::Tags::BatchView<Tag>>(cache_);
    };
    const Arguments args{
        .dt_spacetime_metric =
            result(::Tags::dt<Device::spacetime_metric_tag>{}),
        .dt_pi = result(::Tags::dt<Device::pi_tag>{}),
        .dt_phi = result(::Tags::dt<Device::phi_tag>{}),
        .d_spacetime_metric =
            argument(Device::deriv<Device::spacetime_metric_tag>{}),
        .d_pi = argument(Device::deriv<Device::pi_tag>{}),
        .d_phi = argument(Device::deriv<Device::phi_tag>{}),
        .spacetime_metric = argument(Device::spacetime_metric_tag{}),
        .pi = argument(Device::pi_tag{}),
        .phi = argument(Device::phi_tag{}),
        .gamma0 = argument(gh::Tags::ConstraintGamma0{}),
        .gamma1 = argument(gh::Tags::ConstraintGamma1{}),
        .gamma2 = argument(gh::Tags::ConstraintGamma2{}),
        .lapse = cached(gr::Tags::Lapse<DataVector>{}),
        .shift = cached(gr::Tags::Shift<DataVector, dim>{}),
        .inverse_spatial_metric =
            cached(gr::Tags::InverseSpatialMetric<DataVector, dim>{}),
        .christoffel_contraction = cached(Device::ChristoffelContraction{}),
        .gauge_constraint = cached(
            gh::Tags::GaugeConstraint<DataVector, dim, Frame::Inertial>{}),
        .number_of_points = number_of_points};
    const size_t total = number_of_points * number_of_elements;
    launch<Options::cap_metric>("gh_tenex::metric", exec, total,
                                TenexMetricKernel<Options>{args});
    launch<Options::cap_dt_pi>("gh_tenex::dt_pi", exec, total,
                               TenexDtPiKernel<Options>{args});
    launch<false>("gh_tenex::dt_phi", exec, total,
                  TenexDtPhiKernel<Options>{args});
  }

 private:
  BatchedVariables<cache_tags> cache_{};
};

class HandTimeDerivative {
 public:
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             const BatchedVariables<return_tags>& results,
             const BatchedVariables<argument_tags>& arguments) {
    const auto arg = [&arguments]<typename Tag>(Tag /*meta*/) -> const auto& {
      return get<::Tags::BatchView<Tag>>(arguments);
    };
    time_derivative_.apply(
        exec, get<::Tags::BatchView<tmpl::at_c<return_tags, 0>>>(results),
        get<::Tags::BatchView<tmpl::at_c<return_tags, 1>>>(results),
        get<::Tags::BatchView<tmpl::at_c<return_tags, 2>>>(results),
        arg(tmpl::at_c<argument_tags, 0>{}),
        arg(tmpl::at_c<argument_tags, 1>{}),
        arg(tmpl::at_c<argument_tags, 2>{}),
        arg(Device::spacetime_metric_tag{}), arg(Device::pi_tag{}),
        arg(Device::phi_tag{}), arg(gh::Tags::ConstraintGamma0{}),
        arg(gh::Tags::ConstraintGamma1{}), arg(gh::Tags::ConstraintGamma2{}),
        std::nullopt);
  }

 private:
  Device time_derivative_{};
};

// The hand-written kernels (variant 0) and the tensor-expression variants
// with the `Options` (variants 1, 2, ...)
template <typename... Options>
struct TimeDerivativesImpl {
  HandTimeDerivative hand{};
  std::tuple<TenexTimeDerivative<Options>...> tenex{};

  void apply(const size_t variant, const Kokkos::DefaultExecutionSpace& exec,
             const BatchedVariables<return_tags>& results,
             const BatchedVariables<argument_tags>& arguments) {
    if (variant == 0) {
      hand.apply(exec, results, arguments);
      return;
    }
    bool applied = false;
    [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
      ((variant == Is + 1
            ? (std::get<Is>(tenex).apply(exec, results, arguments),
               applied = true)
            : false),
       ...);
    }(std::index_sequence_for<Options...>{});
    if (not applied) {
      ERROR("Unknown variant " << variant);
    }
  }
};

// TenexOptions<Checked, CapMetric, CapDtPi, StorePi2Up, StorePhi1Up,
// StorePhi3Up, StorePhi1UpInDtPhi, SplitTimeComponents, LoadCache>
using TimeDerivatives = TimeDerivativesImpl<
    TenexOptions<true, true, true, false, false, false, false, true, true>,
    TenexOptions<false, true, true, false, false, false, false, true, true>,
    TenexOptions<true, false, true, false, false, false, false, true, true>,
    TenexOptions<true, false, true, false, false, false, false, false, false>>;
const std::array<std::string, 5> variant_names{
    "hand", "tenex", "tenex_unchecked", "tenex_metric_uncapped",
    "tenex_round1_kernels"};

// Random arguments with a spacetime metric close to Minkowski, so that the
// lapse is real
Variables<argument_tags> make_arguments(
    const gsl::not_null<std::mt19937*> generator, const size_t num_points) {
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  Variables<argument_tags> args{num_points};
  fill_with_random_values(make_not_null(&args), generator,
                          make_not_null(&distribution));
  auto& spacetime_metric = get<Device::spacetime_metric_tag>(args);
  for (size_t a = 0; a < dim + 1; ++a) {
    for (size_t b = a; b < dim + 1; ++b) {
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

Variables<return_tags> apply_on_host(const Variables<argument_tags>& args) {
  const size_t num_points = args.number_of_grid_points();
  Variables<return_tags> result{num_points};
  Variables<Host::temporary_tags> temps{num_points};
  const Mesh<dim> mesh{2, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
  const tnsr::I<DataVector, dim> inertial_coords{num_points, 0.0};
  const InverseJacobian<DataVector, dim, Frame::ElementLogical, Frame::Inertial>
      inverse_jacobian{num_points, 0.0};
  [&]<typename... TempTags>(tmpl::list<TempTags...> /*meta*/) {
    Host::apply(make_not_null(&get<tmpl::at_c<return_tags, 0>>(result)),
                make_not_null(&get<tmpl::at_c<return_tags, 1>>(result)),
                make_not_null(&get<tmpl::at_c<return_tags, 2>>(result)),
                make_not_null(&get<TempTags>(temps))...,
                get<tmpl::at_c<argument_tags, 0>>(args),
                get<tmpl::at_c<argument_tags, 1>>(args),
                get<tmpl::at_c<argument_tags, 2>>(args),
                get<Device::spacetime_metric_tag>(args),
                get<Device::pi_tag>(args), get<Device::phi_tag>(args),
                get<gh::Tags::ConstraintGamma0>(args),
                get<gh::Tags::ConstraintGamma1>(args),
                get<gh::Tags::ConstraintGamma2>(args), gh::gauges::Harmonic{},
                mesh, 0.0, inertial_coords, inverse_jacobian, std::nullopt);
  }(Host::temporary_tags{});
  return result;
}

// All variants agree with `gh::TimeDerivative` with the harmonic gauge, for
// several elements with different data
void test_same_as_time_derivative(
    const gsl::not_null<std::mt19937*> generator) {
  const Kokkos::DefaultExecutionSpace exec{};
  const size_t number_of_points = 20;
  const size_t number_of_elements = 3;
  std::vector<Variables<argument_tags>> element_arguments{};
  BatchedVariables<argument_tags, Kokkos::HostSpace> host_arguments{
      number_of_points, number_of_elements};
  for (size_t e = 0; e < number_of_elements; ++e) {
    element_arguments.push_back(make_arguments(generator, number_of_points));
    Variables<argument_tags> element{};
    set_data_ref_to_element(make_not_null(&element), host_arguments, e);
    element = element_arguments.back();
  }
  BatchedVariables<argument_tags> arguments{exec, number_of_points,
                                            number_of_elements};
  deep_copy(exec, make_not_null(&arguments), host_arguments);
  TimeDerivatives time_derivatives{};
  // The device code may use fused multiply-adds, and the tensor expressions
  // sum in a different order
  const Approx custom_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  for (size_t variant = 0; variant < variant_names.size(); ++variant) {
    CAPTURE(gsl::at(variant_names, variant));
    const BatchedVariables<return_tags> results{exec, number_of_points,
                                                number_of_elements};
    // Twice, to check that the cache is reused
    for (size_t i = 0; i < 2; ++i) {
      time_derivatives.apply(variant, exec, results, arguments);
    }
    BatchedVariables<return_tags, Kokkos::HostSpace> host_results{
        number_of_points, number_of_elements};
    deep_copy(exec, make_not_null(&host_results), results);
    exec.fence();
    for (size_t e = 0; e < number_of_elements; ++e) {
      Variables<return_tags> device_result{};
      set_data_ref_to_element(make_not_null(&device_result), host_results, e);
      const auto expected = apply_on_host(element_arguments[e]);
      CHECK_VARIABLES_CUSTOM_APPROX(device_result, expected, custom_approx);
    }
  }
}

std::optional<std::string> environment(const std::string& name) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value = std::getenv(("SPECTRE_GH_TENEX_" + name).c_str());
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
  std::vector<bool> variants{};
  std::vector<size_t> points_per_element{125, 343, 512, 4913};
  double total_points = 2.5e6;
  size_t repeats = 21;
  size_t warmups = 3;
  size_t passes = 3;
  bool check = true;
  std::string output = "gh_tenex.csv";
};

// The settings of the benchmark, or `std::nullopt` if it doesn't run
std::optional<Settings> benchmark_settings() {
  const auto variants = environment("VARIANTS");
  if (not variants.has_value()) {
    return std::nullopt;
  }
  Settings settings{};
  const auto selected = split(*variants);
  for (const auto& name : variant_names) {
    settings.variants.push_back(
        std::find(selected.begin(), selected.end(), name) != selected.end() or
        std::find(selected.begin(), selected.end(), "all") != selected.end());
  }
  if (const auto points = environment("POINTS_PER_ELEMENT");
      points.has_value()) {
    settings.points_per_element.clear();
    for (const auto& entry : split(*points)) {
      settings.points_per_element.push_back(std::stoul(entry));
    }
  }
  const auto number = [](const std::string& name, const double fallback) {
    const auto value = environment(name);
    return value.has_value() ? std::stod(*value) : fallback;
  };
  settings.total_points = number("TOTAL_POINTS", settings.total_points);
  settings.repeats = static_cast<size_t>(number("REPEATS", 21.0));
  settings.warmups = static_cast<size_t>(number("WARMUPS", 3.0));
  settings.passes = static_cast<size_t>(number("PASSES", 3.0));
  settings.check = number("CHECK", 1.0) != 0.0;
  settings.output = environment("OUTPUT").value_or(settings.output);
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

// The largest difference of `results` from `expected`, relative to the
// largest magnitude of `expected` (NaN if any value is NaN)
double max_relative_difference(const Kokkos::DefaultExecutionSpace& exec,
                               const BatchedVariables<return_tags>& results,
                               const BatchedVariables<return_tags>& expected) {
  const auto a = results.view();
  const auto b = expected.view();
  const Kokkos::MDRangePolicy<Kokkos::Rank<3>> policy(
      exec, {0, 0, 0}, {a.extent(0), a.extent(1), a.extent(2)});
  double difference = 0.0;
  double magnitude = 0.0;
  Kokkos::parallel_reduce(
      "max difference", policy,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k,
                    double& result) {
        const double difference_here = Kokkos::abs(a(i, j, k) - b(i, j, k));
        result = Kokkos::isnan(difference_here)
                     ? difference_here
                     : Kokkos::max(result, difference_here);
      },
      Kokkos::Max<double>(difference));
  Kokkos::parallel_reduce(
      "max magnitude", policy,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k,
                    double& result) {
        const double magnitude_here = Kokkos::abs(b(i, j, k));
        result = Kokkos::isnan(magnitude_here)
                     ? magnitude_here
                     : Kokkos::max(result, magnitude_here);
      },
      Kokkos::Max<double>(magnitude));
  exec.fence();
  return difference / magnitude;
}

// The arguments of one element with random values in all `number_of_elements`
// elements of a batch on the device
BatchedVariables<argument_tags> make_batch(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<std::mt19937*> generator, const size_t number_of_points,
    const size_t number_of_elements) {
  BatchedVariables<argument_tags, Kokkos::HostSpace> host_element{
      number_of_points, 1};
  Variables<argument_tags> host_view{};
  set_data_ref_to_element(make_not_null(&host_view), host_element, 0);
  // Copied into the batch (moving would replace the reference)
  const auto element_arguments = make_arguments(generator, number_of_points);
  host_view = element_arguments;
  BatchedVariables<argument_tags> device_element{exec, number_of_points, 1};
  deep_copy(exec, make_not_null(&device_element), host_element);
  BatchedVariables<argument_tags> result{exec, number_of_points,
                                         number_of_elements};
  const auto source = device_element.view();
  const auto destination = result.view();
  Kokkos::parallel_for(
      "copy to all elements",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {destination.extent(0), destination.extent(1),
           destination.extent(2)}),
      KOKKOS_LAMBDA(const size_t point, const size_t component,
                    const size_t element) {
        destination(point, component, element) = source(point, component, 0);
      });
  exec.fence();
  return result;
}

void benchmark(const Settings& settings,
               const gsl::not_null<std::mt19937*> generator) {
  // NaNs and overflow in the synthetic data don't matter for the timing
  const ScopedFpeState disable_fpes{false};
  const Kokkos::DefaultExecutionSpace exec{};
  std::ofstream file{settings.output, std::ios::app};
  file << "pass,variant,points_per_element,elements,median_ms,"
          "lower_quartile_ms,upper_quartile_ms,minimum_ms,"
          "max_relative_difference\n";
  const size_t number_of_variants = variant_names.size();
  for (size_t pass = 0; pass < settings.passes; ++pass) {
    for (const size_t points : settings.points_per_element) {
      const auto elements = static_cast<size_t>(std::max(
          1.0,
          std::round(settings.total_points / static_cast<double>(points))));
      TimeDerivatives time_derivatives{};
      const auto arguments = make_batch(exec, generator, points, elements);
      std::vector<std::optional<BatchedVariables<return_tags>>> results(
          number_of_variants);
      for (size_t v = 0; v < number_of_variants; ++v) {
        if (settings.variants[v] or (settings.check and v == 0)) {
          results[v].emplace(exec, points, elements);
          time_derivatives.apply(v, exec, *results[v], arguments);
        }
      }
      std::vector<double> differences(number_of_variants, 0.0);
      if (settings.check) {
        for (size_t v = 1; v < number_of_variants; ++v) {
          if (settings.variants[v]) {
            differences[v] =
                max_relative_difference(exec, *results[v], *results[0]);
          }
        }
      }
      for (size_t v = 0; v < number_of_variants; ++v) {
        if (settings.variants[v]) {
          for (size_t w = 0; w < settings.warmups; ++w) {
            time_derivatives.apply(v, exec, *results[v], arguments);
          }
        }
      }
      exec.fence();
      std::vector<std::vector<double>> times(number_of_variants);
      for (size_t r = 0; r < settings.repeats; ++r) {
        for (size_t j = 0; j < number_of_variants; ++j) {
          const size_t v = (r + j) % number_of_variants;
          if (not settings.variants[v]) {
            continue;
          }
          const auto start = std::chrono::steady_clock::now();
          time_derivatives.apply(v, exec, *results[v], arguments);
          exec.fence();
          const auto stop = std::chrono::steady_clock::now();
          times[v].push_back(
              std::chrono::duration<double, std::milli>(stop - start).count());
        }
      }
      for (size_t v = 0; v < number_of_variants; ++v) {
        if (times[v].empty()) {
          continue;
        }
        const auto result = statistics(times[v]);
        file << pass << ',' << gsl::at(variant_names, v) << ',' << points << ','
             << elements << ',' << result.median << ',' << result.lower_quartile
             << ',' << result.upper_quartile << ',' << result.minimum << ','
             << differences[v] << '\n';
      }
      file.flush();
    }
  }
}
}  // namespace

// [[TimeOut, 10]]
SPECTRE_TEST_CASE("Unit.Evolution.Systems.Gh.TimeDerivativeTenex.Kokkos",
                  "[Unit][Evolution]") {
  MAKE_GENERATOR(generator);
  test_same_as_time_derivative(make_not_null(&generator));
  if (const auto settings = benchmark_settings(); settings.has_value()) {
    benchmark(*settings, make_not_null(&generator));
  }
}
