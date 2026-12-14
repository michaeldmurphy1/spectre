// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <cstdlib>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Gauges.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Harmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivative.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Factory.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/StdArrayHelpers.hpp"
#include "Utilities/TMPL.hpp"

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
               gh::Tags::ConstraintGamma2, Device::MeshVelocity,
               domain::Tags::Coordinates<dim, Frame::Inertial>>;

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

// The time derivative on the host, with its temporaries in `temps`
Variables<return_tags> apply_on_host(
    const gsl::not_null<Variables<Host::temporary_tags>*> temps,
    const Variables<argument_tags>& args, const bool moving_mesh,
    const gh::gauges::GaugeCondition& gauge_condition) {
  const size_t num_points = args.number_of_grid_points();
  Variables<return_tags> result{num_points};
  temps->initialize(num_points);
  const Mesh<dim> mesh{2, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
  const auto& inertial_coords =
      get<domain::Tags::Coordinates<dim, Frame::Inertial>>(args);
  const InverseJacobian<DataVector, dim, Frame::ElementLogical, Frame::Inertial>
      inverse_jacobian{num_points, 0.0};
  [&]<typename... TempTags>(tmpl::list<TempTags...> /*meta*/) {
    Host::apply(make_not_null(&get<tmpl::at_c<return_tags, 0>>(result)),
                make_not_null(&get<tmpl::at_c<return_tags, 1>>(result)),
                make_not_null(&get<tmpl::at_c<return_tags, 2>>(result)),
                make_not_null(&get<TempTags>(*temps))...,
                get<tmpl::at_c<argument_tags, 0>>(args),
                get<tmpl::at_c<argument_tags, 1>>(args),
                get<tmpl::at_c<argument_tags, 2>>(args),
                get<Device::spacetime_metric_tag>(args),
                get<Device::pi_tag>(args), get<Device::phi_tag>(args),
                get<gh::Tags::ConstraintGamma0>(args),
                get<gh::Tags::ConstraintGamma1>(args),
                get<gh::Tags::ConstraintGamma2>(args), gauge_condition, mesh,
                0.0, inertial_coords, inverse_jacobian,
                moving_mesh ? std::optional{get<Device::MeshVelocity>(args)}
                            : std::nullopt);
  }(Host::temporary_tags{});
  if (moving_mesh) {
    // The advection term that the evolution loop adds on the host
    const auto& mesh_velocity = get<Device::MeshVelocity>(args);
    tmpl::for_each<return_tags>([&](auto dt_tag_v) {
      using DtTag = tmpl::type_from<decltype(dt_tag_v)>;
      using deriv_tag = Device::deriv<typename DtTag::tag>;
      auto& dt_var = get<DtTag>(result);
      const auto& d_var = get<deriv_tag>(args);
      for (size_t i = 0; i < dt_var.size(); ++i) {
        const auto tensor_index = dt_var.get_tensor_index(i);
        for (size_t j = 0; j < dim; ++j) {
          dt_var[i] +=
              mesh_velocity.get(j) * d_var.get(prepend(tensor_index, j));
        }
      }
    });
  }
  return result;
}

// The `results` and `arguments` are `PatchVariables` (element-major) or the
// `views` of a `FlatBatch` (component-major), which both give the tensors of
// component views with `get<Tags::PatchView<Tag>>`
template <typename Results, typename Arguments>
void apply_on_device(const gsl::not_null<Device*> time_derivative,
                     const Kokkos::DefaultExecutionSpace& exec,
                     const Results& results, const Arguments& arguments,
                     const bool moving_mesh,
                     const std::optional<gh::gauges::DampedHarmonicOnDevice>&
                         gauge = std::nullopt) {
  const auto arg = [&arguments]<typename Tag>(Tag /*meta*/) -> const auto& {
    return get<::Tags::PatchView<Tag>>(arguments);
  };
  time_derivative->apply(
      exec, get<::Tags::PatchView<tmpl::at_c<return_tags, 0>>>(results),
      get<::Tags::PatchView<tmpl::at_c<return_tags, 1>>>(results),
      get<::Tags::PatchView<tmpl::at_c<return_tags, 2>>>(results),
      arg(tmpl::at_c<argument_tags, 0>{}), arg(tmpl::at_c<argument_tags, 1>{}),
      arg(tmpl::at_c<argument_tags, 2>{}), arg(Device::spacetime_metric_tag{}),
      arg(Device::pi_tag{}), arg(Device::phi_tag{}),
      arg(gh::Tags::ConstraintGamma0{}), arg(gh::Tags::ConstraintGamma1{}),
      arg(gh::Tags::ConstraintGamma2{}),
      moving_mesh ? std::optional{arg(Device::MeshVelocity{})} : std::nullopt,
      gauge,
      gauge.has_value()
          ? std::optional{arg(
                domain::Tags::Coordinates<dim, Frame::Inertial>{})}
          : std::nullopt);
}

// The device time derivative agrees with `gh::TimeDerivative` with the
// `gauge_condition`, for several elements with different data
void test_same_as_time_derivative(
    const gsl::not_null<std::mt19937*> generator, const bool moving_mesh,
    const gh::gauges::GaugeCondition& gauge_condition) {
  CAPTURE(moving_mesh);
  CAPTURE(gauge_condition.is_harmonic());
  const auto gauge = gh::gauges::gauge_on_device(gauge_condition);
  const Kokkos::DefaultExecutionSpace exec{};
  const size_t number_of_points = 20;
  const size_t number_of_elements = 3;
  std::vector<Variables<argument_tags>> element_arguments{};
  PatchVariables<argument_tags, Kokkos::HostSpace> host_arguments{
      number_of_points, number_of_elements, PatchLayout::ElementMajor};
  for (size_t e = 0; e < number_of_elements; ++e) {
    element_arguments.push_back(make_arguments(generator, number_of_points));
    Variables<argument_tags> element{};
    set_data_ref_to_element(make_not_null(&element), host_arguments, e);
    element = element_arguments.back();
  }
  PatchVariables<argument_tags> arguments{exec, number_of_points,
                                          number_of_elements};
  deep_copy(exec, make_not_null(&arguments), host_arguments);
  const PatchVariables<return_tags> results{exec, number_of_points,
                                            number_of_elements};
  Device time_derivative{};
  // Twice, to check that the cache is reused
  for (size_t i = 0; i < 2; ++i) {
    apply_on_device(make_not_null(&time_derivative), exec, results, arguments,
                    moving_mesh, gauge);
  }
  PatchVariables<return_tags, Kokkos::HostSpace> host_results{
      number_of_points, number_of_elements, PatchLayout::ElementMajor};
  deep_copy(exec, make_not_null(&host_results), results);
  exec.fence();

  // The device code may use fused multiply-adds
  const Approx custom_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  for (size_t e = 0; e < number_of_elements; ++e) {
    Variables<return_tags> device_result{};
    set_data_ref_to_element(make_not_null(&device_result), host_results, e);
    Variables<Host::temporary_tags> temps{};
    const auto expected =
        apply_on_host(make_not_null(&temps), element_arguments[e], moving_mesh,
                      gauge_condition);
    CHECK_VARIABLES_CUSTOM_APPROX(device_result, expected, custom_approx);
  }
  if (gauge.has_value()) {
    // The gauge source function and its derivative, e.g. for the boundary
    // conditions
    PatchVariables<Device::gauge_cache_tags, Kokkos::HostSpace> host_gauge{
        number_of_points, number_of_elements, PatchLayout::ElementMajor};
    deep_copy(exec, make_not_null(&host_gauge), time_derivative.gauge_cache());
    exec.fence();
    for (size_t e = 0; e < number_of_elements; ++e) {
      Variables<Device::gauge_cache_tags> device_gauge{};
      set_data_ref_to_element(make_not_null(&device_gauge), host_gauge, e);
      Variables<Host::temporary_tags> temps{};
      apply_on_host(make_not_null(&temps), element_arguments[e], moving_mesh,
                    gauge_condition);
      CHECK_ITERABLE_CUSTOM_APPROX(
          (get<gh::Tags::GaugeH<DataVector, dim>>(device_gauge)),
          (get<gh::Tags::GaugeH<DataVector, dim>>(temps)), custom_approx);
      CHECK_ITERABLE_CUSTOM_APPROX(
          (get<gh::Tags::SpacetimeDerivGaugeH<DataVector, dim>>(device_gauge)),
          (get<gh::Tags::SpacetimeDerivGaugeH<DataVector, dim>>(temps)),
          custom_approx);
    }
  } else {
    CHECK(time_derivative.gauge_cache().number_of_elements() == 0);
  }
}

// Benchmarks of the time derivative on the device in two layouts of the
// batches of all elements. They only run when the test is run directly (ctest
// skips benchmarks), e.g.
//   Test_GeneralizedHarmonic "Unit.Evolution.Systems.Gh.TimeDerivative.Kokkos"
//     --benchmark-samples 20
// - element-major: `PatchVariables`, storage (point, component, element), so
//   the data of each element is contiguous;
// - flat (component-major): storage (point, element, component), so each
//   tensor component is contiguous over all points of all elements.
// In both, the points of a (component, element) pair are contiguous. The
// layouts differ in where warps cross element boundaries and in the stride
// between components. The time derivative's internal cache stays
// element-major in both.
// "copy" reads all arguments and writes all results with almost no arithmetic,
// which is the lower bound set by the memory bandwidth.
//
// The sizes have about 2.5M points each: (a) the FD elements of the BNS runs,
// 504 elements of 17^3 cells; (b) DG volumes, 7230 elements of 7^3 points;
// (c) DG faces, 50600 elements of 7^2 points. The environment variables
// `SPECTRE_LAYOUT_BENCHMARK_SIZES` (e.g. "ac"), `..._VARIANTS` (e.g. "static",
// of "static", "moving" and "copy") and `..._LAYOUTS` (e.g. "flat", of
// "element-major" and "flat") restrict which benchmarks run, e.g. for a
// profiler.
struct BenchmarkSize {
  std::string name;
  size_t number_of_elements;
  size_t number_of_points;
};

const std::vector<BenchmarkSize>& benchmark_sizes() {
  static const std::vector<BenchmarkSize> sizes{
      {"a", 504, size_t{17} * 17 * 17},
      {"b", 7230, size_t{7} * 7 * 7},
      {"c", 50600, size_t{7} * 7}};
  return sizes;
}

// Whether the environment variable `name` is unset or contains `value`
bool selected(const char* const name, const std::string& value) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const selection = std::getenv(name);
  return selection == nullptr or
         std::string{selection}.find(value) != std::string::npos;
}

// The batches of the `Tags` of all elements in the flat layout: the storage
// (point, element, component) and the component views (point, element) of
// each tensor
template <typename TagsList>
struct FlatBatch;

template <typename... Tags>
struct FlatBatch<tmpl::list<Tags...>> {
  Kokkos::View<double***, Kokkos::LayoutLeft> storage{};
  tuples::TaggedTuple<::Tags::PatchView<Tags>...> views{};

  FlatBatch() = default;
  FlatBatch(const Kokkos::DefaultExecutionSpace& exec,
            const size_t number_of_points, const size_t number_of_elements)
      : storage(
            Kokkos::view_alloc(exec, "FlatBatch"), number_of_points,
            number_of_elements,
            Variables<tmpl::list<Tags...>>::number_of_independent_components) {
    size_t component = 0;
    tmpl::for_each<tmpl::list<Tags...>>(
        [this, &component]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          auto& tensor = get<::Tags::PatchView<Tag>>(views);
          for (size_t i = 0; i < tensor.size(); ++i) {
            tensor[i] = Kokkos::subview(storage, Kokkos::ALL(), Kokkos::ALL(),
                                        component);
            ++component;
          }
        });
  }
};

struct BenchmarkData {
  PatchVariables<argument_tags> arguments{};
  PatchVariables<return_tags> results{};
  FlatBatch<argument_tags> flat_arguments{};
  FlatBatch<return_tags> flat_results{};
  Device time_derivative{};
};

// The same arguments in all elements, in both layouts
BenchmarkData make_benchmark_data(const BenchmarkSize& size) {
  const Kokkos::DefaultExecutionSpace exec{};
  BenchmarkData result{};
  MAKE_GENERATOR(generator);
  const auto element_arguments =
      make_arguments(make_not_null(&generator), size.number_of_points);
  PatchVariables<argument_tags, Kokkos::HostSpace> host_element{
      size.number_of_points, 1, PatchLayout::ElementMajor};
  Variables<argument_tags> host_view{};
  set_data_ref_to_element(make_not_null(&host_view), host_element, 0);
  host_view = element_arguments;
  PatchVariables<argument_tags> device_element{exec, size.number_of_points, 1};
  deep_copy(exec, make_not_null(&device_element), host_element);
  result.arguments = PatchVariables<argument_tags>{exec, size.number_of_points,
                                                   size.number_of_elements};
  const auto source = device_element.view();
  const auto destination = result.arguments.view();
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
  result.results = PatchVariables<return_tags>{exec, size.number_of_points,
                                               size.number_of_elements};
  result.flat_arguments = FlatBatch<argument_tags>{exec, size.number_of_points,
                                                   size.number_of_elements};
  result.flat_results = FlatBatch<return_tags>{exec, size.number_of_points,
                                               size.number_of_elements};
  const auto flat = result.flat_arguments.storage;
  Kokkos::parallel_for(
      "copy to the flat layout",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {destination.extent(0), destination.extent(1),
           destination.extent(2)}),
      KOKKOS_LAMBDA(const size_t point, const size_t component,
                    const size_t element) {
        flat(point, element, component) =
            destination(point, component, element);
      });
  exec.fence();
  return result;
}

// Sums all components of the `source` into every component of the
// `destination`, indexed (point, component, element) in the element-major
// layout and (point, element, component) in the flat layout, with the
// component loop inside each thread
template <bool Flat>
struct CopyKernel {
  Kokkos::View<double***, Kokkos::LayoutLeft> source;
  Kokkos::View<double***, Kokkos::LayoutLeft> destination;

  KOKKOS_FUNCTION static double& entry(
      const Kokkos::View<double***, Kokkos::LayoutLeft>& view,
      const size_t point, const size_t component, const size_t element) {
    if constexpr (Flat) {
      return view(point, element, component);
    } else {
      return view(point, component, element);
    }
  }

  KOKKOS_FUNCTION void operator()(const size_t point,
                                  const size_t element) const {
    double sum = 0.0;
    for (size_t i = 0; i < source.extent(Flat ? 2 : 1); ++i) {
      sum += entry(source, point, i, element);
    }
    for (size_t i = 0; i < destination.extent(Flat ? 2 : 1); ++i) {
      entry(destination, point, i, element) = sum;
    }
  }
};

template <bool Flat>
void copy_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutLeft>& source,
    const Kokkos::View<double***, Kokkos::LayoutLeft>& destination,
    const size_t number_of_points, const size_t number_of_elements) {
  Kokkos::parallel_for(
      "copy",
      Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
          exec, {0, 0}, {number_of_points, number_of_elements}),
      CopyKernel<Flat>{source, destination});
}

void benchmark_on_device() {
  // Catch's statistics of the samples can raise floating point exceptions
  const ScopedFpeState disable_fpes{false};
  // Made for each size by its first benchmark that runs (none run in ctest),
  // and freed before the next size and before Kokkos is finalized
  std::optional<std::pair<std::string, BenchmarkData>> benchmark_data_storage{};
  const auto benchmark_data =
      [&benchmark_data_storage](const BenchmarkSize& size) -> BenchmarkData& {
    if (not benchmark_data_storage.has_value() or
        benchmark_data_storage->first != size.name) {
      benchmark_data_storage.reset();
      benchmark_data_storage.emplace(size.name, make_benchmark_data(size));
    }
    return benchmark_data_storage->second;
  };
  for (const auto& size : benchmark_sizes()) {
    if (not selected("SPECTRE_LAYOUT_BENCHMARK_SIZES", size.name)) {
      continue;
    }
    const std::string elements =
        ", " + size.name + ": " + std::to_string(size.number_of_elements) +
        " elements of " + std::to_string(size.number_of_points) + " points, ";
    for (const bool flat : {false, true}) {
      const std::string layout = flat ? "flat" : "element-major";
      if (not selected("SPECTRE_LAYOUT_BENCHMARK_LAYOUTS", layout)) {
        continue;
      }
      const auto name = [&elements, &layout](const std::string& variant) {
        std::string result = variant;
        result += elements;
        result += layout;
        return result;
      };
      for (const bool moving_mesh : {false, true}) {
        if (not selected("SPECTRE_LAYOUT_BENCHMARK_VARIANTS",
                         moving_mesh ? "moving" : "static")) {
          continue;
        }
        BENCHMARK_ADVANCED(name(moving_mesh
                                    ? "GH time derivative, moving mesh"
                                    : "GH time derivative, static mesh"))
        (Catch::Benchmark::Chronometer meter) {
          const Kokkos::DefaultExecutionSpace exec{};
          auto& data = benchmark_data(size);
          const auto apply = [&]() {
            if (flat) {
              apply_on_device(make_not_null(&data.time_derivative), exec,
                              data.flat_results.views,
                              data.flat_arguments.views, moving_mesh);
            } else {
              apply_on_device(make_not_null(&data.time_derivative), exec,
                              data.results, data.arguments, moving_mesh);
            }
          };
          // Allocate the cache before measuring
          apply();
          exec.fence();
          meter.measure([&]() {
            apply();
            exec.fence();
          });
        };
      }
      if (not selected("SPECTRE_LAYOUT_BENCHMARK_VARIANTS", "copy")) {
        continue;
      }
      BENCHMARK_ADVANCED(name("copy"))
      (Catch::Benchmark::Chronometer meter) {
        const Kokkos::DefaultExecutionSpace exec{};
        auto& data = benchmark_data(size);
        meter.measure([&]() {
          if (flat) {
            copy_on_device<true>(
                exec, data.flat_arguments.storage, data.flat_results.storage,
                size.number_of_points, size.number_of_elements);
          } else {
            copy_on_device<false>(exec, data.arguments.view(),
                                  data.results.view(), size.number_of_points,
                                  size.number_of_elements);
          }
          exec.fence();
        });
      };
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Systems.Gh.TimeDerivative.Kokkos",
                  "[Unit][Evolution][Kokkos]") {
  MAKE_GENERATOR(generator);
  const gh::gauges::DampedHarmonic damped_harmonic{
      2.0, {{1.0, 0.5, 1.5}}, {{2, 3, 4}}};
  for (const bool moving_mesh : {false, true}) {
    test_same_as_time_derivative(make_not_null(&generator), moving_mesh,
                                 gh::gauges::Harmonic{});
    test_same_as_time_derivative(make_not_null(&generator), moving_mesh,
                                 damped_harmonic);
  }
  benchmark_on_device();
}
