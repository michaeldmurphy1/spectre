// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeferredPointwiseStatusKokkos.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/PointwiseStatus.hpp"
#include "DataStructures/Tags/MirrorView.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesKokkos.hpp"
#include "Helpers/DataStructures/CheckPointwiseOnDeviceKokkos.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"
#include "Utilities/TypeTraits/IsDeviceCapable.hpp"

namespace {
struct Vector : db::SimpleTag {
  using type = tnsr::I<DataVector, 3>;
};
struct Factor : db::SimpleTag {
  using type = double;
};
struct ScaledVector : db::SimpleTag {
  using type = tnsr::I<DataVector, 3>;
};
struct SquaredMagnitude : db::SimpleTag {
  using type = Scalar<DataVector>;
};
struct Untouched : db::SimpleTag {
  using type = Scalar<DataVector>;
};
struct Value : db::SimpleTag {
  using type = Scalar<DataVector>;
};
struct Clamped : db::SimpleTag {
  using type = Scalar<DataVector>;
};

// Also instantiated for `DataVector`, which is only used on the host
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType>
KOKKOS_FUNCTION void scale_and_square_impl(
    const gsl::not_null<tnsr::I<DataType, 3>*> scaled_vector,
    const gsl::not_null<Scalar<DataType>*> squared_magnitude,
    const tnsr::I<DataType, 3>& vector, const double factor) {
  ASSERT_DEVICE_CAPABLE(DataType);
  get(*squared_magnitude) = get<0>(vector) * get<0>(vector);
  for (size_t d = 0; d < 3; ++d) {
    scaled_vector->get(d) = factor * vector.get(d);
    if (d > 0) {
      get(*squared_magnitude) += vector.get(d) * vector.get(d);
    }
  }
}

// A pointwise function in the form that `apply_pointwise_on_device` expects
struct ScaleAndSquare {
  using return_tags = tmpl::list<ScaledVector, SquaredMagnitude>;
  using argument_tags = tmpl::list<Vector, Factor>;

  SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
  template <typename DataType>
  KOKKOS_FUNCTION static void apply(
      const gsl::not_null<tnsr::I<DataType, 3>*> scaled_vector,
      const gsl::not_null<Scalar<DataType>*> squared_magnitude,
      const tnsr::I<DataType, 3>& vector, const double factor) {
    ASSERT_DEVICE_CAPABLE(DataType);
    scale_and_square_impl(scaled_vector, squared_magnitude, vector, factor);
  }
};

// Same as `ScaleAndSquare`, but with a different factor for each element
struct ScaleAndSquarePerElement {
  using return_tags = tmpl::list<ScaledVector, SquaredMagnitude>;
  using argument_tags = tmpl::list<Vector, Tags::PerElement<Factor>>;

  KOKKOS_FUNCTION static void apply(
      const gsl::not_null<tnsr::I<double, 3>*> scaled_vector,
      const gsl::not_null<Scalar<double>*> squared_magnitude,
      const tnsr::I<double, 3>& vector, const double factor) {
    ScaleAndSquare::apply(scaled_vector, squared_magnitude, vector, factor);
  }
};

// A pointwise function that reports whether it changed anything
struct ClampToZero {
  using return_tags = tmpl::list<Clamped>;
  using argument_tags = tmpl::list<Value>;

  KOKKOS_FUNCTION static bool apply(
      const gsl::not_null<Scalar<double>*> clamped,
      const Scalar<double>& value) {
    const bool is_negative = get(value) < 0.0;
    get(*clamped) = is_negative ? 0.0 : get(value);
    return is_negative;
  }
};

// A pointwise function that can fail: takes the square root, flags values
// that are already 1 and fails for negative values
struct SquareRoot {
  using return_tags = tmpl::list<Clamped>;
  using argument_tags = tmpl::list<Value>;

  KOKKOS_FUNCTION static PointwiseStatus apply(
      const gsl::not_null<Scalar<double>*> root, const Scalar<double>& value) {
    if (get(value) < 0.0) {
      get(*root) = 0.0;
      return {.flag = false, .failed = true};
    }
    get(*root) = std::sqrt(get(value));
    return {.flag = get(value) == 1.0, .failed = false};
  }
};

// Like `SquareRoot`, but in place, and it overwrites the value also where it
// fails
struct SquareRootInPlace {
  using return_tags = tmpl::list<Value>;
  using argument_tags = tmpl::list<Value>;

  KOKKOS_FUNCTION static PointwiseStatus apply(
      const gsl::not_null<Scalar<double>*> root, const Scalar<double>& value) {
    if (get(value) < 0.0) {
      get(*root) = 0.0;
      return {.flag = false, .failed = true};
    }
    get(*root) = std::sqrt(get(value));
    return {.flag = false, .failed = false};
  }
};

tnsr::I<DataVector, 3> make_vector(const size_t num_points) {
  tnsr::I<DataVector, 3> vector{num_points};
  for (size_t d = 0; d < 3; ++d) {
    for (size_t i = 0; i < num_points; ++i) {
      vector.get(d)[i] = static_cast<double>(d + 3 * i);
    }
  }
  return vector;
}

void test_against_host() {
  TestHelpers::check_pointwise_on_device<ScaleAndSquare>(
      &ScaleAndSquare::apply<DataVector>, ScaleAndSquare::return_tags{},
      ScaleAndSquare::argument_tags{}, 10, -1.0, 1.0);
}

// Only the `ResultTags` of the `Variables` are written. Also runs the kernel
// on a non-default execution space instance (e.g. a separate CUDA stream).
void test_other_tags_and_instance() {
  const size_t num_points = 4;
  const auto vector = make_vector(num_points);
  const double factor = 2.0;

  Variables<tmpl::list<ScaledVector, Untouched, SquaredMagnitude>> results{
      num_points, -1.0};
  const auto exec = Kokkos::Experimental::partition_space(
      Kokkos::DefaultExecutionSpace{}, 1)[0];
  copy_and_apply_pointwise_on_device<ScaleAndSquare>(
      exec, make_not_null(&results), ScaleAndSquare::return_tags{},
      ScaleAndSquare::argument_tags{}, vector, factor);

  CHECK(get(get<Untouched>(results)) == DataVector(num_points, -1.0));
  // All values are small integers, so the results are exact
  for (size_t i = 0; i < num_points; ++i) {
    double squared_magnitude = 0.0;
    for (size_t d = 0; d < 3; ++d) {
      CHECK(get<ScaledVector>(results).get(d)[i] == factor * vector.get(d)[i]);
      squared_magnitude += vector.get(d)[i] * vector.get(d)[i];
    }
    CHECK(get(get<SquaredMagnitude>(results))[i] == squared_magnitude);
  }
}

// Data that stays on the device: the results of the first call are the
// arguments of the second, without copying them to the host in between.
void test_device_data() {
  const size_t num_points = 4;
  const auto vector = make_vector(num_points);
  const double factor = 2.0;
  const Kokkos::DefaultExecutionSpace exec{};

  const auto first_args =
      make_device_arguments<Vector, Factor>(exec, vector, factor);
  Variables<
      tmpl::list<Tags::MirrorView<ScaledVector>, Tags::MirrorView<Untouched>,
                 Tags::MirrorView<SquaredMagnitude>>>
      first_results{num_points};
  Kokkos::deep_copy(exec, first_results.view(), -1.0);
  apply_pointwise_on_device<ScaleAndSquare>(
      exec, make_not_null(&first_results), ScaleAndSquare::return_tags{},
      ScaleAndSquare::argument_tags{}, first_args);

  const auto second_args = make_device_arguments<Vector, Factor>(
      exec, get<Tags::MirrorView<ScaledVector>>(first_results), factor);
  Variables<tmpl::list<Tags::MirrorView<ScaledVector>,
                       Tags::MirrorView<SquaredMagnitude>>>
      second_results{num_points};
  apply_pointwise_on_device<ScaleAndSquare>(
      exec, make_not_null(&second_results), ScaleAndSquare::return_tags{},
      ScaleAndSquare::argument_tags{}, second_args);

  // Copied on the instance of the kernels, which orders the copies after them
  Variables<tmpl::list<ScaledVector, Untouched, SquaredMagnitude>>
      host_first_results{num_points};
  copy_to_host(exec, make_not_null(&host_first_results), first_results);
  Variables<tmpl::list<ScaledVector, SquaredMagnitude>> host_second_results{
      num_points};
  copy_to_host(exec, make_not_null(&host_second_results), second_results);

  CHECK(get(get<Untouched>(host_first_results)) ==
        DataVector(num_points, -1.0));
  // All values are small integers, so the results are exact
  for (size_t i = 0; i < num_points; ++i) {
    double squared_magnitude = 0.0;
    for (size_t d = 0; d < 3; ++d) {
      CHECK(get<ScaledVector>(host_first_results).get(d)[i] ==
            factor * vector.get(d)[i]);
      CHECK(get<ScaledVector>(host_second_results).get(d)[i] ==
            square(factor) * vector.get(d)[i]);
      squared_magnitude += square(factor * vector.get(d)[i]);
    }
    CHECK(get(get<SquaredMagnitude>(host_second_results))[i] ==
          squared_magnitude);
  }
}

// A batch of elements is computed in one kernel and gives the same results as
// computing each element on its own
void test_batch() {
  const size_t num_points = 4;
  const size_t num_elements = 3;
  const std::vector<double> factors{1.0, 2.0, 3.0};
  const Kokkos::DefaultExecutionSpace exec{};

  // The vectors of all elements, set on the host
  ElementMajorPatchVariables<tmpl::list<Vector>, Kokkos::HostSpace> host_vectors{
      num_points, num_elements};
  std::vector<tnsr::I<DataVector, 3>> vectors{};
  for (size_t e = 0; e < num_elements; ++e) {
    Variables<tmpl::list<Vector>> host_element{};
    set_data_ref_to_element(make_not_null(&host_element), host_vectors, e);
    for (size_t d = 0; d < 3; ++d) {
      for (size_t i = 0; i < num_points; ++i) {
        get<Vector>(host_element).get(d)[i] =
            static_cast<double>(d + 3 * i + 20 * e);
      }
    }
    vectors.push_back(get<Vector>(host_element));
  }
  PatchVariables<tmpl::list<Vector>> device_vectors{num_points, num_elements};
  deep_copy(exec, make_not_null(&device_vectors), host_vectors);

  PatchVariables<tmpl::list<ScaledVector, Untouched, SquaredMagnitude>> results{
      num_points, num_elements};
  Kokkos::deep_copy(exec, results.view(), -1.0);
  apply_pointwise_on_device<ScaleAndSquarePerElement>(
      exec, make_not_null(&results), ScaleAndSquarePerElement::return_tags{},
      ScaleAndSquarePerElement::argument_tags{},
      make_device_arguments<Vector, Tags::PerElement<Factor>>(
          exec, get<Tags::PatchView<Vector>>(device_vectors), factors));

  for (size_t e = 0; e < num_elements; ++e) {
    CAPTURE(e);
    Variables<tmpl::list<ScaledVector, Untouched, SquaredMagnitude>>
        batch_results{};
    copy_element_to_host(exec, make_not_null(&batch_results), results, e);
    Variables<tmpl::list<ScaledVector, SquaredMagnitude>> expected{num_points};
    copy_and_apply_pointwise_on_device<ScaleAndSquare>(
        make_not_null(&expected), ScaleAndSquare::return_tags{},
        ScaleAndSquare::argument_tags{}, vectors[e], factors[e]);
    CHECK(get(get<Untouched>(batch_results)) == DataVector(num_points, -1.0));
    CHECK(get<ScaledVector>(batch_results) == get<ScaledVector>(expected));
    CHECK(get<SquaredMagnitude>(batch_results) ==
          get<SquaredMagnitude>(expected));
  }
}

// Functions that return a `bool` report whether they returned `true` at any
// grid point
void test_reduction() {
  Variables<tmpl::list<Clamped>> results{4};
  Scalar<DataVector> value{DataVector{1.0, 2.0, 3.0, 4.0}};
  CHECK_FALSE(copy_and_apply_pointwise_on_device<ClampToZero>(
      make_not_null(&results), ClampToZero::return_tags{},
      ClampToZero::argument_tags{}, value));
  CHECK(get(get<Clamped>(results)) == get(value));

  get(value)[2] = -3.0;
  CHECK(copy_and_apply_pointwise_on_device<ClampToZero>(
      make_not_null(&results), ClampToZero::return_tags{},
      ClampToZero::argument_tags{}, value));
  CHECK(get(get<Clamped>(results)) == DataVector{1.0, 2.0, 0.0, 4.0});

  // Functions that return a `PointwiseStatus` report the number of failures
  // and the first failure
  Scalar<DataVector> squares{DataVector{4.0, 9.0, 16.0, 25.0}};
  auto summary = copy_and_apply_pointwise_on_device<SquareRoot>(
      make_not_null(&results), SquareRoot::return_tags{},
      SquareRoot::argument_tags{}, squares);
  static_assert(std::is_same_v<decltype(summary), PointwiseStatusSummary>);
  CHECK_FALSE(summary.any_flag);
  CHECK(summary.number_of_failures == 0);
  CHECK(get(get<Clamped>(results)) == DataVector{2.0, 3.0, 4.0, 5.0});
  get(squares)[0] = 1.0;
  get(squares)[1] = -9.0;
  get(squares)[3] = -25.0;
  summary = copy_and_apply_pointwise_on_device<SquareRoot>(
      make_not_null(&results), SquareRoot::return_tags{},
      SquareRoot::argument_tags{}, squares);
  CHECK(summary.any_flag);
  CHECK(summary.number_of_failures == 2);
  CHECK(summary.first_failed_grid_point == 1);
  CHECK(summary.first_failed_element == 0);
  CHECK(get(get<Clamped>(results)) == DataVector{1.0, 0.0, 4.0, 0.0});

  // The first failure in a batch is in the element with the smallest index
  const size_t num_points = 3;
  const size_t num_elements = 4;
  const ElementMajorPatchVariables<tmpl::list<Value>> host_values{num_points,
                                                         num_elements};
  for (size_t e = 0; e < num_elements; ++e) {
    for (size_t i = 0; i < num_points; ++i) {
      // Negative at grid point 0 of element 3 and grid point 2 of element 1
      get(get<Tags::PatchView<Value, Kokkos::HostSpace>>(host_values))(i, e) =
          (e == 3 and i == 0) or (e == 1 and i == 2) ? -1.0 : 4.0;
    }
  }
  const Kokkos::DefaultExecutionSpace exec{};
  // With the flat layout the kernel indexes all grid points as one element,
  // with the element-major layout it splits the index into grid point and
  // element; both report the failures by grid point and element
  const auto check_layout = [&]<PatchLayout Layout>() {
    CAPTURE(Layout);
    PatchVariablesWithLayout<tmpl::list<Value>,
                             Kokkos::DefaultExecutionSpace::memory_space,
                             Layout>
        device_values{exec, num_points, num_elements};
    deep_copy(exec, make_not_null(&device_values), host_values);
    // With another tensor, the components aren't contiguous over the elements
    // in the element-major layout
    PatchVariablesWithLayout<tmpl::list<Clamped, Untouched>,
                             Kokkos::DefaultExecutionSpace::memory_space,
                             Layout>
        batch_results{exec, num_points, num_elements};
    const auto args = make_device_arguments<Value>(
        exec, get<Tags::PatchView<Value>>(device_values));
    CHECK(ApplyPointwiseOnDevice_detail::can_index_as_one_element(
              tuples::TaggedTuple<Tags::PatchView<Clamped>>{
                  get<Tags::PatchView<Clamped>>(batch_results)},
              tmpl::list<Value>{}, args) == (Layout == PatchLayout::Flat));
    const auto batch_summary = apply_pointwise_on_device<SquareRoot>(
        exec, make_not_null(&batch_results), SquareRoot::return_tags{},
        SquareRoot::argument_tags{}, args);
    CHECK_FALSE(batch_summary.any_flag);
    CHECK(batch_summary.number_of_failures == 2);
    CHECK(batch_summary.first_failed_grid_point == 2);
    CHECK(batch_summary.first_failed_element == 1);
    const auto host_results = create_host_copy(batch_results);
    for (size_t e = 0; e < num_elements; ++e) {
      for (size_t i = 0; i < num_points; ++i) {
        CHECK(host_results.view()(i, 0, e) ==
              ((e == 3 and i == 0) or (e == 1 and i == 2) ? 0.0 : 2.0));
      }
    }
  };
  check_layout.template operator()<PatchLayout::Flat>();
  check_layout.template operator()<PatchLayout::ElementMajor>();
}

// A `DeferredPointwiseStatus` accumulates the failures of several kernels
// without waiting for them, and saves the arguments at one failed grid point
template <PatchLayout Layout>
void test_deferred_status() {
  CAPTURE(Layout);
  using Space = Kokkos::DefaultExecutionSpace::memory_space;
  const size_t num_points = 3;
  const size_t num_elements = 4;
  const Kokkos::DefaultExecutionSpace exec{};
  const ElementMajorPatchVariables<tmpl::list<Value>> host_values{num_points,
                                                         num_elements};
  const auto value_at = [](const size_t i, const size_t e) {
    // Negative at grid point 0 of element 3 and grid point 2 of element 1, and
    // 1 (flagged) at grid point 1 of element 2
    if ((e == 3 and i == 0) or (e == 1 and i == 2)) {
      return -1.0 - static_cast<double>(i + 10 * e);
    }
    return e == 2 and i == 1 ? 1.0 : 4.0;
  };
  for (size_t e = 0; e < num_elements; ++e) {
    for (size_t i = 0; i < num_points; ++i) {
      get(get<Tags::PatchView<Value, Kokkos::HostSpace>>(host_values))(i, e) =
          value_at(i, e);
    }
  }
  PatchVariablesWithLayout<tmpl::list<Value>, Space, Layout> device_values{
      exec, num_points, num_elements};
  deep_copy(exec, make_not_null(&device_values), host_values);
  // With another tensor, the components aren't contiguous over the elements
  // in the element-major layout
  PatchVariablesWithLayout<tmpl::list<Clamped, Untouched>, Space, Layout>
      results{exec, num_points, num_elements};
  const auto args = make_device_arguments<Value>(
      exec, get<Tags::PatchView<Value>>(device_values));

  DeferredPointwiseStatus<tmpl::list<Value>> status{exec};
  static_assert(DeferredPointwiseStatus<tmpl::list<Value>>::snapshot_size == 1);
  status.reset(exec);
  // Twice, so the failures accumulate
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    apply_pointwise_on_device<SquareRoot>(
        exec, make_not_null(&results), make_not_null(&status),
        SquareRoot::return_tags{}, SquareRoot::argument_tags{}, args);
  }
  status.copy_to_host(exec);
  exec.fence();
  CHECK(status.failed());
  const PointwiseStatusSummary summary = status.summary();
  CHECK(summary.any_flag);
  CHECK(summary.number_of_failures == 4);
  // Either failure may be recorded, with its argument
  const size_t i = summary.first_failed_grid_point;
  const size_t e = summary.first_failed_element;
  CHECK(((e == 3 and i == 0) or (e == 1 and i == 2)));
  CHECK(get(get<Tags::AtIndex<Value>>(status.snapshot())) == value_at(i, e));
  // The results are those of the function
  ElementMajorPatchVariables<tmpl::list<Clamped, Untouched>> host_results{
      num_points, num_elements};
  deep_copy(exec, make_not_null(&host_results), results);
  exec.fence();
  for (size_t elem = 0; elem < num_elements; ++elem) {
    for (size_t point = 0; point < num_points; ++point) {
      const double value = value_at(point, elem);
      CHECK(get(get<Tags::PatchView<Clamped, Kokkos::HostSpace>>(host_results))(
                point, elem) == (value < 0.0 ? 0.0 : std::sqrt(value)));
    }
  }

  // After a reset there are no failures
  status.reset(exec);
  status.copy_to_host(exec);
  exec.fence();
  CHECK_FALSE(status.failed());
  CHECK_FALSE(status.summary().any_flag);
}

// The snapshot of a deferred status holds the value that failed also if the
// function updates it in place and overwrites it where it fails
void test_deferred_status_in_place() {
  const Kokkos::DefaultExecutionSpace exec{};
  ElementMajorPatchVariables<tmpl::list<Value>, Kokkos::HostSpace> host_values{
      2, 1};
  get(get<Tags::PatchView<Value, Kokkos::HostSpace>>(host_values))(0, 0) = 4.0;
  get(get<Tags::PatchView<Value, Kokkos::HostSpace>>(host_values))(1, 0) = -3.0;
  PatchVariables<tmpl::list<Value>> values{exec, 2, 1};
  deep_copy(exec, make_not_null(&values), host_values);
  DeferredPointwiseStatus<tmpl::list<Value>> status{exec};
  status.reset(exec);
  apply_pointwise_on_device<SquareRootInPlace>(
      exec, make_not_null(&values), make_not_null(&status),
      SquareRootInPlace::return_tags{}, SquareRootInPlace::argument_tags{},
      make_device_arguments<Value>(exec, get<Tags::PatchView<Value>>(values)));
  status.copy_to_host(exec);
  deep_copy(exec, make_not_null(&host_values), values);
  exec.fence();
  CHECK(status.summary().number_of_failures == 1);
  CHECK(status.summary().first_failed_grid_point == 1);
  CHECK(get(get<Tags::AtIndex<Value>>(status.snapshot())) == -3.0);
  // The function overwrote the value
  CHECK(get(get<Tags::PatchView<Value, Kokkos::HostSpace>>(host_values))(
            1, 0) == 0.0);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.DataStructures.ApplyPointwiseOnDevice",
                  "[DataStructures][Unit][Kokkos]") {
  test_against_host();
  test_other_tags_and_instance();
  test_device_data();
  test_batch();
  test_reduction();
  test_deferred_status<PatchLayout::Flat>();
  test_deferred_status<PatchLayout::ElementMajor>();
  test_deferred_status_in_place();
}
