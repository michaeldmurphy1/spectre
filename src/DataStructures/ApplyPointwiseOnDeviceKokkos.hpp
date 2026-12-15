// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "DataStructures/DeferredPointwiseStatusKokkos.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/PointwiseStatus.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ExecutionSpaceKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tags/MirrorView.hpp"
#include "DataStructures/VariablesKokkos.hpp"

namespace ApplyPointwiseOnDevice_detail {
// The value reduced over all grid points for functions that return a
// `PointwiseStatus`. `first_failure` is the flat index (see `Functor`) of the
// first failure, which is the largest `size_t` if there are none.
struct StatusValue {
  bool any_flag;
  size_t number_of_failures;
  size_t first_failure;
};

// Kokkos reducer for `StatusValue`
struct StatusReducer {
  using reducer = StatusReducer;
  using value_type = StatusValue;
  using result_view_type =
      Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;

  explicit StatusReducer(value_type& value) : value_(&value) {}

  KOKKOS_FUNCTION void join(value_type& dest, const value_type& src) const {
    dest.any_flag = dest.any_flag or src.any_flag;
    dest.number_of_failures += src.number_of_failures;
    if (src.first_failure < dest.first_failure) {
      dest.first_failure = src.first_failure;
    }
  }
  KOKKOS_FUNCTION void init(value_type& value) const {
    value.any_flag = false;
    value.number_of_failures = 0;
    value.first_failure = std::numeric_limits<size_t>::max();
  }
  KOKKOS_FUNCTION value_type& reference() const { return *value_.data(); }
  KOKKOS_FUNCTION result_view_type view() const { return value_; }
  KOKKOS_FUNCTION bool references_scalar() const { return true; }

 private:
  result_view_type value_;
};

// The default of `Functor::apply_at`'s `before_storing`
struct DoNothing {
  template <typename T>
  KOKKOS_FUNCTION void operator()(const T& /*status*/) const {}
};

// Kokkos functor that calls `Function::apply` at every grid point of every
// element of a batch. The members are exactly the data that is copied to the
// device.
template <typename Function, typename ResultTags, typename ArgsTags>
struct Functor;

template <typename Function, typename... ResultTags, typename... ArgsTags>
struct Functor<Function, tmpl::list<ResultTags...>, tmpl::list<ArgsTags...>> {
  // Returns what `Function::apply` returns (`void`, `bool` or
  // `PointwiseStatus`) at grid point `i` of element `e`. If it returns
  // something, `before_storing` is called with it before the results are
  // stored, while the arguments still hold the values the function got, also
  // for results that are updated in place.
  template <typename BeforeStoring = DoNothing>
  KOKKOS_FUNCTION auto apply_at(
      const size_t i, const size_t e,
      const BeforeStoring& before_storing = BeforeStoring{}) const {
    // Results at this grid point, on the stack of this thread. Results that
    // the function doesn't set are NaN, as on the host.
    tuples::TaggedTuple<::Tags::AtIndex<ResultTags>...> results_i{};
#ifdef SPECTRE_NAN_INIT
    (..., [](auto& result) {
      for (double& component : result) {
        component = std::numeric_limits<double>::signaling_NaN();
      }
    }(get<::Tags::AtIndex<ResultTags>>(results_i)));
#endif  // SPECTRE_NAN_INIT
    const auto set_results = [this, &results_i, i, e]() {
      (...,
       set_at_index(make_not_null(&get<::Tags::PatchView<ResultTags>>(results)),
                    get<::Tags::AtIndex<ResultTags>>(results_i), i, e));
    };
    if constexpr (std::is_void_v<return_type>) {
      Function::apply(
          make_not_null(&get<::Tags::AtIndex<ResultTags>>(results_i))...,
          device_argument_at_index<ArgsTags>(args, i, e)...);
      set_results();
    } else {
      const return_type result = Function::apply(
          make_not_null(&get<::Tags::AtIndex<ResultTags>>(results_i))...,
          device_argument_at_index<ArgsTags>(args, i, e)...);
      before_storing(result);
      set_results();
      return result;
    }
  }

  // The flat index `k` runs over the grid points of each element in turn, so
  // consecutive threads access consecutive grid points. The views are indexed
  // by the grid point and element of `k`, or by `k` and 0 if they hold all
  // grid points as a single element (see `all_points_as_one_element`).
  KOKKOS_FUNCTION Kokkos::pair<size_t, size_t> view_indices(
      const size_t k) const {
    if (all_points_as_one_element) {
      return {k, 0};
    }
    return {k % number_of_grid_points, k / number_of_grid_points};
  }

  // For `Kokkos::parallel_for`
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const auto indices = view_indices(k);
    const size_t i = indices.first;
    const size_t e = indices.second;
    apply_at(i, e);
  }

  // For `Kokkos::parallel_reduce` with `Kokkos::LOr`
  KOKKOS_FUNCTION void operator()(const size_t k, bool& result) const {
    const auto indices = view_indices(k);
    const size_t i = indices.first;
    const size_t e = indices.second;
    if (apply_at(i, e)) {
      result = true;
    }
  }

  // For `Kokkos::parallel_reduce` with `StatusReducer`
  KOKKOS_FUNCTION void operator()(const size_t k, StatusValue& result) const {
    const auto indices = view_indices(k);
    const size_t i = indices.first;
    const size_t e = indices.second;
    const PointwiseStatus status = apply_at(i, e);
    if (status.flag) {
      result.any_flag = true;
    }
    if (status.failed) {
      ++result.number_of_failures;
      if (k < result.first_failure) {
        result.first_failure = k;
      }
    }
  }

  using return_type = decltype(Function::apply(
      std::declval<
          gsl::not_null<typename ::Tags::AtIndex<ResultTags>::type*>>()...,
      device_argument_at_index<ArgsTags>(
          std::declval<const DeviceArguments<ArgsTags...>&>(), 0, 0)...));
  static_assert(std::is_void_v<return_type> or
                    std::is_same_v<return_type, bool> or
                    std::is_same_v<return_type, PointwiseStatus>,
                "Function::apply must return void, bool or PointwiseStatus");

  tuples::TaggedTuple<::Tags::PatchView<ResultTags>...> results;
  DeviceArguments<ArgsTags...> args;
  // The grid points of each element, also with `all_points_as_one_element`
  size_t number_of_grid_points;
  // Whether the views of `results` and `args` hold all grid points of all
  // elements as a single element, so `k` indexes them without dividing
  bool all_points_as_one_element = false;
};

// Kokkos functor that calls `Function::apply` at every grid point like
// `Functor`, and records its `PointwiseStatus` in a `DeferredPointwiseStatus`
template <typename Functor, typename SnapshotTags>
struct DeferredStatusFunctor;

template <typename Functor, typename... SnapshotTags>
struct DeferredStatusFunctor<Functor, tmpl::list<SnapshotTags...>> {
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const auto indices = functor.view_indices(k);
    const size_t i = indices.first;
    const size_t e = indices.second;
    // The snapshot of a failure is taken before the results are stored, so it
    // holds the values that failed also if results are updated in place
    const PointwiseStatus status =
        functor.apply_at(i, e, [this, i, e, k](const PointwiseStatus& result) {
          if (not result.failed or
              Kokkos::atomic_compare_exchange(&record().claimed, 0, 1) != 0) {
            return;
          }
          record().grid_point = k % functor.number_of_grid_points;
          record().element = k / functor.number_of_grid_points;
          size_t offset = 0;
          const auto save = [this, &offset](const auto& tensor) {
            for (size_t c = 0; c < tensor.size(); ++c) {
              snapshot(offset + c) = tensor[c];
            }
            offset += tensor.size();
          };
          (save(device_argument_at_index<SnapshotTags>(functor.args, i, e)),
           ...);
        });
    if (status.flag) {
      Kokkos::atomic_store(&record().any_flag, 1);
    }
    if (status.failed) {
      Kokkos::atomic_inc(&record().number_of_failures);
    }
  }

  Functor functor;
  Kokkos::View<DeferredPointwiseStatus_detail::Record> record;
  Kokkos::View<double*> snapshot;
};

// Whether the batch tensors of `results` and `args` can be indexed as a single
// element of all grid points: no argument has a value per element, and each
// tensor component is contiguous over the grid points of all elements, as in
// the `PatchLayout::Flat` layout
template <typename... ResultTags, typename... ArgsTags>
bool can_index_as_one_element(
    const tuples::TaggedTuple<::Tags::PatchView<ResultTags>...>& results,
    tmpl::list<ArgsTags...> /*meta*/,
    const DeviceArguments<ArgsTags...>& args) {
  if constexpr ((DeviceArguments_detail::is_per_element<ArgsTags>::value or
                 ...)) {
    (void)results;
    (void)args;
    return false;
  } else {
    const auto contiguous = [](const auto& tensor) {
      for (const auto& component : tensor) {
        if (component.stride(0) != 1 or
            (component.extent(1) > 1 and
             component.stride(1) != component.extent(0))) {
          return false;
        }
      }
      return true;
    };
    const auto argument_contiguous = [&args, &contiguous]<typename Tag>(
                                         tmpl::type_<Tag> /*meta*/) {
      if constexpr (DeviceArguments_detail::is_tensor_v<Tag>) {
        return contiguous(get<::Tags::PatchView<Tag>>(args));
      } else {
        return true;
      }
    };
    return (... and contiguous(get<::Tags::PatchView<ResultTags>>(results))) and
           (... and argument_contiguous(tmpl::type_<ArgsTags>{}));
  }
}

// The batch tensor, whose components are contiguous over the grid points of
// all elements, as a single element of all grid points
template <typename BatchTensor>
BatchTensor as_one_element(const BatchTensor& tensor) {
  BatchTensor result{};
  for (size_t component = 0; component < tensor.size(); ++component) {
    const size_t size =
        tensor[component].extent(0) * tensor[component].extent(1);
    result[component] = typename BatchTensor::type{
        tensor[component].data(), Kokkos::LayoutStride(size, 1, 1, size)};
  }
  return result;
}

// The `Functor` over the batch `results` with the `args`, which index all grid
// points as a single element if they can (see `can_index_as_one_element`)
template <typename Function, typename... ResultTags, typename... ArgsTags>
auto make_functor(tuples::TaggedTuple<::Tags::PatchView<ResultTags>...> results,
                  tmpl::list<ArgsTags...> args_tags,
                  const DeviceArguments<ArgsTags...>& args,
                  const size_t number_of_grid_points) {
  using FunctorType =
      Functor<Function, tmpl::list<ResultTags...>, tmpl::list<ArgsTags...>>;
  if (not can_index_as_one_element(results, args_tags, args)) {
    return FunctorType{std::move(results), args, number_of_grid_points};
  }
  return FunctorType{
      tuples::TaggedTuple<::Tags::PatchView<ResultTags>...>{as_one_element(
          get<::Tags::PatchView<ResultTags>>(results))...},
      DeviceArguments<ArgsTags...>{[&args]<typename Tag>(
                                       tmpl::type_<Tag> /*meta*/) {
        if constexpr (DeviceArguments_detail::is_tensor_v<Tag>) {
          return as_one_element(get<::Tags::PatchView<Tag>>(args));
        } else {
          return get<device_argument_tag<Tag>>(args);
        }
      }(tmpl::type_<ArgsTags>{})...},
      number_of_grid_points, true};
}

// Launches the `Functor` over the batch `results`
template <typename Function, typename ExecSpace, typename... ResultTags,
          typename... ArgsTags>
auto apply_on_batch(
    const ExecSpace& exec,
    tuples::TaggedTuple<::Tags::PatchView<ResultTags>...> results,
    const size_t number_of_grid_points, const size_t number_of_elements,
    tmpl::list<ArgsTags...> /*meta*/,
    const DeviceArguments<ArgsTags...>& args) {
#ifdef SPECTRE_DEBUG
  tmpl::for_each<tmpl::list<ArgsTags...>>([&args, number_of_grid_points,
                                           number_of_elements](auto tag_v) {
    using Tag = tmpl::type_from<decltype(tag_v)>;
    if constexpr (DeviceArguments_detail::is_tensor_v<Tag>) {
      for (const auto& component : get<::Tags::PatchView<Tag>>(args)) {
        ASSERT(component.extent(0) == number_of_grid_points and
                   component.extent(1) == number_of_elements,
               "The argument " << pretty_type::get_name<Tag>() << " has "
                               << component.extent(0) << " grid points and "
                               << component.extent(1)
                               << " elements, but the results have "
                               << number_of_grid_points << " grid points and "
                               << number_of_elements << " elements");
      }
    } else if constexpr (DeviceArguments_detail::is_per_element<Tag>::value) {
      const auto& values = get<device_argument_tag<Tag>>(args);
      ASSERT(values.extent(0) == number_of_elements,
             "The argument "
                 << pretty_type::get_name<Tag>() << " has " << values.extent(0)
                 << " values, but the results have " << number_of_elements
                 << " elements");
    }
  });
#endif  // SPECTRE_DEBUG
  // The functor holds the views of the results (not copies of the data), so
  // the kernel writes directly into `results`
  const auto functor =
      make_functor<Function>(std::move(results), tmpl::list<ArgsTags...>{},
                             args, number_of_grid_points);
  const Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<size_t>> policy(
      exec, 0, number_of_grid_points * number_of_elements);
  using return_type = typename decltype(functor)::return_type;
  // The name of the kernel for profiling tools, built once
  static const std::string label =
      "apply_pointwise_on_device<" + pretty_type::short_name<Function>() + ">";
  if constexpr (std::is_void_v<return_type>) {
    Kokkos::parallel_for(label, policy, functor);
  } else if constexpr (std::is_same_v<return_type, bool>) {
    bool result = false;
    Kokkos::parallel_reduce(label, policy, functor, Kokkos::LOr<bool>(result));
    return result;
  } else {
    StatusValue result{};
    Kokkos::parallel_reduce(label, policy, functor, StatusReducer(result));
    PointwiseStatusSummary summary{result.any_flag, result.number_of_failures,
                                   0, 0};
    if (result.number_of_failures > 0) {
      summary.first_failed_grid_point =
          result.first_failure % number_of_grid_points;
      summary.first_failed_element =
          result.first_failure / number_of_grid_points;
    }
    return summary;
  }
}

// Launches the `DeferredStatusFunctor` over the batch `results`
template <typename Function, typename ExecSpace, typename... ResultTags,
          typename... ArgsTags, typename SnapshotTags>
void apply_on_batch_with_deferred_status(
    const ExecSpace& exec,
    tuples::TaggedTuple<::Tags::PatchView<ResultTags>...> results,
    const size_t number_of_grid_points, const size_t number_of_elements,
    tmpl::list<ArgsTags...> /*meta*/, const DeviceArguments<ArgsTags...>& args,
    const DeferredPointwiseStatus<SnapshotTags>& status) {
  using FunctorType =
      Functor<Function, tmpl::list<ResultTags...>, tmpl::list<ArgsTags...>>;
  static_assert(
      std::is_same_v<typename FunctorType::return_type, PointwiseStatus>,
      "Only functions that return a PointwiseStatus can record it "
      "in a DeferredPointwiseStatus.");
  static_assert(
      tmpl::all<SnapshotTags, tmpl::bind<tmpl::list_contains,
                                         tmpl::pin<tmpl::list<ArgsTags...>>,
                                         tmpl::_1>>::value,
      "The snapshot tags must be arguments of the function.");
  ASSERT(status.is_allocated(), "The DeferredPointwiseStatus isn't allocated.");
  const DeferredStatusFunctor<FunctorType, SnapshotTags> functor{
      make_functor<Function>(std::move(results), tmpl::list<ArgsTags...>{},
                             args, number_of_grid_points),
      status.record(), status.snapshot_values()};
  const Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<size_t>> policy(
      exec, 0, number_of_grid_points * number_of_elements);
  static const std::string label =
      "apply_pointwise_on_device<" + pretty_type::short_name<Function>() + ">";
  Kokkos::parallel_for(label, policy, functor);
}

// Enqueue the copy of the device tensor into the (already allocated) host
// tensor on `exec`
template <typename Tag, typename ExecSpace>
void copy_result_to_host(
    const ExecSpace& exec, const gsl::not_null<typename Tag::type*> host_tensor,
    const typename ::Tags::MirrorView<Tag>::type& device_tensor) {
  using HostUnmanaged =
      Kokkos::View<typename Tag::type::type::value_type*, Kokkos::HostSpace,
                   Kokkos::MemoryUnmanaged>;
  for (size_t i = 0; i < host_tensor->size(); ++i) {
    HostUnmanaged host_view((*host_tensor)[i].data(), (*host_tensor)[i].size());
    Kokkos::deep_copy(exec, host_view, device_tensor[i]);
  }
}
}  // namespace ApplyPointwiseOnDevice_detail

/// @{
/*!
 * \brief Call the pointwise function `Function::apply` at every grid point of
 * data that is already in device memory.
 *
 * `Function::apply` must be a `KOKKOS_FUNCTION` that takes
 * `gsl::not_null<Tensor<double>*>` results (the `ResultTags`) followed by the
 * arguments at a grid point (the `ArgsTags`, see `device_argument_at_index`).
 * The `results` are either
 * - a `PatchVariables` of a batch of elements, in which case the function is
 *   called at every grid point of every element in a single kernel and the
 *   tensor arguments must be batches with the same number of grid points and
 *   elements, or
 * - a device `Variables` of one element (e.g. allocated with
 *   `Variables<tmpl::list<::Tags::MirrorView<Tags>...>>` or returned by
 *   `copy_to_device`), which is treated as a batch of one element.
 *
 * The results are written to the `ResultTags` of `results`. Other tags in
 * `results` are left unchanged. The `args` must already be in device memory
 * (see `DeviceArguments`). If no argument has a value per element and the
 * components of all tensors are contiguous over the grid points of all
 * elements, as in patches with the `PatchLayout::Flat` layout, the kernel
 * indexes all grid points as a single element.
 *
 * Nothing is copied and `exec` is not fenced: the kernel is only enqueued on
 * `exec`, so later kernels on the same instance can use the results directly.
 * Use this for data that stays on the device, and
 * `copy_and_apply_pointwise_on_device` for data on the host.
 *
 * If `Function::apply` returns a `bool` (e.g. whether it changed anything),
 * this returns whether it returned `true` at any grid point. If it returns a
 * `PointwiseStatus`, this returns the `PointwiseStatusSummary` over all grid
 * points, e.g. so the caller can report the first failure. Since the result is
 * needed on the host, this waits for the kernel to complete in both cases.
 */
template <typename Function, typename ExecSpace, typename BatchTags,
          PatchLayout Layout, typename... ResultTags, typename... ArgsTags>
  requires Kokkos::is_execution_space_v<ExecSpace>
auto apply_pointwise_on_device(
    const ExecSpace& exec,
    const gsl::not_null<PatchVariablesWithLayout<
        BatchTags, typename Kokkos::DefaultExecutionSpace::memory_space,
        Layout>*>
        results,
    tmpl::list<ResultTags...> /*meta*/, tmpl::list<ArgsTags...> args_tags,
    const DeviceArguments<ArgsTags...>& args) {
  return ApplyPointwiseOnDevice_detail::apply_on_batch<Function>(
      exec,
      tuples::TaggedTuple<::Tags::PatchView<ResultTags>...>{
          get<::Tags::PatchView<ResultTags>>(*results)...},
      results->number_of_grid_points(), results->number_of_elements(),
      args_tags, args);
}

template <typename Function, typename ExecSpace, typename DeviceVarsTags,
          typename... ResultTags, typename... ArgsTags>
  requires Kokkos::is_execution_space_v<ExecSpace>
auto apply_pointwise_on_device(
    const ExecSpace& exec,
    const gsl::not_null<Variables<DeviceVarsTags>*> results,
    tmpl::list<ResultTags...> /*meta*/, tmpl::list<ArgsTags...> args_tags,
    const DeviceArguments<ArgsTags...>& args) {
  return ApplyPointwiseOnDevice_detail::apply_on_batch<Function>(
      exec,
      tuples::TaggedTuple<::Tags::PatchView<ResultTags>...>{
          DeviceArguments_detail::as_batch_of_one<ResultTags>(
              get<::Tags::MirrorView<ResultTags>>(*results))...},
      results->number_of_grid_points(), 1, args_tags, args);
}
/// @}

/*!
 * \brief Call the pointwise function `Function::apply`, which returns a
 * `PointwiseStatus`, at every grid point of a batch on the device, and record
 * the status in `status` without waiting for the kernel.
 *
 * \details Like `apply_pointwise_on_device` with a `PatchVariables`, but the
 * failures are added to `status` on the device (see
 * `DeferredPointwiseStatus`) instead of being reduced into a
 * `PointwiseStatusSummary` on the host, so the kernel is only enqueued.
 */
template <typename Function, typename ExecSpace, typename BatchTags,
          PatchLayout Layout, typename SnapshotTags, typename... ResultTags,
          typename... ArgsTags>
  requires Kokkos::is_execution_space_v<ExecSpace>
void apply_pointwise_on_device(
    const ExecSpace& exec,
    const gsl::not_null<PatchVariablesWithLayout<
        BatchTags, typename Kokkos::DefaultExecutionSpace::memory_space,
        Layout>*>
        results,
    const gsl::not_null<DeferredPointwiseStatus<SnapshotTags>*> status,
    tmpl::list<ResultTags...> /*meta*/, tmpl::list<ArgsTags...> args_tags,
    const DeviceArguments<ArgsTags...>& args) {
  ApplyPointwiseOnDevice_detail::apply_on_batch_with_deferred_status<Function>(
      exec,
      tuples::TaggedTuple<::Tags::PatchView<ResultTags>...>{
          get<::Tags::PatchView<ResultTags>>(*results)...},
      results->number_of_grid_points(), results->number_of_elements(),
      args_tags, args, *status);
}

/*!
 * \brief Calls `apply_pointwise_on_device` with a `PointwiseStatusSummary`
 * result if `status` is `nullptr`, and else records the status in `*status` (a
 * `DeferredPointwiseStatus`).
 *
 * \details Lets functions share their implementation between both kinds of
 * status. With a `DeferredPointwiseStatus` the returned summary has no
 * failures, since they are only known after the kernel ran: callers that defer
 * the status must not check it (e.g. offer a `void` overload for deferring).
 */
template <typename Function, typename ExecSpace, typename Results,
          typename StatusPointer, typename ResultTags, typename ArgsTags,
          typename Args>
PointwiseStatusSummary apply_pointwise_on_device_with_status(
    const ExecSpace& exec, const Results results, const StatusPointer status,
    ResultTags result_tags, ArgsTags args_tags, const Args& args) {
  if constexpr (std::is_null_pointer_v<StatusPointer>) {
    (void)status;
    return apply_pointwise_on_device<Function>(exec, results, result_tags,
                                               args_tags, args);
  } else {
    apply_pointwise_on_device<Function>(exec, results, make_not_null(status),
                                        result_tags, args_tags, args);
    return {};
  }
}

/// @{
/*!
 * \brief Call the pointwise function `Function::apply` at every grid point of
 * host data in a Kokkos kernel.
 *
 * `Function::apply` must be a `KOKKOS_FUNCTION` that takes
 * `gsl::not_null<Tensor<double>*>` results (the `ResultTags`) followed by the
 * arguments at a grid point (the `ArgsTags`, see `device_argument_at_index`).
 * The `args` are copied to the device (see `make_device_arguments`), the kernel
 * is launched with `apply_pointwise_on_device`, and the results are copied
 * back. The `results` are either
 * - a `Variables`, in which case the results are written to its `ResultTags`
 *   and other tags are left unchanged, or
 * - a `std::tuple` of `gsl::not_null` pointers to the host tensors of the
 *   `ResultTags`, in order, e.g. if they aren't in a single `Variables`.
 *
 * The results must already have the right number of grid points.
 *
 * All copies and the kernel are enqueued on the execution space instance
 * `exec` (`Parallel::device_execution_space()` if not given). The instance is
 * fenced before returning, so `results` are ready to use on the host.
 *
 * If `Function::apply` returns a `bool` or a `PointwiseStatus`, this returns
 * its reduction over all grid points (see `apply_pointwise_on_device`).
 *
 * \note The copies make this convenient for code that keeps its data on the
 * host, and for tests. Code that keeps its data on the device should call
 * `apply_pointwise_on_device` instead.
 */
template <typename Function, typename ExecSpace, typename... ResultTensors,
          typename... ResultTags, typename... ArgsTags>
  requires Kokkos::is_execution_space_v<ExecSpace>
auto copy_and_apply_pointwise_on_device(
    const ExecSpace& exec,
    const std::tuple<gsl::not_null<ResultTensors*>...>& results,
    tmpl::list<ResultTags...> result_tags, tmpl::list<ArgsTags...> args_tags,
    const typename ArgsTags::type&... args) {
  static_assert(
      (std::is_same_v<ResultTensors, typename ResultTags::type> and ...),
      "The result tensors must have the types of the ResultTags, in order.");
  static_assert(sizeof...(ResultTags) > 0, "There must be at least one result");
  const size_t number_of_grid_points = (*std::get<0>(results))[0].size();
#ifdef SPECTRE_DEBUG
  const auto check_size = [number_of_grid_points](const auto& result) {
    ASSERT((*result)[0].size() == number_of_grid_points,
           "All results must have the same number of grid points, but one has "
               << (*result)[0].size() << " instead of "
               << number_of_grid_points);
  };
  std::apply(
      [&check_size](const auto&... result) { (..., check_size(result)); },
      results);
#endif  // SPECTRE_DEBUG
  using DeviceResults =
      Variables<tmpl::list<::Tags::MirrorView<ResultTags>...>>;
  // Every grid point of the results is written by the kernel, so don't
  // initialize the memory
  DeviceResults device_results{typename DeviceResults::storage_type{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "results"),
      number_of_grid_points}};
  const auto device_args = make_device_arguments<ArgsTags...>(exec, args...);
  const auto copy_results_and_fence = [&exec, &results, &device_results]() {
    std::apply(
        [&exec, &device_results](const auto&... result) {
          (..., ApplyPointwiseOnDevice_detail::copy_result_to_host<ResultTags>(
                    exec, result,
                    get<::Tags::MirrorView<ResultTags>>(device_results)));
        },
        results);
    // The host arguments, host results and device views must stay alive until
    // all work on `exec` is complete
    exec.fence("copy_and_apply_pointwise_on_device");
  };
  if constexpr (std::is_void_v<decltype(apply_pointwise_on_device<Function>(
                    exec, make_not_null(&device_results), result_tags,
                    args_tags, device_args))>) {
    apply_pointwise_on_device<Function>(exec, make_not_null(&device_results),
                                        result_tags, args_tags, device_args);
    copy_results_and_fence();
  } else {
    const auto result = apply_pointwise_on_device<Function>(
        exec, make_not_null(&device_results), result_tags, args_tags,
        device_args);
    copy_results_and_fence();
    return result;
  }
}

template <typename Function, typename ExecSpace, typename VarsTags,
          typename... ResultTags, typename... ArgsTags>
  requires Kokkos::is_execution_space_v<ExecSpace>
auto copy_and_apply_pointwise_on_device(
    const ExecSpace& exec, const gsl::not_null<Variables<VarsTags>*> results,
    tmpl::list<ResultTags...> result_tags, tmpl::list<ArgsTags...> args_tags,
    const typename ArgsTags::type&... args) {
  return copy_and_apply_pointwise_on_device<Function>(
      exec, std::tuple{make_not_null(&get<ResultTags>(*results))...},
      result_tags, args_tags, args...);
}

template <typename Function, typename ResultsType, typename... ResultTags,
          typename... ArgsTags>
  requires(not Kokkos::is_execution_space_v<ResultsType>)
auto copy_and_apply_pointwise_on_device(
    const ResultsType& results, tmpl::list<ResultTags...> result_tags,
    tmpl::list<ArgsTags...> args_tags, const typename ArgsTags::type&... args) {
  return copy_and_apply_pointwise_on_device<Function>(
      Parallel::device_execution_space(), results, result_tags, args_tags,
      args...);
}
/// @}
#endif  // SPECTRE_KOKKOS
