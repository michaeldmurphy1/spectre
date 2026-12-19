// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Patches/DeviceComputeTagsKokkos.hpp"

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <string>
#include <tuple>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DataBox/TagName.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Tags.hpp"
#include "ParallelAlgorithms/Events/NormStatistics.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches::device_compute {
namespace detail {
// The function of `ComputeTag` at a grid point, for `apply_pointwise_on_device`
template <typename ComputeTag>
struct ComputeTagAtGridPoint {
  template <typename Result, typename... Arguments>
  KOKKOS_FUNCTION static void apply(const gsl::not_null<Result*> result,
                                    const Arguments&... arguments) {
    ComputeTag::function(result, arguments...);
  }
};

// The batch of `Tag` in the components of `view`
template <typename Tag>
typename ::Tags::PatchView<Tag>::type as_batch(const View& view) {
  typename ::Tags::PatchView<Tag>::type result{};
  for (size_t c = 0; c < result.size(); ++c) {
    result[c] = Kokkos::subview(view, Kokkos::ALL(), c, Kokkos::ALL());
  }
  return result;
}

// The spatial derivatives from the logical ones, as `partial_derivatives`
struct DerivativeKernel {
  View derivatives;
  View logical_derivatives;
  View inverse_jacobian;
  // For each component of the derivative: its spatial index and the
  // component of the differentiated tensor
  Kokkos::View<const size_t* [2]> components;
  // The components of the inverse Jacobian (logical index, spatial index)
  Kokkos::Array<size_t, 9> inverse_jacobian_components;
  size_t number_of_components;
  size_t number_of_grid_points;

  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t i = k % number_of_grid_points;
    const size_t e = k / number_of_grid_points;
    for (size_t c = 0; c < components.extent(0); ++c) {
      const size_t d = components(c, 0);
      const size_t u = components(c, 1);
      double result = inverse_jacobian(i, inverse_jacobian_components[d], e) *
                      logical_derivatives(i, u, e);
      for (size_t logical = 1; logical < 3; ++logical) {
        result += inverse_jacobian(
                      i, inverse_jacobian_components[logical * 3 + d], e) *
                  logical_derivatives(i, logical * number_of_components + u, e);
      }
      derivatives(i, c, e) = result;
    }
  }
};

// One column of the norm statistics: a component of a batch (`nullptr` for
// the constant 1 of the volume)
struct Column {
  const double* data;
  size_t point_stride;
  size_t element_stride;
};

// Kokkos reducer for `Events::NormStatistics`
struct NormStatisticsReducer {
  using reducer = NormStatisticsReducer;
  using value_type = Events::NormStatistics;
  using result_view_type =
      Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;

  KOKKOS_FUNCTION explicit NormStatisticsReducer(value_type& value)
      : value_(&value) {}

  KOKKOS_FUNCTION static void join(value_type& dest, const value_type& src) {
    dest.max = Kokkos::max(dest.max, src.max);
    dest.min = Kokkos::min(dest.min, src.min);
    dest.sum_abs += src.sum_abs;
    dest.sum_square += src.sum_square;
    dest.integral_abs += src.integral_abs;
    dest.integral_square += src.integral_square;
    dest.integral += src.integral;
  }
  KOKKOS_FUNCTION static void init(value_type& value) {
    value.max = Kokkos::Experimental::finite_min_v<double>;
    value.min = Kokkos::Experimental::finite_max_v<double>;
    value.sum_abs = 0.0;
    value.sum_square = 0.0;
    value.integral_abs = 0.0;
    value.integral_square = 0.0;
    value.integral = 0.0;
  }
  KOKKOS_FUNCTION value_type& reference() const { return *value_.data(); }
  KOKKOS_FUNCTION result_view_type view() const { return value_; }
  KOKKOS_FUNCTION static bool references_scalar() { return true; }

 private:
  result_view_type value_;
};

// The norm statistics of the `columns` of the elements of `range` into the
// rows of `statistics`
void norm_statistics_of_columns(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<Events::NormStatistics**, Kokkos::LayoutRight>&
        statistics,
    const std::vector<Column>& columns, const View& det_inverse_jacobian,
    const Kokkos::View<const double*>& point_weights, const ElementRange& range,
    size_t number_of_grid_points);

// Evaluates the tensors of the elements of a range (see `device_compute`),
// each once
template <typename Sources, typename Universe>
class Evaluator {
 public:
  Evaluator(const Kokkos::DefaultExecutionSpace& exec, const Sources& sources,
            const ElementRange& range)
      : exec_(exec), sources_(sources), range_(range) {}

  /// The batch of `Tag` for the elements of the range
  template <typename Tag>
  View get() {
    const std::string name = typeid(Tag).name();
    if (const auto it = evaluated_.find(name); it != evaluated_.end()) {
      return it->second;
    }
    const View result =
        evaluate(typename provider<Tag, Sources, Universe>::type{});
    evaluated_.emplace(name, result);
    return result;
  }

  /// A batch for intermediate data of the evaluation, named `name`
  View scratch(const std::string& name, const size_t number_of_components) {
    return sources_.scratch().get(name, sources_.number_of_grid_points(),
                                  number_of_components, range_.size);
  }

 private:
  template <typename Tag>
  View evaluate(NoProvider<Tag> /*meta*/) {
    ERROR("The tensor " << db::tag_name<Tag>()
                        << " can't be evaluated on the device.");
    return View{};
  }

  template <typename Tag>
  View evaluate(BaseProvider<Tag> /*meta*/) {
    return sources_.template base<Tag>(exec_, range_, *this);
  }

  template <typename Tag, typename DerivativeOf>
  View evaluate(DerivativeProvider<Tag, DerivativeOf> /*meta*/) {
    const Kokkos::Profiling::ScopedRegion region{"device_compute::derivative"};
    const View u = get<DerivativeOf>();
    const size_t number_of_components = DerivativeOf::type::size();
    const std::string name = typeid(Tag).name();
    const View logical_derivatives =
        scratch(name + " logical", 3 * number_of_components);
    auto& operators = sources_.scratch().logical_derivative_operators(
        name, sources_.observation_mesh());
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(operators, d)
          .apply(exec_,
                 Kokkos::subview(logical_derivatives, Kokkos::ALL(),
                                 std::pair{d * number_of_components,
                                           (d + 1) * number_of_components},
                                 Kokkos::ALL()),
                 u);
    }
    // Where the components of the derivative come from
    using DerivativeType = typename Tag::type;
    const Kokkos::View<size_t* [2]> components{
        Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing,
                           "device_compute derivative components"),
        DerivativeType::size()};
    const auto host_components =
        Kokkos::create_mirror_view(Kokkos::HostSpace{}, components);
    for (size_t c = 0; c < DerivativeType::size(); ++c) {
      const auto index =
          DerivativeType::structure::get_canonical_tensor_index(c);
      std::array<size_t, DerivativeOf::type::rank()> u_index{};
      for (size_t r = 0; r < u_index.size(); ++r) {
        gsl::at(u_index, r) = gsl::at(index, r + 1);
      }
      host_components(c, 0) = index[0];
      host_components(c, 1) = DerivativeOf::type::get_storage_index(u_index);
    }
    Kokkos::deep_copy(exec_, components, host_components);
    using InverseJacobianTag =
        ::domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                        Frame::Inertial>;
    Kokkos::Array<size_t, 9> inverse_jacobian_components{};
    for (size_t logical = 0; logical < 3; ++logical) {
      for (size_t i = 0; i < 3; ++i) {
        inverse_jacobian_components[logical * 3 + i] =
            InverseJacobianTag::type::get_storage_index(logical, i);
      }
    }
    const View result = scratch(name, DerivativeType::size());
    Kokkos::parallel_for(
        "device_compute::derivative",
        Kokkos::RangePolicy<>(exec_, 0,
                              sources_.number_of_grid_points() * range_.size),
        DerivativeKernel{result, logical_derivatives, get<InverseJacobianTag>(),
                         components, inverse_jacobian_components,
                         number_of_components,
                         sources_.number_of_grid_points()});
    // The host mirror is freed when this returns, so wait for the copy
    exec_.fence("device_compute::derivative");
    return result;
  }

  template <typename Tag, typename ComputeTag>
  View evaluate(ComputeProvider<Tag, ComputeTag> /*meta*/) {
    return evaluate_compute_tag<Tag, ComputeTag>(
        typename ComputeTag::argument_tags{});
  }

  template <typename Tag, typename ComputeTag, typename... ArgumentTags>
  View evaluate_compute_tag(tmpl::list<ArgumentTags...> /*meta*/) {
    // The arguments first, so that the batch of the result isn't overwritten
    // by an argument with the same name
    const DeviceArguments<ArgumentTags...> arguments{
        detail::as_batch<ArgumentTags>(get<ArgumentTags>())...};
    const View result = scratch(typeid(Tag).name(), Tag::type::size());
    const tuples::TaggedTuple<::Tags::PatchView<Tag>> results{
        detail::as_batch<Tag>(result)};
    ApplyPointwiseOnDevice_detail::apply_on_batch<
        ComputeTagAtGridPoint<ComputeTag>>(
        exec_, results, sources_.number_of_grid_points(), range_.size,
        tmpl::list<ArgumentTags...>{}, arguments);
    return result;
  }

  const Kokkos::DefaultExecutionSpace& exec_;
  const Sources& sources_;
  ElementRange range_;
  std::unordered_map<std::string, View> evaluated_{};
};
}  // namespace detail

namespace detail {
// Whether the `Sources` can describe elements of several meshes as segments
template <typename Sources>
concept HasSegments = requires(const Sources& sources) {
  { sources.segments.size() } -> std::convertible_to<size_t>;
  { sources.segment_first_slots.size() } -> std::convertible_to<size_t>;
};

// The parts of the `sources` that are evaluated separately, each with the
// slot of its first element: the elements of each mesh (`segments`) of
// sources with elements of several meshes, else all elements
template <typename Sources>
std::vector<std::pair<const Sources*, size_t>> parts_of(
    const Sources& sources) {
  if constexpr (HasSegments<Sources>) {
    if (not sources.segments.empty()) {
      std::vector<std::pair<const Sources*, size_t>> result{};
      result.reserve(sources.segments.size());
      for (size_t m = 0; m < sources.segments.size(); ++m) {
        result.emplace_back(&sources.segments[m],
                            sources.segment_first_slots[m]);
      }
      return result;
    }
  }
  return {{&sources, 0}};
}

// The `ObservedTensor`s named `tensor_names` (each once, in the order
// requested) and their number of components
template <typename Metavariables, typename Sources>
std::pair<std::vector<ObservedTensor>, size_t> observed_tensors(
    const std::vector<std::string>& tensor_names) {
  using Universe = universe<Metavariables, Sources>;
  std::vector<ObservedTensor> result{};
  size_t number_of_columns = 0;
  for (const std::string& name : tensor_names) {
    if (alg::any_of(result, [&name](const auto& tensor) {
          return tensor.name == name;
        })) {
      continue;
    }
    bool found = false;
    tmpl::for_each<device_compute::observable_tags<Metavariables>>(
        [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          if constexpr (is_provided<device_compute::base_of<Tag>, Sources,
                                    Universe>) {
            if (not found and db::tag_name<Tag>() == name) {
              found = true;
              using TensorType = typename device_compute::base_of<Tag>::type;
              result.push_back({name, number_of_columns,
                                TensorType{}.get_vector_of_data().first});
              number_of_columns += TensorType::size();
            }
          }
        });
    if (not found) {
      ERROR("The tensor '" << name << "' can't be evaluated on the device.");
    }
  }
  return {std::move(result), number_of_columns};
}

// The batch of each of the `tensors` for the elements of the `evaluator`
template <typename Metavariables, typename Sources, typename Evaluator>
std::vector<View> tensor_batches(Evaluator& evaluator,
                                 const std::vector<ObservedTensor>& tensors) {
  using Universe = universe<Metavariables, Sources>;
  std::vector<View> result{};
  result.reserve(tensors.size());
  for (const auto& tensor : tensors) {
    bool found = false;
    tmpl::for_each<device_compute::observable_tags<Metavariables>>(
        [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          if constexpr (is_provided<device_compute::base_of<Tag>, Sources,
                                    Universe>) {
            if (not found and db::tag_name<Tag>() == tensor.name) {
              found = true;
              result.push_back(
                  evaluator.template get<device_compute::base_of<Tag>>());
            }
          }
        });
  }
  return result;
}

// Copies a batch (grid point, component, element) into the columns of a
// buffer (point, column), the points of each element after those of the
// elements before it
struct CopyToColumns {
  View batch;
  Kokkos::View<double**, Kokkos::LayoutLeft> columns;
  size_t first_column;
  size_t number_of_grid_points;
  size_t number_of_elements;

  KOKKOS_FUNCTION void operator()(const size_t index) const {
    const size_t point = index % number_of_grid_points;
    const size_t element = (index / number_of_grid_points) % number_of_elements;
    const size_t component =
        index / (number_of_grid_points * number_of_elements);
    columns(element * number_of_grid_points + point, first_column + component) =
        batch(point, component, element);
  }
};
}  // namespace detail

template <typename Metavariables, typename Sources>
DeviceNormStatistics device_norm_statistics(
    const Kokkos::DefaultExecutionSpace& exec, const Sources& sources,
    const std::vector<std::string>& tensor_names,
    const size_t elements_per_chunk) {
  const Kokkos::Profiling::ScopedRegion region{
      "device_compute::device_norm_statistics"};
  using Universe = universe<Metavariables, Sources>;

  // The layout of the statistics: each tensor once, in the order requested
  DeviceNormStatistics result{};
  size_t number_of_columns = 0;
  std::tie(result.tensors, number_of_columns) =
      detail::observed_tensors<Metavariables, Sources>(tensor_names);

  // Sources with elements of several meshes evaluate those of each mesh
  // separately (`segments`), into the rows of their slots
  const auto parts = detail::parts_of(sources);
  size_t number_of_rows = 0;
  for (const auto& [part, first_row] : parts) {
    number_of_rows += part->number_of_elements();
  }
  const auto& statistics =
      sources.scratch().statistics(number_of_rows, number_of_columns + 1);
  for (const auto& [part, first_row] : parts) {
    const size_t number_of_elements = part->number_of_elements();
    const size_t number_of_grid_points = part->number_of_grid_points();
    for (size_t first = 0; first < number_of_elements;
         first += elements_per_chunk) {
      const ElementRange range{
          first, std::min(elements_per_chunk, number_of_elements - first)};
      detail::Evaluator<Sources, Universe> evaluator{exec, *part, range};
      std::vector<detail::Column> columns{};
      columns.reserve(number_of_columns + 1);
      for (const View& view : detail::tensor_batches<Metavariables, Sources>(
               evaluator, result.tensors)) {
        for (size_t c = 0; c < view.extent(1); ++c) {
          const auto component =
              Kokkos::subview(view, Kokkos::ALL(), c, Kokkos::ALL());
          columns.push_back(
              {component.data(), component.stride(0), component.stride(1)});
        }
      }
      // The volume
      columns.push_back({nullptr, 0, 0});
      using DetInvJacobian =
          ::domain::Tags::DetInvJacobian<Frame::ElementLogical,
                                         Frame::Inertial>;
      detail::norm_statistics_of_columns(
          exec, statistics, columns, evaluator.template get<DetInvJacobian>(),
          part->point_weights(), ElementRange{first_row + first, range.size},
          number_of_grid_points);
    }
  }
  result.statistics =
      Kokkos::create_mirror_view(Kokkos::HostSpace{}, statistics);
  Kokkos::deep_copy(exec, result.statistics, statistics);
  exec.fence("device_compute::device_norm_statistics");
  return result;
}

template <typename Metavariables, typename Sources>
DeviceTensors device_tensors(const Kokkos::DefaultExecutionSpace& exec,
                             const Sources& sources,
                             const std::vector<std::string>& tensor_names,
                             const size_t elements_per_chunk) {
  const Kokkos::Profiling::ScopedRegion region{
      "device_compute::device_tensors"};
  using Universe = universe<Metavariables, Sources>;
  DeviceTensors result{};
  size_t number_of_columns = 0;
  std::tie(result.tensors, number_of_columns) =
      detail::observed_tensors<Metavariables, Sources>(tensor_names);

  // The points and mesh of each slot
  const auto parts = detail::parts_of(sources);
  size_t number_of_slots = 0;
  size_t largest_chunk = 0;
  for (const auto& [part, first_slot] : parts) {
    number_of_slots += part->number_of_elements();
    largest_chunk =
        std::max(largest_chunk,
                 part->number_of_grid_points() *
                     std::min(elements_per_chunk, part->number_of_elements()));
  }
  result.meshes.resize(number_of_slots);
  std::vector<size_t> points_of_slots(number_of_slots);
  for (const auto& [part, first_slot] : parts) {
    for (size_t e = 0; e < part->number_of_elements(); ++e) {
      result.meshes.at(first_slot + e) = part->observation_mesh();
      points_of_slots.at(first_slot + e) = part->number_of_grid_points();
    }
  }
  result.point_offsets.resize(number_of_slots + 1, 0);
  for (size_t k = 0; k < number_of_slots; ++k) {
    result.point_offsets[k + 1] = result.point_offsets[k] + points_of_slots[k];
  }
  result.values = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>{
      Kokkos::view_alloc(Kokkos::WithoutInitializing,
                         "device_compute::device_tensors"),
      result.point_offsets.back(), number_of_columns};

  // Each chunk is gathered into the columns of a buffer on the device and
  // copied to the host, both contiguous for the points of the chunk
  const Kokkos::View<double*> chunk_buffer{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "device_compute::device_tensors chunk"),
      largest_chunk * number_of_columns};
  const auto host_chunk_buffer =
      Kokkos::create_mirror_view(Kokkos::HostSpace{}, chunk_buffer);
  for (const auto& [part, first_slot] : parts) {
    const size_t number_of_elements = part->number_of_elements();
    const size_t number_of_grid_points = part->number_of_grid_points();
    for (size_t first = 0; first < number_of_elements;
         first += elements_per_chunk) {
      const ElementRange range{
          first, std::min(elements_per_chunk, number_of_elements - first)};
      detail::Evaluator<Sources, Universe> evaluator{exec, *part, range};
      const std::vector<View> batches =
          detail::tensor_batches<Metavariables, Sources>(evaluator,
                                                         result.tensors);
      const size_t chunk_points = number_of_grid_points * range.size;
      const Kokkos::View<double**, Kokkos::LayoutLeft> chunk{
          chunk_buffer.data(), chunk_points, number_of_columns};
      const Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>
          host_chunk{host_chunk_buffer.data(), chunk_points, number_of_columns};
      for (size_t t = 0; t < batches.size(); ++t) {
        Kokkos::parallel_for(
            "device_compute::device_tensors",
            Kokkos::RangePolicy<>(
                exec, 0,
                number_of_grid_points * range.size * batches[t].extent(1)),
            detail::CopyToColumns{batches[t], chunk,
                                  result.tensors[t].first_component,
                                  number_of_grid_points, range.size});
      }
      Kokkos::deep_copy(exec, host_chunk, chunk);
      exec.fence("device_compute::device_tensors");
      const size_t first_point = result.point_offsets[first_slot + first];
      Kokkos::deep_copy(
          Kokkos::subview(result.values,
                          std::pair{first_point, first_point + chunk_points},
                          Kokkos::ALL()),
          host_chunk);
    }
  }
  return result;
}
}  // namespace evolution::patches::device_compute
#endif  // SPECTRE_KOKKOS
