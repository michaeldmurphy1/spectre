// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/GrMhd/ValenciaDivClean/Patches/FixingAndRecoveryKokkos.hpp"

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/PointwiseStatus.hpp"
#include "Evolution/Patches/PatchElementsKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FixConservativesOnDeviceKokkos.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace grmhd::ValenciaDivClean::patches {
namespace FixingAndRecovery_detail {
// A batch of all grid points of elements of several meshes (one batch element)
// as one grid point per batch element, the same memory (see
// `FixingAndRecovery::set_element_offsets()`). Batches that already are (one
// grid point per batch element) are returned as they are.
template <typename TagsList>
PatchVariables<TagsList> points_as_elements(
    const PatchVariables<TagsList>& variables) {
  const auto& view = variables.view();
  if (view.extent(0) == 1) {
    return variables;
  }
  ASSERT(view.extent(2) == 1,
         "A batch of elements of several meshes holds all grid points in one "
         "batch element, not "
             << view.extent(2));
  using View = std::decay_t<decltype(view)>;
  return PatchVariables<TagsList>{View{
      view.data(), Kokkos::LayoutStride(1, 1, view.extent(1), view.stride(1),
                                        view.extent(0), 1)}};
}
}  // namespace FixingAndRecovery_detail

template <typename OrderedListOfPrimitiveRecoverySchemes>
FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::Statuses::Statuses(
    const Kokkos::DefaultExecutionSpace& exec)
    : face_status_(exec),
      fix_conservatives_status_(exec),
      recovery_status_(exec),
      atmosphere_status_(exec) {
  reset(exec);
  copy_to_host(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::Statuses::reset(
    const Kokkos::DefaultExecutionSpace& exec) const {
  face_status_.reset(exec);
  fix_conservatives_status_.reset(exec);
  recovery_status_.reset(exec);
  atmosphere_status_.reset(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::Statuses::
    copy_to_host(const Kokkos::DefaultExecutionSpace& exec) const {
  face_status_.copy_to_host(exec);
  fix_conservatives_status_.copy_to_host(exec);
  recovery_status_.copy_to_host(exec);
  atmosphere_status_.copy_to_host(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::FixingAndRecovery(
    const Kokkos::DefaultExecutionSpace& exec,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const ::VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
    const FixConservatives& fix_conservatives,
    const PrimitiveFromConservativeOptions& primitive_from_conservative_options)
    : equation_of_state_(equation_of_state.get_clone()),
      fix_to_atmosphere_(fix_to_atmosphere.device_view()),
      fix_conservatives_(fix_conservatives),
      primitive_from_conservative_options_(primitive_from_conservative_options),
      statuses_(exec) {}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    set_element_offsets(std::vector<size_t> offsets,
                        Kokkos::View<const size_t*> device_offsets) {
  ASSERT(offsets.size() == device_offsets.extent(0),
         "The offsets on the host ("
             << offsets.size() << ") and on the device ("
             << device_offsets.extent(0) << ") differ in size");
  element_offsets_ = std::move(offsets);
  device_element_offsets_ = std::move(device_offsets);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::reset_statuses(
    const Kokkos::DefaultExecutionSpace& exec) const {
  statuses_.reset(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    copy_statuses_to_host(const Kokkos::DefaultExecutionSpace& exec) const {
  statuses_.copy_to_host(exec);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename EvolvedTags, typename MetricTags>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    fix_conservatives_and_recover_primitives(
        const Kokkos::DefaultExecutionSpace& exec,
        const gsl::not_null<PatchVariables<EvolvedTags>*> evolved_variables,
        const gsl::not_null<Primitives*> primitives,
        const PatchVariables<MetricTags>& metric) {
  fix_conservatives_and_recover_primitives(exec, evolved_variables, primitives,
                                           metric, make_not_null(&statuses_));
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename EvolvedTags, typename MetricTags>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    fix_conservatives_and_recover_primitives(
        const Kokkos::DefaultExecutionSpace& exec,
        const gsl::not_null<PatchVariables<EvolvedTags>*> evolved_variables,
        const gsl::not_null<Primitives*> primitives,
        const PatchVariables<MetricTags>& metric,
        const gsl::not_null<Statuses*> statuses) {
  if (not element_offsets_.empty() and
      evolved_variables->view().extent(0) != 1) {
    auto evolved_points =
        FixingAndRecovery_detail::points_as_elements(*evolved_variables);
    auto primitive_points =
        FixingAndRecovery_detail::points_as_elements(*primitives);
    fix_conservatives_and_recover_primitives(
        exec, make_not_null(&evolved_points), make_not_null(&primitive_points),
        FixingAndRecovery_detail::points_as_elements(metric), statuses);
    return;
  }
  const auto& spatial_metric =
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(metric);
  const auto& inv_spatial_metric =
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
          metric);
  const auto& sqrt_det_spatial_metric =
      get<::Tags::PatchView<gr::Tags::SqrtDetSpatialMetric<DataVector>>>(
          metric);
  std::optional<Kokkos::Profiling::ScopedRegion> region{};
  region.emplace("ValenciaDivClean::fd_patch::fix_conservatives");
  fix_conservatives_on_device(
      exec, evolved_variables,
      make_not_null(&statuses->fix_conservatives_status_), spatial_metric,
      inv_spatial_metric, sqrt_det_spatial_metric, fix_conservatives_,
      &fix_conservatives_scratch_, device_element_offsets_);
  region.reset();
  recover_primitives(exec, *evolved_variables, primitives, metric, statuses);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename EvolvedTags, typename MetricTags>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    recover_primitives(const Kokkos::DefaultExecutionSpace& exec,
                       const PatchVariables<EvolvedTags>& evolved_variables,
                       const gsl::not_null<Primitives*> primitives,
                       const PatchVariables<MetricTags>& metric) {
  recover_primitives(exec, evolved_variables, primitives, metric,
                     make_not_null(&statuses_));
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename EvolvedTags, typename MetricTags>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    recover_primitives(const Kokkos::DefaultExecutionSpace& exec,
                       const PatchVariables<EvolvedTags>& evolved_variables,
                       const gsl::not_null<Primitives*> primitives,
                       const PatchVariables<MetricTags>& metric,
                       const gsl::not_null<Statuses*> statuses) {
  if (not element_offsets_.empty() and
      evolved_variables.view().extent(0) != 1) {
    auto primitive_points =
        FixingAndRecovery_detail::points_as_elements(*primitives);
    recover_primitives(
        exec, FixingAndRecovery_detail::points_as_elements(evolved_variables),
        make_not_null(&primitive_points),
        FixingAndRecovery_detail::points_as_elements(metric), statuses);
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "ValenciaDivClean::fd_patch::primitive_recovery"};
  primitive_from_conservative_on_device<OrderedListOfPrimitiveRecoverySchemes,
                                        true>(
      exec, primitives, make_not_null(&statuses->recovery_status_),
      get<::Tags::PatchView<Tags::TildeD>>(evolved_variables),
      get<::Tags::PatchView<Tags::TildeYe>>(evolved_variables),
      get<::Tags::PatchView<Tags::TildeTau>>(evolved_variables),
      get<::Tags::PatchView<Tags::TildeS<>>>(evolved_variables),
      get<::Tags::PatchView<Tags::TildeB<>>>(evolved_variables),
      get<::Tags::PatchView<Tags::TildePhi>>(evolved_variables),
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(metric),
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
          metric),
      get<::Tags::PatchView<gr::Tags::SqrtDetSpatialMetric<DataVector>>>(
          metric),
      *equation_of_state_, primitive_from_conservative_options_,
      &primitive_recovery_scratch_, device_element_offsets_);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename MetricTags>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    fix_to_atmosphere(const Kokkos::DefaultExecutionSpace& exec,
                      const gsl::not_null<Primitives*> primitives,
                      const PatchVariables<MetricTags>& metric) {
  if (not element_offsets_.empty() and primitives->view().extent(0) != 1) {
    auto primitive_points =
        FixingAndRecovery_detail::points_as_elements(*primitives);
    fix_to_atmosphere(exec, make_not_null(&primitive_points),
                      FixingAndRecovery_detail::points_as_elements(metric));
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "ValenciaDivClean::fd_patch::fix_to_atmosphere"};
  ::VariableFixing::fix_to_atmosphere_on_device(
      exec, primitives, make_not_null(&statuses_.atmosphere_status_),
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(metric),
      *equation_of_state_, fix_to_atmosphere_);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename MetricTags>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    fix_to_atmosphere_now(
        const Kokkos::DefaultExecutionSpace& exec,
        const gsl::not_null<Primitives*> primitives,
        const PatchVariables<MetricTags>& metric,
        const evolution::patches::PatchElements& patch_elements) const {
  const auto status = ::VariableFixing::fix_to_atmosphere_on_device(
      exec, primitives,
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(metric),
      *equation_of_state_, fix_to_atmosphere_);
  if (status.number_of_failures > 0) {
    // With several meshes, the batch holds all grid points of the elements
    // as one batch element (see `set_element_offsets()`), so the failed grid
    // point is one of all grid points
    std::string description{};
    if (element_offsets_.empty()) {
      description =
          patch_elements.element_description(status.first_failed_element);
    } else {
      const size_t point = status.first_failed_grid_point;
      const auto slot = static_cast<size_t>(
          std::distance(element_offsets_.begin(),
                        std::ranges::upper_bound(element_offsets_, point)) -
          1);
      description = "grid point " +
                    std::to_string(point - element_offsets_[slot]) + " of " +
                    patch_elements.element_description(slot);
    }
    ::VariableFixing::error_fixing_to_atmosphere_on_device(
        exec, status, *primitives, description);
  }
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
template <typename EvolvedTags, typename MetricTags>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::
    compute_conservatives(
        const Kokkos::DefaultExecutionSpace& exec,
        const gsl::not_null<PatchVariables<EvolvedTags>*> evolved_variables,
        const Primitives& primitives,
        const PatchVariables<MetricTags>& metric) const {
  const Kokkos::Profiling::ScopedRegion region{
      "ValenciaDivClean::fd_patch::compute_conservatives"};
  const auto argument = [&primitives,
                         &metric]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    if constexpr (tmpl::list_contains_v<hydro::grmhd_tags<DataVector>, Tag>) {
      return get<::Tags::PatchView<Tag>>(primitives);
    } else {
      return get<::Tags::PatchView<Tag>>(metric);
    }
  };
  apply_pointwise_on_device<ConservativeFromPrimitive>(
      exec, evolved_variables, ConservativeFromPrimitive::return_tags{},
      ConservativeFromPrimitive::argument_tags{},
      [&]<typename... ArgumentTags>(tmpl::list<ArgumentTags...> /*meta*/) {
        return make_device_arguments<ArgumentTags...>(
            exec, argument(tmpl::type_<ArgumentTags>{})...);
      }(ConservativeFromPrimitive::argument_tags{}));
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::check(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::patches::PatchElements& patch_elements,
    const size_t number_of_grid_points,
    const size_t number_of_face_points) const {
  statuses_.check(exec, patch_elements, number_of_grid_points,
                  number_of_face_points, "", element_offsets_);
}

template <typename OrderedListOfPrimitiveRecoverySchemes>
void FixingAndRecovery<OrderedListOfPrimitiveRecoverySchemes>::Statuses::check(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::patches::PatchElements& patch_elements,
    const size_t number_of_grid_points, const size_t number_of_face_points,
    const std::string& context,
    const std::vector<size_t>& element_offsets) const {
  exec.fence("ValenciaDivClean::patches::FixingAndRecovery::check");
  // With element offsets the variables were fixed with one grid point per
  // batch element, so the failed batch element is a grid point of all
  // elements
  const auto description = [&patch_elements, &context, &element_offsets](
                               const PointwiseStatusSummary& status) {
    if (element_offsets.empty()) {
      return context +
             patch_elements.element_description(status.first_failed_element);
    }
    const size_t point = status.first_failed_element;
    const auto slot = static_cast<size_t>(
        std::distance(element_offsets.begin(),
                      std::ranges::upper_bound(element_offsets, point)) -
        1);
    return context + "grid point " +
           std::to_string(point - element_offsets[slot]) + " of " +
           patch_elements.element_description(slot);
  };
  const size_t number_of_cells_of_all_elements =
      element_offsets.empty()
          ? number_of_grid_points * patch_elements.number_of_elements()
          : element_offsets.back();
  // In the order of a step, so the first failure is reported
  if (face_status_.failed()) {
    const auto status = face_status_.summary();
    // The faces of all elements are in one batch, 3 face sets per element
    ::VariableFixing::error_fixing_to_atmosphere_on_device(
        face_status_, 2 * number_of_face_points,
        context + "a face of " +
            patch_elements.element_description(
                status.first_failed_element %
                patch_elements.number_of_elements()));
  }
  if (fix_conservatives_status_.failed()) {
    error_fixing_conservatives_on_device(
        fix_conservatives_status_, number_of_cells_of_all_elements,
        description(fix_conservatives_status_.summary()));
  }
  if (recovery_status_.failed()) {
    error_recovering_primitives_on_device(
        recovery_status_, description(recovery_status_.summary()));
  }
  if (atmosphere_status_.failed()) {
    ::VariableFixing::error_fixing_to_atmosphere_on_device(
        atmosphere_status_, number_of_cells_of_all_elements,
        description(atmosphere_status_.summary()));
  }
}
}  // namespace grmhd::ValenciaDivClean::patches
#endif  // SPECTRE_KOKKOS
