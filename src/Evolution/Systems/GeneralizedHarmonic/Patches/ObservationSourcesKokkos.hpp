// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ElementDataKokkos.hpp"
#include "Evolution/Patches/DeviceComputeTagsKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Patches/ObservablesKokkos.hpp"
#include "PointwiseFunctions/ConstraintDamping/DampingFunction.hpp"
#include "PointwiseFunctions/ConstraintDamping/GaussianSum.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/DeviceParametersKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace gh::patches {
/*!
 * \brief The `DeviceObservableSources` of a DG patch of a system with the GH
 * variables (the evolved variables `EvolvedTags`, which start with the GH
 * variables, and other variables `ExtraTags`), at the grid points of its
 * elements, and the memory they refer to.
 *
 * \details The quadrature weights of the points are those of
 * `definite_integral` on the DG mesh, so the volumes are those that the
 * elements observe. The geometry is that of the last substep unless the mesh
 * moves, in which case it is evaluated at the time of the observation, as are
 * the damping functions. With several meshes, the sources of the elements of
 * each mesh are the `segments` of the sources, views of the batches of all
 * grid points. The sources refer to memory of this object, and the next
 * `sources()` overwrites the geometry of a moving mesh.
 */
template <typename EvolvedTags, typename ExtraTags = tmpl::list<>>
class ObservationSources {
 public:
  using Sources = DeviceObservableSources<EvolvedTags, ExtraTags>;
  using DampingFunctions = std::array<
      std::unique_ptr<ConstraintDamping::DampingFunction<3, Frame::Grid>>, 3>;

  /// The sources of the elements of a DG patch with the `elements` at `time`,
  /// from its batches: the `evolved_variables`, the `extra_variables` (not
  /// read without `ExtraTags`) and the `spatial_metric`. The
  /// `damping_functions` are those of \f$\gamma_0\f$, \f$\gamma_1\f$ and
  /// \f$\gamma_2\f$, and the `gauge` is the gauge condition (`std::nullopt`
  /// for the harmonic gauge).
  Sources sources(const Kokkos::DefaultExecutionSpace& exec,
                  const evolution::dg::dg_patch::DgPatchElements& elements,
                  const PatchVariables<EvolvedTags>& evolved_variables,
                  const MaybePatchVariables<ExtraTags>& extra_variables,
                  const PatchVariables<spatial_metric_tags>& spatial_metric,
                  const DampingFunctions& damping_functions,
                  const std::optional<gauges::DampedHarmonicOnDevice>& gauge,
                  double time,
                  const domain::FunctionsOfTimeMap& functions_of_time);

 private:
  // With several meshes
  Sources several_meshes_sources(
      const Kokkos::DefaultExecutionSpace& exec,
      const evolution::dg::dg_patch::DgPatchElements& elements,
      const PatchVariables<EvolvedTags>& evolved_variables,
      const MaybePatchVariables<ExtraTags>& extra_variables,
      const PatchVariables<spatial_metric_tags>& spatial_metric,
      const std::optional<gauges::DampedHarmonicOnDevice>& gauge, double time,
      const domain::FunctionsOfTimeMap& functions_of_time);
  // The damping functions at `time` in device memory
  void set_damping_functions(
      const Kokkos::DefaultExecutionSpace& exec,
      const DampingFunctions& damping_functions, double time,
      const domain::FunctionsOfTimeMap& functions_of_time);

  // The quadrature weight of each grid point, the geometry at the time of an
  // observation of a moving mesh, the damping functions at that time, and the
  // buffers of the observables
  Kokkos::View<double*> weights_{};
  PatchVariables<::domain::inertial_geometry_tags<3, false>> geometry_{};
  DeviceParameters<std::array<ConstraintDamping::GaussianSum<3>, 3>>
      gaussian_sums_{"DG patch damping functions of observations"};
  evolution::patches::device_compute::Scratch scratch_{};
  // With several meshes, the observations of the elements of each mesh (see
  // `Sources::segments`): the weights, the buffers, and the segments of the
  // batches of all grid points of the last observation
  std::vector<Kokkos::View<double*>> weights_of_meshes_{};
  std::vector<evolution::patches::device_compute::Scratch> scratches_{};
  std::vector<PatchVariables<EvolvedTags>> observed_evolved_variables_{};
  std::vector<MaybePatchVariables<ExtraTags>> observed_extra_variables_{};
  std::vector<PatchVariables<spatial_metric_tags>> observed_spatial_metrics_{};
  std::vector<PatchVariables<::domain::inertial_geometry_tags<3, true>>>
      observed_geometries_{};
  std::vector<PatchVariables<::domain::inertial_geometry_tags<3, false>>>
      observed_moving_geometries_{};
};

template <typename EvolvedTags, typename ExtraTags>
void ObservationSources<EvolvedTags, ExtraTags>::set_damping_functions(
    const Kokkos::DefaultExecutionSpace& exec,
    const DampingFunctions& damping_functions, const double time,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  std::array<ConstraintDamping::GaussianSum<3>, 3> gaussian_sums{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(gaussian_sums, i) =
        gsl::at(damping_functions, i)->as_gaussian_sum(time, functions_of_time);
  }
  gaussian_sums_.set(exec, gaussian_sums);
}

template <typename EvolvedTags, typename ExtraTags>
auto ObservationSources<EvolvedTags, ExtraTags>::sources(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::dg::dg_patch::DgPatchElements& elements,
    const PatchVariables<EvolvedTags>& evolved_variables,
    const MaybePatchVariables<ExtraTags>& extra_variables,
    const PatchVariables<spatial_metric_tags>& spatial_metric,
    const DampingFunctions& damping_functions,
    const std::optional<gauges::DampedHarmonicOnDevice>& gauge,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time)
    -> Sources {
  // The damping functions at the time of the observation
  set_damping_functions(exec, damping_functions, time, functions_of_time);
  if (elements.has_several_meshes()) {
    return several_meshes_sources(exec, elements, evolved_variables,
                                  extra_variables, spatial_metric, gauge, time,
                                  functions_of_time);
  }
  const Mesh<3>& mesh = elements.dg_mesh();
  const size_t number_of_points = mesh.number_of_grid_points();
  if (weights_.extent(0) != number_of_points) {
    weights_ = evolution::dg::dg_patch::observation_weights(exec, mesh);
  }
  // The geometry at the time of the observation: that of the last substep
  // unless the mesh moves
  const auto& geometry = elements.geometry();
  typename Sources::Geometry observation_geometry{&geometry.inertial()};
  if (elements.mesh_is_moving()) {
    if (geometry_.number_of_elements() != elements.number_of_elements()) {
      geometry_ = PatchVariables<::domain::inertial_geometry_tags<3, false>>{
          exec, number_of_points, elements.number_of_elements()};
    }
    ::domain::inertial_geometry_on_device<false>(
        exec, make_not_null(&geometry_), geometry.logical_to_grid(),
        elements.device_maps_at(exec, time, functions_of_time));
    observation_geometry = &geometry_;
  }
  const auto& logical_to_grid = geometry.logical_to_grid();
  return Sources{
      .evolved_variables = &evolved_variables,
      .extra_variables = &extra_variables,
      .spatial_metric = &spatial_metric,
      .geometry = observation_geometry,
      .grid_coordinates = ObservablesKokkos_detail::components<
          ::domain::Tags::Coordinates<3, Frame::Grid>>(
          logical_to_grid, {0, logical_to_grid.number_of_elements()}),
      .damping_functions = gaussian_sums_.device_array(),
      .gauge = gauge,
      .mesh = mesh,
      .weights = weights_,
      .buffers = &scratch_};
}

template <typename EvolvedTags, typename ExtraTags>
auto ObservationSources<EvolvedTags, ExtraTags>::several_meshes_sources(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::dg::dg_patch::DgPatchElements& elements,
    const PatchVariables<EvolvedTags>& evolved_variables,
    const MaybePatchVariables<ExtraTags>& extra_variables,
    const PatchVariables<spatial_metric_tags>& spatial_metric,
    const std::optional<gauges::DampedHarmonicOnDevice>& gauge,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time)
    -> Sources {
  const auto& meshes = elements.meshes();
  const size_t number_of_meshes = meshes.number_of_meshes();
  if (weights_of_meshes_.size() != number_of_meshes) {
    weights_of_meshes_.clear();
    for (size_t m = 0; m < number_of_meshes; ++m) {
      weights_of_meshes_.push_back(
          evolution::dg::dg_patch::observation_weights(exec, meshes.mesh(m)));
    }
    scratches_ = std::vector<evolution::patches::device_compute::Scratch>(
        number_of_meshes);
  }
  // The geometry of all grid points at the time of the observation: that of
  // the last substep unless the mesh moves
  const bool moving = elements.mesh_is_moving();
  if (moving) {
    if (geometry_.number_of_grid_points() != meshes.number_of_points()) {
      geometry_ = PatchVariables<::domain::inertial_geometry_tags<3, false>>{
          exec, meshes.number_of_points(), 1};
    }
    ::domain::inertial_geometry_on_device<false>(
        exec, make_not_null(&geometry_), elements.logical_to_grid_of_all(),
        elements.device_maps_at(exec, time, functions_of_time),
        meshes.device_tables().offsets);
  }

  // The batches of all grid points and their segments for each mesh, which
  // are kept until the next observation since the sources refer to them
  const auto& logical_to_grid = elements.logical_to_grid_of_all();
  observed_evolved_variables_.clear();
  observed_extra_variables_.clear();
  observed_spatial_metrics_.clear();
  observed_geometries_.clear();
  observed_moving_geometries_.clear();
  for (size_t m = 0; m < number_of_meshes; ++m) {
    observed_evolved_variables_.push_back(meshes.segment(evolved_variables, m));
    if constexpr (tmpl::size<ExtraTags>::value > 0) {
      observed_extra_variables_.push_back(meshes.segment(extra_variables, m));
    } else {
      observed_extra_variables_.emplace_back();
    }
    observed_spatial_metrics_.push_back(meshes.segment(spatial_metric, m));
    if (moving) {
      observed_moving_geometries_.push_back(meshes.segment(geometry_, m));
    } else {
      observed_geometries_.push_back(
          meshes.segment(elements.inertial_of_all(), m));
    }
  }
  const auto grid_coordinates_of = [](const auto& batch) {
    return ObservablesKokkos_detail::components<
        ::domain::Tags::Coordinates<3, Frame::Grid>>(
        batch, {0, batch.number_of_elements()});
  };
  std::vector<Sources> segments{};
  std::vector<size_t> first_slots{};
  segments.reserve(number_of_meshes);
  for (size_t m = 0; m < number_of_meshes; ++m) {
    typename Sources::Geometry geometry{};
    if (moving) {
      geometry = &observed_moving_geometries_[m];
    } else {
      geometry = &observed_geometries_[m];
    }
    segments.push_back(
        Sources{.evolved_variables = &observed_evolved_variables_[m],
                .extra_variables = &observed_extra_variables_[m],
                .spatial_metric = &observed_spatial_metrics_[m],
                .geometry = geometry,
                .grid_coordinates =
                    grid_coordinates_of(meshes.segment(logical_to_grid, m)),
                .damping_functions = gaussian_sums_.device_array(),
                .gauge = gauge,
                .mesh = meshes.mesh(m),
                .weights = weights_of_meshes_[m],
                .buffers = &scratches_[m]});
    first_slots.push_back(meshes.first_slot(m));
  }
  std::vector<size_t> points_of_slots(meshes.number_of_elements());
  for (size_t slot = 0; slot < points_of_slots.size(); ++slot) {
    points_of_slots[slot] = meshes.slot_mesh(slot).number_of_grid_points();
  }
  typename Sources::Geometry geometry{&elements.inertial_of_all()};
  if (moving) {
    geometry = &geometry_;
  }
  return Sources{.evolved_variables = &evolved_variables,
                 .extra_variables = &extra_variables,
                 .spatial_metric = &spatial_metric,
                 .geometry = geometry,
                 .grid_coordinates = grid_coordinates_of(logical_to_grid),
                 .damping_functions = gaussian_sums_.device_array(),
                 .gauge = gauge,
                 .mesh = meshes.mesh(0),
                 .weights = weights_of_meshes_.front(),
                 .buffers = &scratch_,
                 .segments = std::move(segments),
                 .segment_first_slots = std::move(first_slots),
                 .points_of_slots = std::move(points_of_slots)};
}
}  // namespace gh::patches
#endif  // SPECTRE_KOKKOS
