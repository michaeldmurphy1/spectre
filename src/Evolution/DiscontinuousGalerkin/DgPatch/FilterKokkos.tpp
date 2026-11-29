// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeString.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
namespace FilterKokkos_detail {
// The filter that `apply` applies in place to `Variables<TagList>` at
// `number_of_points` as an `Operator`
template <typename TagList, typename Apply>
Operator variables_operator(const size_t number_of_points, Apply apply) {
  return {Variables<TagList>::number_of_independent_components,
          [number_of_points, apply = std::move(apply)](
              const std::vector<DataVector>& components) {
            Variables<TagList> variables{number_of_points, 0.0};
            for (size_t c = 0; c < components.size(); ++c) {
              std::copy(components[c].begin(), components[c].end(),
                        variables.data() + c * number_of_points);
            }
            apply(make_not_null(&variables));
            std::vector<DataVector> result(components.size(),
                                           DataVector{number_of_points});
            for (size_t c = 0; c < components.size(); ++c) {
              std::copy(variables.data() + c * number_of_points,
                        variables.data() + (c + 1) * number_of_points,
                        result[c].begin());
            }
            return result;
          }};
}

// The stages of the `filter` (an `Operator` on the points of the `extents`,
// of the `kinds`), checked against the filter on pseudo-random values of all
// components
inline std::vector<DeviceMatrixStages::Stage> checked_filter_stages(
    const Operator& filter, const Index<3>& extents,
    const std::array<DimensionKind, 3>& kinds, const std::string& filter_name,
    const std::string& where) {
  auto stages = filter_stages(filter, extents, kinds);
  std::vector<DataVector> data{};
  for (size_t c = 0; c < filter.number_of_components; ++c) {
    data.push_back(random_values(extents.product(), c + 1));
  }
  const std::vector<DataVector> expected = filter.apply(data);
  for (size_t c = 0; c < data.size(); ++c) {
    check_stages(stages, extents, data[c], expected[c], filter_name, where);
  }
  return stages;
}
}  // namespace FilterKokkos_detail

template <typename TagList>
DeviceFilter make_device_filter(
    const Filters::Filter<3, TagList>& filter, const Mesh<3>& mesh,
    const std::vector<Direction<3>>& face_directions, std::vector<size_t> slots,
    const size_t number_of_elements) {
  using FilterKokkos_detail::checked_filter_stages;
  using FilterKokkos_detail::dimension_kinds;
  using FilterKokkos_detail::variables_operator;
  const DeviceFilter::Schedule schedule{
      filter.apply_volume_filter_on_substep(),
      filter.apply_volume_filter_on_this_step(0),
      filter.apply_boundary_filter_on_substep(),
      filter.apply_boundary_filter_on_this_step(0)};
  const bool filters_volume =
      schedule.volume_on_substep or schedule.volume_on_step;
  const bool filters_faces =
      schedule.boundary_on_substep or schedule.boundary_on_step;
  if ((filters_volume or filters_faces) and filter.need_jacobians()) {
    ERROR("DG patches don't support the filter "
          << filter.name()
          << " on the device yet, since it needs the Jacobians. Disable it "
             "in the blocks of DG patches.");
  }

  std::optional<std::vector<DeviceMatrixStages::Stage>> volume_stages{};
  if (filters_volume) {
    volume_stages = checked_filter_stages(
        variables_operator<TagList>(
            mesh.number_of_grid_points(),
            [&filter, &mesh](const gsl::not_null<Variables<TagList>*> vars) {
              filter.apply_in_volume(vars, mesh, std::nullopt, std::nullopt);
            }),
        mesh.extents(), dimension_kinds(mesh, std::nullopt), filter.name(),
        MakeString{} << "in the volume of the mesh " << mesh);
  }
  std::optional<std::vector<std::vector<DeviceMatrixStages::Stage>>>
      face_stages{};
  if (filters_faces) {
    face_stages.emplace();
    for (const Direction<3>& direction : face_directions) {
      const Mesh<2> face_mesh = mesh.on_interface(direction.dimension());
      Index<3> face_extents = mesh.extents();
      face_extents[direction.dimension()] = 1;
      face_stages->push_back(checked_filter_stages(
          variables_operator<TagList>(
              face_mesh.number_of_grid_points(),
              [&filter,
               &face_mesh](const gsl::not_null<Variables<TagList>*> vars) {
                filter.apply_on_boundary(vars, face_mesh, std::nullopt,
                                         std::nullopt);
              }),
          face_extents, dimension_kinds(mesh, direction), filter.name(),
          MakeString{} << "on the face " << direction << " of the mesh "
                       << mesh));
    }
  }
  return DeviceFilter{
      mesh,     face_directions,  volume_stages,     face_stages,
      schedule, std::move(slots), number_of_elements};
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
