// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "NumericalAlgorithms/Spectral/Filtering.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/TensorYlm/Filter.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeString.hpp"

namespace evolution::dg::dg_patch {
template <typename FilterTags>
DeviceShellFilter make_device_shell_filter(
    const Kokkos::DefaultExecutionSpace& exec,
    const Filters::SphericalShell<FilterTags>& filter, const Mesh<3>& mesh,
    const std::vector<Direction<3>>& face_directions, std::vector<size_t> slots,
    const size_t number_of_elements, const ShellFilterPieces& pieces) {
  const DeviceFilter::Schedule schedule{
      .volume_on_substep = filter.apply_volume_filter_on_substep(),
      .volume_on_step = filter.apply_volume_filter_on_this_step(0),
      .boundary_on_substep = filter.apply_boundary_filter_on_substep(),
      .boundary_on_step = filter.apply_boundary_filter_on_this_step(0)};
  const bool filters_volume =
      schedule.volume_on_substep or schedule.volume_on_step;
  const bool filters_faces =
      schedule.boundary_on_substep or schedule.boundary_on_step;
  const size_t l_max = mesh.extents(1) - 1;
  ylm::TensorYlm::FilterMatrixHolder matrices{};
  ylm::TensorYlm::fill_tensor_ylm_filters<FilterTags>(
      make_not_null(&matrices), l_max, filter.num_modes_to_kill(),
      filter.angular_half_power(),
      ylm::TensorYlm::CoefficientNormalization::Spherepack);
  std::optional<Matrix> radial_filter{};
  if (filter.radial_half_power().has_value()) {
    radial_filter = Spectral::filtering::exponential_filter(
        mesh.slice_through(0), 36.0,
        static_cast<unsigned>(*filter.radial_half_power()));
  }

  // The filter of the volume or a face (`direction`) for the `slots`, checked
  // against the host filter on one element with random values and the
  // Jacobians of a static mesh
  const auto make = [&](const std::optional<Direction<3>>& direction) {
    DeviceTensorYlmFilter checked{mesh,
                                  direction,
                                  pieces.pieces,
                                  pieces.to_pieces,
                                  pieces.from_pieces,
                                  matrices,
                                  radial_filter,
                                  {0},
                                  1};
    const size_t number_of_points =
        direction.has_value()
            ? mesh.slice_away(direction->dimension()).number_of_grid_points()
            : mesh.number_of_grid_points();
    Variables<FilterTags> values{number_of_points};
    std::mt19937 generator{1};
    std::uniform_real_distribution<double> distribution{-1.0, 1.0};
    const gsl::span<double> data{values.data(), values.size()};
    for (double& value : data) {
      value = distribution(generator);
    }
    const Kokkos::View<double***, Kokkos::LayoutLeft> device_values{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "make_device_shell_filter values"),
        number_of_points,
        Variables<FilterTags>::number_of_independent_components, 1};
    const auto host_values = Kokkos::create_mirror_view(device_values);
    for (size_t i = 0; i < data.size(); ++i) {
      host_values(i % number_of_points, i / number_of_points, 0) = data[i];
    }
    Kokkos::deep_copy(exec, device_values, host_values);
    checked.apply(exec, device_values, std::nullopt);
    Kokkos::deep_copy(exec, host_values, device_values);
    exec.fence("make_device_shell_filter");

    InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>
        inverse_jacobian{number_of_points, 0.0};
    Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial> jacobian{
        number_of_points, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      inverse_jacobian.get(i, i) = 1.0;
      jacobian.get(i, i) = 1.0;
    }
    if (direction.has_value()) {
      filter.apply_on_boundary(make_not_null(&values),
                               mesh.on_interface(direction->dimension()),
                               inverse_jacobian, jacobian);
    } else {
      filter.apply_in_volume(make_not_null(&values), mesh, inverse_jacobian,
                             jacobian);
    }
    // The host filter may have replaced the storage of `values`
    const gsl::span<const double> expected{values.data(), values.size()};
    double difference = 0.0;
    double scale = 1.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      difference = std::max(
          difference,
          std::abs(host_values(i % number_of_points, i / number_of_points, 0) -
                   expected[i]));
      scale = std::max(scale, std::abs(expected[i]));
    }
    if (difference > 1.0e-11 * scale) {
      ERROR("The SphericalShell filter on the device differs from the host "
            << (direction.has_value()
                    ? std::string{MakeString{} << "on the face " << *direction}
                    : std::string{"in the volume"})
            << " of the mesh " << mesh << " by " << difference
            << " on random data.");
    }
    return DeviceTensorYlmFilter{mesh,
                                 direction,
                                 pieces.pieces,
                                 pieces.to_pieces,
                                 pieces.from_pieces,
                                 matrices,
                                 radial_filter,
                                 slots,
                                 number_of_elements};
  };

  std::optional<DeviceTensorYlmFilter> volume{};
  if (filters_volume) {
    volume = make(std::nullopt);
  }
  std::optional<std::vector<std::optional<DeviceTensorYlmFilter>>> faces{};
  if (filters_faces) {
    faces.emplace();
    for (const Direction<3>& direction : face_directions) {
      faces->emplace_back(make(direction));
    }
  }
  return DeviceShellFilter{std::move(volume), std::move(faces), schedule,
                           std::move(slots)};
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
