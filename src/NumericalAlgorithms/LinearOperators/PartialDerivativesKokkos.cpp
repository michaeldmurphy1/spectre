// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "NumericalAlgorithms/LinearOperators/LogicalDerivativeStagesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/CollocationPoints.hpp"
#include "NumericalAlgorithms/Spectral/DifferentiationMatrix.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/ModalToNodalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/NodalToModalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/Parity.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeString.hpp"

namespace PartialDerivativesKokkos_detail {
Kokkos::Array<size_t, 9> inverse_jacobian_components() {
  Kokkos::Array<size_t, 9> result{};
  for (size_t logical = 0; logical < 3; ++logical) {
    for (size_t i = 0; i < 3; ++i) {
      result[logical * 3 + i] =
          InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>::get_storage_index(logical, i);
    }
  }
  return result;
}

std::pair<TeamPolicy, int> team_policy(
    const Kokkos::DefaultExecutionSpace& exec, const size_t league_size,
    const uint32_t buffer_points, const DerivativeScratch scratch,
    const size_t number_of_buffers, const size_t extra_shared_bytes) {
  // With room for the alignment of each buffer
  const size_t bytes =
      number_of_buffers * (buffer_points * sizeof(double) + 64);
  const auto shared_bytes =
      static_cast<size_t>(std::max(TeamPolicy::scratch_size_max(0), 0));
  const int level = scratch == DerivativeScratch::Automatic and
                            bytes + extra_shared_bytes <= shared_bytes
                        ? 0
                        : 1;
  TeamPolicy policy{exec, static_cast<int>(league_size), Kokkos::AUTO};
  if (level == 0) {
    policy.set_scratch_size(0, Kokkos::PerTeam(extra_shared_bytes + bytes));
  } else {
    policy.set_scratch_size(1, Kokkos::PerTeam(bytes));
    if (extra_shared_bytes > 0) {
      policy.set_scratch_size(0, Kokkos::PerTeam(extra_shared_bytes));
    }
  }
  return {policy, level};
}
}  // namespace PartialDerivativesKokkos_detail

namespace {
using PartialDerivativesKokkos_detail::MeshStages;
void append_stages(const std::vector<DeviceMatrixStages::Stage>& stages,
                   const Index<3>& extents, const std::string& what,
                   gsl::not_null<MeshStages*> result,
                   gsl::not_null<uint32_t*> stage_index,
                   gsl::not_null<std::vector<double>*> data);
}  // namespace

namespace PartialDerivativesKokkos_detail {
MeshStages stage_sequence(const std::vector<DeviceMatrixStages::Stage>& stages,
                          const Index<3>& extents,
                          const gsl::not_null<std::vector<double>*> data) {
  MeshStages result{};
  result.number_of_points = static_cast<uint32_t>(extents.product());
  result.buffer_points = result.number_of_points;
  for (size_t d = 0; d < 3; ++d) {
    result.extents[d] = static_cast<uint32_t>(extents[d]);
  }
  uint32_t stage_index = 0;
  append_stages(stages, extents, "a sequence of stages", make_not_null(&result),
                make_not_null(&stage_index), data);
  result.first_stage[0] = 0;
  result.number_of_stages[0] = stage_index;
  return result;
}
}  // namespace PartialDerivativesKokkos_detail

namespace {
using PartialDerivativesKokkos_detail::DerivativeStages;
using PartialDerivativesKokkos_detail::inverse_jacobian_components;
using PartialDerivativesKokkos_detail::logical_derivative;
using PartialDerivativesKokkos_detail::Member;
using PartialDerivativesKokkos_detail::partial_derivatives_buffers;
using PartialDerivativesKokkos_detail::partial_derivatives_of_source;
using PartialDerivativesKokkos_detail::scratch_buffer;
using PartialDerivativesKokkos_detail::ScratchView;
using PartialDerivativesKokkos_detail::StageDescription;
using PartialDerivativesKokkos_detail::team_policy;
using Stage = DeviceMatrixStages::Stage;

// The stages of the derivatives in each dimension
using HostDerivativeStages = std::array<std::vector<Stage>, 3>;

const Matrix& fourier_nodal_to_modal(const size_t number_of_points) {
  return Spectral::nodal_to_modal_matrix<Spectral::Basis::Fourier,
                                         Spectral::Quadrature::Equiangular>(
      number_of_points);
}

const Matrix& fourier_modal_to_nodal(const size_t number_of_points) {
  return Spectral::modal_to_nodal_matrix<Spectral::Basis::Fourier,
                                         Spectral::Quadrature::Equiangular>(
      number_of_points);
}

const Matrix& fourier_differentiation(const size_t number_of_points) {
  return Spectral::differentiation_matrix<Spectral::Basis::Fourier,
                                          Spectral::Quadrature::Equiangular>(
      number_of_points);
}

HostDerivativeStages tensor_product_stages(const Mesh<3>& mesh) {
  HostDerivativeStages result{};
  for (size_t d = 0; d < 3; ++d) {
    const Spectral::Basis basis = mesh.basis(d);
    if (basis != Spectral::Basis::Legendre and
        basis != Spectral::Basis::Chebyshev and
        basis != Spectral::Basis::Fourier and
        basis != Spectral::Basis::FiniteDifference) {
      ERROR("Logical derivatives on the device don't support the mesh "
            << mesh);
    }
    gsl::at(result, d).push_back(
        Stage{d, {Spectral::differentiation_matrix(mesh.slice_through(d))}});
  }
  return result;
}

// As the host's `cylinder_apply` in PartialDerivatives.tpp
HostDerivativeStages filled_cylinder_stages(const Mesh<3>& mesh) {
  if (mesh.basis(1) != Spectral::Basis::ZernikeB2 or
      mesh.quadrature(0) != Spectral::Quadrature::GaussRadauUpper or
      mesh.quadrature(1) != Spectral::Quadrature::Equiangular) {
    ERROR("Logical derivatives on the device don't support the mesh " << mesh);
  }
  const size_t number_of_radial_points = mesh.extents(0);
  const size_t number_of_phi_points = mesh.extents(1);
  if (number_of_phi_points % 2 != 1) {
    ERROR("Filled cylinders need an odd number of points in phi, not "
          << number_of_phi_points);
  }
  const Matrix& even_radial_derivative =
      Spectral::differentiation_matrix<Spectral::Basis::ZernikeB2,
                                       Spectral::Quadrature::GaussRadauUpper>(
          number_of_radial_points, Spectral::Parity::Even);
  const Matrix& odd_radial_derivative =
      Spectral::differentiation_matrix<Spectral::Basis::ZernikeB2,
                                       Spectral::Quadrature::GaussRadauUpper>(
          number_of_radial_points, Spectral::Parity::Odd);
  // The Fourier modes are m = 0, then the cosine and sine of m = 1, 2, ...
  std::vector<Matrix> radial_derivatives{};
  for (size_t mode = 0; mode < number_of_phi_points; ++mode) {
    const size_t m = (mode + 1) / 2;
    radial_derivatives.push_back(m % 2 == 0 ? even_radial_derivative
                                            : odd_radial_derivative);
  }
  HostDerivativeStages result{};
  result[0] = {Stage{1, {fourier_nodal_to_modal(number_of_phi_points)}},
               Stage{0, std::move(radial_derivatives), 1},
               Stage{1, {fourier_modal_to_nodal(number_of_phi_points)}}};
  result[1] = {Stage{1, {fourier_differentiation(number_of_phi_points)}}};
  result[2] = {
      Stage{2, {Spectral::differentiation_matrix(mesh.slice_through(2))}}};
  return result;
}

// The Fourier mode with the same m as `mode` but the other of the cosine and
// the sine, i.e. into which the derivative in phi takes `mode` (see the
// Fourier modes of `filled_cylinder_stages`)
size_t partner_mode(const size_t mode) {
  if (mode == 0) {
    return 0;
  }
  return mode % 2 == 1 ? mode + 1 : mode - 1;
}

// The angular derivatives that SPHEREPACK computes, as matrices in theta for
// each Fourier mode in phi (see `DeviceLogicalDerivatives`)
HostDerivativeStages spherical_shell_stages(const Mesh<3>& mesh) {
  const size_t number_of_theta_points = mesh.extents(1);
  const size_t number_of_phi_points = mesh.extents(2);
  if (mesh.basis(2) != Spectral::Basis::SphericalHarmonic or
      mesh.quadrature(1) != Spectral::Quadrature::Gauss or
      mesh.quadrature(2) != Spectral::Quadrature::Equiangular or
      number_of_phi_points != 2 * number_of_theta_points - 1) {
    ERROR("Logical derivatives on the device don't support the mesh " << mesh);
  }
  const size_t l_max = number_of_theta_points - 1;
  const ylm::Spherepack& ylm = ylm::get_spherepack_cache(l_max);
  const DataVector& phi =
      Spectral::collocation_points<Spectral::Basis::Fourier,
                                   Spectral::Quadrature::Equiangular>(
          number_of_phi_points);
  for (size_t i = 0; i < number_of_phi_points; ++i) {
    if (std::abs(phi[i] - ylm.phi_points()[i]) > 1.0e-14) {
      ERROR("The Fourier points in phi differ from the SPHEREPACK points: "
            << phi << " and " << ylm.phi_points());
    }
  }
  const Matrix& nodal_to_modal = fourier_nodal_to_modal(number_of_phi_points);
  const Matrix& modal_to_nodal = fourier_modal_to_nodal(number_of_phi_points);

  // Apply SPHEREPACK to the function that is the Fourier mode `mode` at the
  // theta point `theta_column` and zero at the other theta points, and read
  // the Fourier coefficients of the derivatives into column `theta_column` of
  // the matrices of the mode. The derivative in theta keeps the mode, and the
  // one in phi takes it to its partner mode; anything else is an error.
  std::vector<Matrix> theta_derivatives(
      number_of_phi_points,
      Matrix(number_of_theta_points, number_of_theta_points, 0.0));
  std::vector<Matrix> phi_derivatives = theta_derivatives;
  const size_t number_of_points = ylm.physical_size();
  DataVector function{number_of_points};
  std::array<DataVector, 2> derivatives{DataVector{number_of_points},
                                        DataVector{number_of_points}};
  double largest = 0.0;
  double largest_elsewhere = 0.0;
  for (size_t mode = 0; mode < number_of_phi_points; ++mode) {
    for (size_t theta_column = 0; theta_column < number_of_theta_points;
         ++theta_column) {
      // SPHEREPACK stores theta fastest
      function = 0.0;
      for (size_t j = 0; j < number_of_phi_points; ++j) {
        function[theta_column + number_of_theta_points * j] =
            modal_to_nodal(j, mode);
      }
      ylm.gradient(std::array{derivatives[0].data(), derivatives[1].data()},
                   function.data());
      for (size_t d = 0; d < 2; ++d) {
        const size_t output_mode = d == 0 ? mode : partner_mode(mode);
        auto& matrices = d == 0 ? theta_derivatives : phi_derivatives;
        for (size_t other_mode = 0; other_mode < number_of_phi_points;
             ++other_mode) {
          for (size_t i = 0; i < number_of_theta_points; ++i) {
            double coefficient = 0.0;
            for (size_t j = 0; j < number_of_phi_points; ++j) {
              coefficient +=
                  nodal_to_modal(other_mode, j) *
                  gsl::at(derivatives, d)[i + number_of_theta_points * j];
            }
            if (other_mode == output_mode) {
              matrices[mode](i, theta_column) = coefficient;
              largest = std::max(largest, std::abs(coefficient));
            } else {
              largest_elsewhere =
                  std::max(largest_elsewhere, std::abs(coefficient));
            }
          }
        }
      }
    }
  }
  if (largest_elsewhere > 1.0e-10 * largest) {
    ERROR("The SPHEREPACK derivatives mix Fourier modes in phi (by up to "
          << largest_elsewhere << " of " << largest
          << "), so they can't be applied mode by mode.");
  }
  // The coefficients of `mode` are in the slot of its partner after the
  // matrices in theta of the derivative in phi
  Matrix partner_modal_to_nodal{number_of_phi_points, number_of_phi_points};
  for (size_t mode = 0; mode < number_of_phi_points; ++mode) {
    for (size_t j = 0; j < number_of_phi_points; ++j) {
      partner_modal_to_nodal(j, mode) = modal_to_nodal(j, partner_mode(mode));
    }
  }

  HostDerivativeStages result{};
  result[0] = {
      Stage{0, {Spectral::differentiation_matrix(mesh.slice_through(0))}}};
  result[1] = {Stage{2, {nodal_to_modal}},
               Stage{1, std::move(theta_derivatives), 2},
               Stage{2, {modal_to_nodal}}};
  result[2] = {Stage{2, {nodal_to_modal}},
               Stage{1, std::move(phi_derivatives), 2},
               Stage{2, {std::move(partner_modal_to_nodal)}}};
  return result;
}

// Append the descriptions of the `stages`, applied in order to data with the
// `extents` (which they must keep), to `result` from `*stage_index` on, with
// their matrices and scales in `data`, naming `what` in errors
void append_stages(const std::vector<Stage>& stages, const Index<3>& extents,
                   const std::string& what,
                   const gsl::not_null<MeshStages*> result,
                   const gsl::not_null<uint32_t*> stage_index,
                   const gsl::not_null<std::vector<double>*> data) {
  Index<3> stage_extents = extents;
  for (const Stage& stage : stages) {
    if (*stage_index >= result->stages.size()) {
      ERROR("Too many stages (" << *stage_index + 1 << ") for " << what);
    }
    // Checked as `DeviceMatrixStages` checks them
    const size_t rows = stage.matrices.front().rows();
    const size_t columns = stage.matrices.front().columns();
    if (stage.dimension > 2 or columns != stage_extents[stage.dimension] or
        (stage.matrices.size() > 1 and
         (not stage.mode_dimension.has_value() or
          *stage.mode_dimension == stage.dimension or
          stage.matrices.size() != stage_extents[*stage.mode_dimension]))) {
      ERROR("A stage of " << what << " doesn't fit the extents "
                          << stage_extents);
    }
    StageDescription description{};
    description.dimension = static_cast<uint32_t>(stage.dimension);
    description.mode_dimension =
        static_cast<uint32_t>(stage.mode_dimension.value_or(0));
    description.scale_dimension = static_cast<uint32_t>(stage.scale_dimension);
    description.rows = static_cast<uint32_t>(rows);
    description.columns = static_cast<uint32_t>(columns);
    description.number_of_matrices =
        static_cast<uint32_t>(stage.matrices.size());
    description.matrix_offset = static_cast<uint32_t>(data->size());
    for (const Matrix& matrix : stage.matrices) {
      if (matrix.rows() != rows or matrix.columns() != columns) {
        ERROR("The matrices of a stage must have the same size");
      }
      for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
          data->push_back(matrix(row, column));
        }
      }
    }
    stage_extents[stage.dimension] = rows;
    if (not stage.scale.empty()) {
      description.scale_offset = static_cast<int32_t>(data->size());
      data->insert(data->end(), stage.scale.begin(), stage.scale.end());
    }
    result->stages[(*stage_index)++] = description;
    result->buffer_points = std::max(
        result->buffer_points, static_cast<uint32_t>(stage_extents.product()));
  }
  if (stage_extents != extents) {
    ERROR(what << " changes the extents " << extents << " to "
               << stage_extents);
  }
}

// The device description of the `stages` on a mesh with `extents`
DerivativeStages device_stages(const HostDerivativeStages& stages,
                               const Index<3>& extents) {
  DerivativeStages result{};
  std::vector<double> data{};
  uint32_t stage_index = 0;
  result.number_of_points = static_cast<uint32_t>(extents.product());
  for (size_t d = 0; d < 3; ++d) {
    result.extents[d] = static_cast<uint32_t>(extents[d]);
  }
  for (size_t d = 0; d < 3; ++d) {
    const auto& direction_stages = gsl::at(stages, d);
    if (direction_stages.empty() or direction_stages.size() > 3) {
      ERROR("The derivative in direction " << d << " has "
                                           << direction_stages.size()
                                           << " stages instead of 1 to 3.");
    }
    result.first_stage[d] = stage_index;
    result.number_of_stages[d] = static_cast<uint32_t>(direction_stages.size());
    append_stages(direction_stages, extents,
                  MakeString{} << "the derivative in direction " << d,
                  make_not_null(&result), make_not_null(&stage_index),
                  make_not_null(&data));
  }
  const Kokkos::View<double*> device_data{"DerivativeStages data", data.size()};
  const auto host_data = Kokkos::create_mirror_view(device_data);
  for (size_t i = 0; i < data.size(); ++i) {
    host_data(i) = data[i];
  }
  Kokkos::deep_copy(device_data, host_data);
  result.data = device_data;
  return result;
}

// The divergence with a team for each of its nine terms of each component and
// element, written to `terms` (indexed by point, term and component, and
// element), then summed in the order of the host, for meshes whose buffers
// don't fit in shared memory (see `DeviceDivergence`)
void divergence_by_terms(
    const Kokkos::DefaultExecutionSpace& exec,
    const DeviceMatrixStages::View& divergence,
    const DeviceMatrixStages::ConstView& fluxes,
    const DeviceMatrixStages::ConstView& inverse_jacobian,
    const Kokkos::View<size_t**>& components, const DerivativeStages& stages,
    const Kokkos::View<double***, Kokkos::LayoutLeft>& terms) {
  const size_t number_of_results = components.extent(0);
  const size_t number_of_elements = fluxes.extent(2);
  const size_t number_of_points = fluxes.extent(0);
  const Kokkos::Array<size_t, 9> jacobian_components =
      inverse_jacobian_components();
  // Each term `J^d_i \partial_d F^i` of each component and element, with
  // term index `3 i + d`
  const auto [policy, level] =
      team_policy(exec, 9 * number_of_results * number_of_elements,
                  stages.buffer_points, stages.scratch, 4);
  Kokkos::parallel_for(
      "DeviceDivergence::terms", policy, KOKKOS_LAMBDA(const Member& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t term = league_rank % 9;
        const size_t c = (league_rank / 9) % number_of_results;
        const size_t e = league_rank / (9 * number_of_results);
        const size_t flux_index = term / 3;
        const size_t d = term % 3;
        const uint32_t points = stages.number_of_points;
        const ScratchView flux = scratch_buffer(team, level, points);
        const ScratchView buffer_0 =
            scratch_buffer(team, level, stages.buffer_points);
        const ScratchView buffer_1 =
            scratch_buffer(team, level, stages.buffer_points);
        const ScratchView logical = scratch_buffer(team, level, points);
        const size_t source = components(c, flux_index);
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, points),
            [&](const uint32_t p) { flux(p) = fluxes(p, source, e); });
        team.team_barrier();
        logical_derivative(team, stages, stages.data, d, flux, buffer_0,
                           buffer_1, logical);
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, points), [&](const uint32_t p) {
              terms(p, term * number_of_results + c, e) =
                  inverse_jacobian(p, jacobian_components[d * 3 + flux_index],
                                   e) *
                  logical(p);
            });
      });
  // The terms summed in the order of the host, as `apply()`
  Kokkos::parallel_for(
      "DeviceDivergence::sum",
      Kokkos::MDRangePolicy<Kokkos::Rank<3, Kokkos::Iterate::Left>>(
          exec, {0, 0, 0},
          {number_of_points, number_of_results, number_of_elements}),
      KOKKOS_LAMBDA(const size_t p, const size_t c, const size_t e) {
        double result = 0.0 + terms(p, c, e);
        for (size_t term = 1; term < 9; ++term) {
          result += terms(p, term * number_of_results + c, e);
        }
        divergence(p, c, e) = result;
      });
}
}  // namespace

DeviceLogicalDerivatives::DeviceLogicalDerivatives(
    const Mesh<3>& mesh, const DerivativeScratch scratch)
    : mesh_(mesh) {
  HostDerivativeStages stages{};
  if (mesh.basis(1) == Spectral::Basis::SphericalHarmonic) {
    stages = spherical_shell_stages(mesh);
  } else if (mesh.basis(0) == Spectral::Basis::ZernikeB2) {
    stages = filled_cylinder_stages(mesh);
  } else {
    stages = tensor_product_stages(mesh);
  }
  stages_ = device_stages(stages, mesh.extents());
  stages_.scratch = scratch;
}

void DeviceLogicalDerivatives::apply(const Kokkos::DefaultExecutionSpace& exec,
                                     const View& logical_derivatives,
                                     const ConstView& u) {
  const size_t number_of_components = u.extent(1);
  const size_t number_of_elements = u.extent(2);
  ASSERT(logical_derivatives.extent(1) == 3 * number_of_components and
             u.extent(0) == stages_.number_of_points and
             logical_derivatives.extent(0) == stages_.number_of_points and
             logical_derivatives.extent(2) == number_of_elements,
         "The logical derivatives ("
             << logical_derivatives.extent(0) << " points, "
             << logical_derivatives.extent(1) << " components, "
             << logical_derivatives.extent(2) << " elements) don't fit u ("
             << u.extent(0) << " points, " << number_of_components
             << " components, " << number_of_elements << " elements) on "
             << mesh_);
  const auto stages = stages_;
  const auto [policy, level] =
      team_policy(exec, number_of_components * number_of_elements,
                  stages.buffer_points, stages.scratch, 4);
  Kokkos::parallel_for(
      "DeviceLogicalDerivatives", policy, KOKKOS_LAMBDA(const Member& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t c = league_rank % number_of_components;
        const size_t e = league_rank / number_of_components;
        const uint32_t points = stages.number_of_points;
        const ScratchView source = scratch_buffer(team, level, points);
        const ScratchView buffer_0 =
            scratch_buffer(team, level, stages.buffer_points);
        const ScratchView buffer_1 =
            scratch_buffer(team, level, stages.buffer_points);
        const ScratchView result = scratch_buffer(team, level, points);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, points),
                             [&](const uint32_t p) { source(p) = u(p, c, e); });
        team.team_barrier();
        for (size_t d = 0; d < 3; ++d) {
          logical_derivative(team, stages, stages.data, d, source, buffer_0,
                             buffer_1, result);
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, points), [&](const uint32_t p) {
                logical_derivatives(p, d * number_of_components + c, e) =
                    result(p);
              });
          team.team_barrier();
        }
      });
}

DevicePartialDerivatives::DevicePartialDerivatives(
    const Mesh<3>& mesh, const std::vector<std::array<size_t, 2>>& components,
    const DerivativeScratch scratch)
    : logical_derivatives_(mesh, scratch),
      number_of_results_(components.size()) {
  for (const auto& [d, source] : components) {
    if (d > 2) {
      ERROR("Can't take the derivative in direction " << d);
    }
    number_of_source_components_ =
        std::max(number_of_source_components_, source + 1);
  }
  results_of_source_ = Kokkos::View<int**>{"DevicePartialDerivatives results",
                                           number_of_source_components_, 3};
  const auto host_results = Kokkos::create_mirror_view(results_of_source_);
  Kokkos::deep_copy(host_results, -1);
  for (size_t c = 0; c < components.size(); ++c) {
    const auto& [d, source] = components[c];
    if (host_results(source, d) != -1) {
      ERROR("The derivative in direction " << d << " of component " << source
                                           << " is requested twice");
    }
    host_results(source, d) = static_cast<int>(c);
  }
  Kokkos::deep_copy(results_of_source_, host_results);
}

void DevicePartialDerivatives::apply(const Kokkos::DefaultExecutionSpace& exec,
                                     const View& derivatives,
                                     const ConstView& u,
                                     const ConstView& inverse_jacobian) {
  ASSERT(derivatives.extent(1) == number_of_results_ and
             u.extent(1) >= number_of_source_components_ and
             inverse_jacobian.extent(1) == 9,
         "The derivatives have "
             << derivatives.extent(1) << " components instead of "
             << number_of_results_ << ", u has " << u.extent(1)
             << " instead of at least " << number_of_source_components_
             << ", and the inverse Jacobian " << inverse_jacobian.extent(1));
  const size_t number_of_sources = number_of_source_components_;
  const size_t number_of_elements = u.extent(2);
  const auto results_of_source = results_of_source_;
  const Kokkos::Array<size_t, 9> jacobian_components =
      inverse_jacobian_components();
  const auto& stages = logical_derivatives_.stages();
  const auto [policy, level] = team_policy(
      exec, number_of_sources * number_of_elements, stages.buffer_points,
      stages.scratch, partial_derivatives_buffers);
  Kokkos::parallel_for(
      "DevicePartialDerivatives", policy, KOKKOS_LAMBDA(const Member& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t source = league_rank % number_of_sources;
        const size_t e = league_rank / number_of_sources;
        partial_derivatives_of_source(
            team, stages, stages.data, level, source, results_of_source,
            jacobian_components,
            [&](const uint32_t p) { return u(p, source, e); },
            [&](const uint32_t p, const size_t component) {
              return inverse_jacobian(p, component, e);
            },
            [&](const uint32_t p, const size_t c, const double value) {
              derivatives(p, c, e) = value;
            });
      });
}

DeviceDivergence::DeviceDivergence(
    const Mesh<3>& mesh, const std::vector<std::array<size_t, 3>>& components,
    const DerivativeScratch scratch)
    : logical_derivatives_(mesh, scratch) {
  components_ = Kokkos::View<size_t**>{"DeviceDivergence components",
                                       components.size(), 3};
  const auto host_components = Kokkos::create_mirror_view(components_);
  for (size_t c = 0; c < components.size(); ++c) {
    for (size_t i = 0; i < 3; ++i) {
      host_components(c, i) = gsl::at(components[c], i);
      number_of_source_components_ =
          std::max(number_of_source_components_, gsl::at(components[c], i) + 1);
    }
  }
  Kokkos::deep_copy(components_, host_components);
}

void DeviceDivergence::apply(const Kokkos::DefaultExecutionSpace& exec,
                             const View& divergence, const ConstView& fluxes,
                             const ConstView& inverse_jacobian) {
  ASSERT(divergence.extent(1) == components_.extent(0) and
             fluxes.extent(1) >= number_of_source_components_ and
             inverse_jacobian.extent(1) == 9,
         "The divergence has "
             << divergence.extent(1) << " components instead of "
             << components_.extent(0) << ", the fluxes have "
             << fluxes.extent(1) << " instead of at least "
             << number_of_source_components_ << ", and the inverse Jacobian "
             << inverse_jacobian.extent(1));
  const size_t number_of_results = components_.extent(0);
  const size_t number_of_elements = fluxes.extent(2);
  const auto components = components_;
  const Kokkos::Array<size_t, 9> jacobian_components =
      inverse_jacobian_components();
  const auto& stages = logical_derivatives_.stages();
  const auto [policy, level] =
      team_policy(exec, number_of_results * number_of_elements,
                  stages.buffer_points, stages.scratch, 5);
  if (level == 1) {
    // The buffers of an element don't fit in shared memory, so a team per
    // component and element would be few teams working in global memory:
    // each term of the divergence gets its own team instead
    const size_t number_of_points = fluxes.extent(0);
    if (terms_.extent(0) != number_of_points or
        terms_.extent(1) != 9 * number_of_results or
        terms_.extent(2) < number_of_elements) {
      terms_ = Kokkos::View<double***, Kokkos::LayoutLeft>{
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                             "DeviceDivergence terms"),
          number_of_points, 9 * number_of_results, number_of_elements};
    }
    divergence_by_terms(exec, divergence, fluxes, inverse_jacobian, components_,
                        stages, terms_);
    return;
  }
  Kokkos::parallel_for(
      "DeviceDivergence", policy, KOKKOS_LAMBDA(const Member& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t c = league_rank % number_of_results;
        const size_t e = league_rank / number_of_results;
        PartialDerivativesKokkos_detail::divergence_of_component(
            team, stages, stages.data, level, c, components,
            jacobian_components,
            [&](const uint32_t p, const size_t source) {
              return fluxes(p, source, e);
            },
            [&](const uint32_t p, const size_t component) {
              return inverse_jacobian(p, component, e);
            },
            [&](const uint32_t p, const double value) {
              divergence(p, c, e) = value;
            });
      });
}

DeviceDerivativesOfSeveralMeshes::DeviceDerivativesOfSeveralMeshes(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Mesh<3>>& slot_meshes,
    const std::vector<std::array<size_t, 2>>& derivative_components,
    const std::vector<std::array<size_t, 3>>& divergence_components) {
  using PartialDerivativesKokkos_detail::MeshStages;
  const size_t number_of_slots = slot_meshes.size();
  // The stages of the distinct meshes with their matrices in one array, the
  // mesh of each slot and the first grid point of each slot
  std::vector<MeshStages> host_stages{};
  std::vector<double> data{};
  std::vector<uint32_t> slot_mesh(number_of_slots);
  std::vector<size_t> offsets(number_of_slots + 1, 0);
  for (size_t slot = 0; slot < number_of_slots; ++slot) {
    const Mesh<3>& mesh = slot_meshes[slot];
    if (slot == 0 or mesh != slot_meshes[slot - 1]) {
      const DeviceLogicalDerivatives logical{mesh};
      MeshStages stages = static_cast<const MeshStages&>(logical.stages());
      const auto host_data = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, logical.stages().data);
      const auto base = static_cast<uint32_t>(data.size());
      for (size_t k = 0; k < host_data.extent(0); ++k) {
        data.push_back(host_data(k));
      }
      const uint32_t number_of_stages = stages.number_of_stages[0] +
                                        stages.number_of_stages[1] +
                                        stages.number_of_stages[2];
      for (uint32_t k = 0; k < number_of_stages; ++k) {
        stages.stages[k].matrix_offset += base;
        if (stages.stages[k].scale_offset >= 0) {
          stages.stages[k].scale_offset += static_cast<int32_t>(base);
        }
      }
      host_stages.push_back(stages);
    }
    slot_mesh[slot] = static_cast<uint32_t>(host_stages.size() - 1);
    offsets[slot + 1] = offsets[slot] + mesh.number_of_grid_points();
    // The bins by the number of grid points rounded up to a power of two (the
    // slots are sorted by the number of grid points of their mesh)
    const size_t bin_size = std::bit_ceil(mesh.number_of_grid_points());
    if (bins_.empty() or
        std::bit_ceil(
            slot_meshes[bins_.back().first_slot].number_of_grid_points()) !=
            bin_size) {
      bins_.push_back(Bin{.first_slot = slot, .end_slot = slot});
    }
    bins_.back().end_slot = slot + 1;
    bins_.back().buffer_points =
        std::max(bins_.back().buffer_points, host_stages.back().buffer_points);
  }
  const auto to_device = [&exec]<typename T>(const std::vector<T>& values,
                                             const std::string& label) {
    Kokkos::View<T*> result{Kokkos::view_alloc(exec, label), values.size()};
    const auto host = Kokkos::create_mirror_view(result);
    for (size_t k = 0; k < values.size(); ++k) {
      host(k) = values[k];
    }
    Kokkos::deep_copy(exec, result, host);
    exec.fence("DeviceDerivativesOfSeveralMeshes");
    return result;
  };
  meshes_ = to_device(host_stages, "DeviceDerivativesOfSeveralMeshes stages");
  data_ = to_device(data, "DeviceDerivativesOfSeveralMeshes data");
  slot_meshes_ =
      to_device(slot_mesh, "DeviceDerivativesOfSeveralMeshes meshes");
  offsets_ = to_device(offsets, "DeviceDerivativesOfSeveralMeshes offsets");

  // As `DevicePartialDerivatives`
  number_of_derivative_results_ = derivative_components.size();
  for (const auto& [d, source] : derivative_components) {
    number_of_derivative_sources_ =
        std::max(number_of_derivative_sources_, source + 1);
  }
  const Kokkos::View<int**> results{"DeviceDerivativesOfSeveralMeshes results",
                                    number_of_derivative_sources_, 3};
  const auto host_results = Kokkos::create_mirror_view(results);
  Kokkos::deep_copy(host_results, -1);
  for (size_t c = 0; c < derivative_components.size(); ++c) {
    const auto& [d, source] = derivative_components[c];
    host_results(source, d) = static_cast<int>(c);
  }
  Kokkos::deep_copy(results, host_results);
  results_of_source_ = results;
  // As `DeviceDivergence`
  const Kokkos::View<size_t**> components{
      "DeviceDerivativesOfSeveralMeshes divergence components",
      divergence_components.size(), 3};
  const auto host_components = Kokkos::create_mirror_view(components);
  for (size_t c = 0; c < divergence_components.size(); ++c) {
    for (size_t i = 0; i < 3; ++i) {
      host_components(c, i) = gsl::at(divergence_components[c], i);
      number_of_divergence_sources_ =
          std::max(number_of_divergence_sources_,
                   gsl::at(divergence_components[c], i) + 1);
    }
  }
  Kokkos::deep_copy(components, host_components);
  divergence_components_ = components;
}

void DeviceDerivativesOfSeveralMeshes::partial_derivatives(
    const Kokkos::DefaultExecutionSpace& exec, const View& derivatives,
    const ConstView& u, const ConstView& inverse_jacobian) const {
  ASSERT(derivatives.extent(2) == 1 and u.extent(2) == 1 and
             inverse_jacobian.extent(2) == 1 and
             derivatives.extent(1) == number_of_derivative_results_ and
             u.extent(1) >= number_of_derivative_sources_,
         "The derivatives (" << derivatives.extent(1) << " components) and u ("
                             << u.extent(1)
                             << " components) must be batches of all grid "
                                "points with the components of the operator");
  const size_t number_of_sources = number_of_derivative_sources_;
  const auto meshes = meshes_;
  const auto data = data_;
  const auto slot_meshes = slot_meshes_;
  const auto offsets = offsets_;
  const auto results_of_source = results_of_source_;
  const Kokkos::Array<size_t, 9> jacobian_components =
      inverse_jacobian_components();
  for (const Bin& bin : bins_) {
    const size_t first_slot = bin.first_slot;
    const auto [policy, level] =
        team_policy(exec, number_of_sources * (bin.end_slot - bin.first_slot),
                    bin.buffer_points, DerivativeScratch::Automatic,
                    partial_derivatives_buffers);
    Kokkos::parallel_for(
        "DeviceDerivativesOfSeveralMeshes::partial_derivatives", policy,
        KOKKOS_LAMBDA(const Member& team) {
          const auto league_rank = static_cast<size_t>(team.league_rank());
          const size_t source = league_rank % number_of_sources;
          const size_t slot = first_slot + league_rank / number_of_sources;
          const size_t offset = offsets(slot);
          partial_derivatives_of_source(
              team, meshes(slot_meshes(slot)), data, level, source,
              results_of_source, jacobian_components,
              [&](const uint32_t p) { return u(offset + p, source, 0); },
              [&](const uint32_t p, const size_t component) {
                return inverse_jacobian(offset + p, component, 0);
              },
              [&](const uint32_t p, const size_t c, const double value) {
                derivatives(offset + p, c, 0) = value;
              });
        });
  }
}

void DeviceDerivativesOfSeveralMeshes::divergence(
    const Kokkos::DefaultExecutionSpace& exec, const View& divergence,
    const ConstView& fluxes, const ConstView& inverse_jacobian) const {
  const size_t number_of_results = divergence_components_.extent(0);
  ASSERT(divergence.extent(2) == 1 and fluxes.extent(2) == 1 and
             inverse_jacobian.extent(2) == 1 and
             divergence.extent(1) == number_of_results and
             fluxes.extent(1) >= number_of_divergence_sources_,
         "The divergence (" << divergence.extent(1) << " components) and the "
                            << "fluxes (" << fluxes.extent(1)
                            << " components) must be batches of all grid "
                               "points with the components of the operator");
  const auto meshes = meshes_;
  const auto data = data_;
  const auto slot_meshes = slot_meshes_;
  const auto offsets = offsets_;
  const auto components = divergence_components_;
  const Kokkos::Array<size_t, 9> jacobian_components =
      inverse_jacobian_components();
  for (const Bin& bin : bins_) {
    const size_t first_slot = bin.first_slot;
    const auto [policy, level] =
        team_policy(exec, number_of_results * (bin.end_slot - bin.first_slot),
                    bin.buffer_points, DerivativeScratch::Automatic,
                    PartialDerivativesKokkos_detail::divergence_buffers);
    Kokkos::parallel_for(
        "DeviceDerivativesOfSeveralMeshes::divergence", policy,
        KOKKOS_LAMBDA(const Member& team) {
          const auto league_rank = static_cast<size_t>(team.league_rank());
          const size_t c = league_rank % number_of_results;
          const size_t slot = first_slot + league_rank / number_of_results;
          const size_t offset = offsets(slot);
          PartialDerivativesKokkos_detail::divergence_of_component(
              team, meshes(slot_meshes(slot)), data, level, c, components,
              jacobian_components,
              [&](const uint32_t p, const size_t source) {
                return fluxes(offset + p, source, 0);
              },
              [&](const uint32_t p, const size_t component) {
                return inverse_jacobian(offset + p, component, 0);
              },
              [&](const uint32_t p, const double value) {
                divergence(offset + p, c, 0) = value;
              });
        });
  }
}

#endif  // SPECTRE_KOKKOS
