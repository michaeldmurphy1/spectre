// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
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

namespace {
using PartialDerivativesKokkos_detail::DerivativeStages;
using PartialDerivativesKokkos_detail::StageDescription;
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
        basis != Spectral::Basis::Fourier) {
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

// The storage indices of the components (logical index, spatial index) of the
// inverse Jacobian, at `logical * 3 + spatial`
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
    Index<3> stage_extents = extents;
    for (const Stage& stage : direction_stages) {
      // Checked as `DeviceMatrixStages` checks them
      const size_t rows = stage.matrices.front().rows();
      const size_t columns = stage.matrices.front().columns();
      if (stage.dimension > 2 or columns != stage_extents[stage.dimension] or
          (stage.matrices.size() > 1 and
           (not stage.mode_dimension.has_value() or
            *stage.mode_dimension == stage.dimension or
            stage.matrices.size() != stage_extents[*stage.mode_dimension]))) {
        ERROR("A stage of the derivative in direction "
              << d << " doesn't fit the extents " << stage_extents);
      }
      StageDescription description{};
      description.dimension = static_cast<uint32_t>(stage.dimension);
      description.mode_dimension =
          static_cast<uint32_t>(stage.mode_dimension.value_or(0));
      description.scale_dimension =
          static_cast<uint32_t>(stage.scale_dimension);
      description.rows = static_cast<uint32_t>(rows);
      description.columns = static_cast<uint32_t>(columns);
      description.number_of_matrices =
          static_cast<uint32_t>(stage.matrices.size());
      description.matrix_offset = static_cast<uint32_t>(data.size());
      for (const Matrix& matrix : stage.matrices) {
        if (matrix.rows() != rows or matrix.columns() != columns) {
          ERROR("The matrices of a stage must have the same size");
        }
        for (size_t row = 0; row < rows; ++row) {
          for (size_t column = 0; column < columns; ++column) {
            data.push_back(matrix(row, column));
          }
        }
      }
      stage_extents[stage.dimension] = rows;
      if (not stage.scale.empty()) {
        description.scale_offset = static_cast<int32_t>(data.size());
        data.insert(data.end(), stage.scale.begin(), stage.scale.end());
      }
      result.stages[stage_index++] = description;
      result.buffer_points = std::max(
          result.buffer_points, static_cast<uint32_t>(stage_extents.product()));
    }
    if (stage_extents != extents) {
      ERROR("The derivative in direction " << d << " changes the extents "
                                           << extents << " to "
                                           << stage_extents);
    }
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

using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
using Member = TeamPolicy::member_type;

// A buffer of a team in scratch memory
using ScratchView =
    Kokkos::View<double*, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// Apply the `stage` (with its matrices and scale in `data`) to `in` (with
// `extents`, updated to those of `out`), writing `out`, with the threads of
// the `team`
KOKKOS_FUNCTION void apply_stage(const Member& team,
                                 const StageDescription& stage,
                                 const Kokkos::View<const double*>& data,
                                 const ScratchView& in, const ScratchView& out,
                                 Kokkos::Array<uint32_t, 3>& extents) {
  Kokkos::Array<uint32_t, 3> out_extents = extents;
  out_extents[stage.dimension] = stage.rows;
  const uint32_t number_of_points =
      out_extents[0] * out_extents[1] * out_extents[2];
  uint32_t stride = 1;
  if (stage.dimension == 1) {
    stride = extents[0];
  } else if (stage.dimension == 2) {
    stride = extents[0] * extents[1];
  }
  const uint32_t in_extent_0 = extents[0];
  const uint32_t in_extent_1 = extents[1];
  Kokkos::parallel_for(
      Kokkos::TeamThreadRange(team, number_of_points), [&](const uint32_t p) {
        Kokkos::Array<uint32_t, 3> index{p % out_extents[0],
                                         (p / out_extents[0]) % out_extents[1],
                                         p / (out_extents[0] * out_extents[1])};
        const uint32_t row = index[stage.dimension];
        const uint32_t matrix =
            stage.number_of_matrices == 1 ? 0 : index[stage.mode_dimension];
        const uint32_t scale_index = index[stage.scale_dimension];
        // The input point with index 0 in the stage's dimension
        index[stage.dimension] = 0;
        const uint32_t first =
            index[0] + in_extent_0 * (index[1] + in_extent_1 * index[2]);
        const size_t matrix_row =
            stage.matrix_offset +
            static_cast<size_t>(matrix * stage.rows + row) * stage.columns;
        double result = 0.0;
        for (uint32_t column = 0; column < stage.columns; ++column) {
          result += data(matrix_row + column) * in(first + column * stride);
        }
        if (stage.scale_offset >= 0) {
          result *= data(static_cast<size_t>(stage.scale_offset) + scale_index);
        }
        out(p) = result;
      });
  team.team_barrier();
  extents = out_extents;
}

// The logical derivative in direction `d` of `source` into `result` (both
// with all points), with the two `buffers` for intermediate results
KOKKOS_FUNCTION void logical_derivative(
    const Member& team, const DerivativeStages& stages, const size_t d,
    const ScratchView& source, const ScratchView& buffer_0,
    const ScratchView& buffer_1, const ScratchView& result) {
  Kokkos::Array<uint32_t, 3> extents = stages.extents;
  const uint32_t number_of_stages = stages.number_of_stages[d];
  ScratchView in = source;
  for (uint32_t s = 0; s < number_of_stages; ++s) {
    ScratchView out = result;
    if (s + 1 < number_of_stages) {
      out = s % 2 == 0 ? buffer_0 : buffer_1;
    }
    apply_stage(team, stages.stages[stages.first_stage[d] + s], stages.data, in,
                out, extents);
    in = out;
  }
}

// A team policy of `league_size` teams, each with `number_of_buffers` scratch
// buffers of `stages.buffer_points` points, in level 0 scratch (the GPU's
// shared memory) if they fit, otherwise in level 1 (global memory). Returns
// the policy and the level.
std::pair<TeamPolicy, int> team_policy(
    const Kokkos::DefaultExecutionSpace& exec, const size_t league_size,
    const DerivativeStages& stages, const size_t number_of_buffers) {
  // With room for the alignment of each buffer
  const size_t bytes =
      number_of_buffers * (stages.buffer_points * sizeof(double) + 64);
  const auto shared_bytes =
      static_cast<size_t>(std::max(TeamPolicy::scratch_size_max(0), 0));
  const int level =
      stages.scratch == DerivativeScratch::Automatic and bytes <= shared_bytes
          ? 0
          : 1;
  TeamPolicy policy{exec, static_cast<int>(league_size), Kokkos::AUTO};
  policy.set_scratch_size(level, Kokkos::PerTeam(bytes));
  return {policy, level};
}

// A scratch buffer of `points` points of the team
KOKKOS_FUNCTION ScratchView scratch_buffer(const Member& team, const int level,
                                           const uint32_t points) {
  return ScratchView{team.team_scratch(level), points};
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
      team_policy(exec, 9 * number_of_results * number_of_elements, stages, 4);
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
        logical_derivative(team, stages, d, flux, buffer_0, buffer_1, logical);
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
      team_policy(exec, number_of_components * number_of_elements, stages, 4);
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
          logical_derivative(team, stages, d, source, buffer_0, buffer_1,
                             result);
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
  const auto [policy, level] =
      team_policy(exec, number_of_sources * number_of_elements, stages, 6);
  Kokkos::parallel_for(
      "DevicePartialDerivatives", policy, KOKKOS_LAMBDA(const Member& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t source = league_rank % number_of_sources;
        const size_t e = league_rank / number_of_sources;
        const uint32_t points = stages.number_of_points;
        const ScratchView u_of_source = scratch_buffer(team, level, points);
        const ScratchView buffer_0 =
            scratch_buffer(team, level, stages.buffer_points);
        const ScratchView buffer_1 =
            scratch_buffer(team, level, stages.buffer_points);
        Kokkos::Array<ScratchView, 3> logical{};
        for (size_t d = 0; d < 3; ++d) {
          logical[d] = scratch_buffer(team, level, points);
        }
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, points),
            [&](const uint32_t p) { u_of_source(p) = u(p, source, e); });
        team.team_barrier();
        for (size_t d = 0; d < 3; ++d) {
          logical_derivative(team, stages, d, u_of_source, buffer_0, buffer_1,
                             logical[d]);
        }
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, points), [&](const uint32_t p) {
              for (size_t d = 0; d < 3; ++d) {
                const int c = results_of_source(source, d);
                if (c < 0) {
                  continue;
                }
                // As `partial_derivatives_impl` on the host
                double result = inverse_jacobian(p, jacobian_components[d], e) *
                                logical[0](p);
                for (size_t logical_index = 1; logical_index < 3;
                     ++logical_index) {
                  result +=
                      inverse_jacobian(
                          p, jacobian_components[logical_index * 3 + d], e) *
                      logical[logical_index](p);
                }
                derivatives(p, static_cast<size_t>(c), e) = result;
              }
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
      team_policy(exec, number_of_results * number_of_elements, stages, 5);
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
        const uint32_t points = stages.number_of_points;
        const ScratchView flux = scratch_buffer(team, level, points);
        const ScratchView buffer_0 =
            scratch_buffer(team, level, stages.buffer_points);
        const ScratchView buffer_1 =
            scratch_buffer(team, level, stages.buffer_points);
        const ScratchView logical = scratch_buffer(team, level, points);
        const ScratchView result = scratch_buffer(team, level, points);
        // As `divergence` on the host, in its order of the terms
        for (size_t flux_index = 0; flux_index < 3; ++flux_index) {
          const size_t source = components(c, flux_index);
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, points),
              [&](const uint32_t p) { flux(p) = fluxes(p, source, e); });
          team.team_barrier();
          for (size_t d = 0; d < 3; ++d) {
            logical_derivative(team, stages, d, flux, buffer_0, buffer_1,
                               logical);
            const bool first = flux_index == 0 and d == 0;
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, points), [&](const uint32_t p) {
                  const double term =
                      inverse_jacobian(
                          p, jacobian_components[d * 3 + flux_index], e) *
                      logical(p);
                  result(p) = first ? 0.0 + term : result(p) + term;
                });
            team.team_barrier();
          }
        }
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, points),
            [&](const uint32_t p) { divergence(p, c, e) = result(p); });
      });
}

#endif  // SPECTRE_KOKKOS
