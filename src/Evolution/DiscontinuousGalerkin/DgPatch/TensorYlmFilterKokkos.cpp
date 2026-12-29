// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/SimpleSparseMatrix.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/ModalToNodalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/NodalToModalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "NumericalAlgorithms/TensorYlm/Filter.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Literals.hpp"

namespace evolution::dg::dg_patch {
namespace {
using Stage = DeviceMatrixStages::Stage;
using Transform = DeviceTensorYlmFilter::Transform;
using Geometry = DeviceTensorYlmFilter::Geometry;
using Buffer = Kokkos::View<double***, Kokkos::LayoutLeft,
                            Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using Matrix3 = Kokkos::Array<double, 9>;

// The SPHEREPACK transforms between the angular points (theta, phi) and the
// spectral coefficients, factored as stages: a Fourier transform in phi and a
// matrix in theta for each Fourier mode q. The coefficients of the mode q are
// at the points (k, q) of the modal grid, k < `rows`; `modal_index[s]` is the
// index k + rows * q of SPHEREPACK's coefficient s, or -1 for the unused
// coefficients.
struct SpherepackStages {
  std::vector<Stage> to_modes{};
  std::vector<Stage> from_modes{};
  size_t rows = 0;
  std::vector<int64_t> modal_index{};
};

// Extracted from SPHEREPACK by transforming delta functions in theta times
// Fourier modes in phi, and single coefficients
SpherepackStages spherepack_stages(const size_t l_max) {
  const auto& ylm = ::ylm::get_spherepack_cache(l_max);
  const size_t number_of_thetas = ylm.physical_extents()[0];
  const size_t number_of_phis = ylm.physical_extents()[1];
  const size_t number_of_angles = ylm.physical_size();
  const size_t number_of_modes = ylm.spectral_size();
  const Matrix& fourier_to_modes =
      Spectral::nodal_to_modal_matrix<Spectral::Basis::Fourier,
                                      Spectral::Quadrature::Equiangular>(
          number_of_phis);
  const Matrix& fourier_from_modes =
      Spectral::modal_to_nodal_matrix<Spectral::Basis::Fourier,
                                      Spectral::Quadrature::Equiangular>(
          number_of_phis);
  DataVector points{number_of_angles, 0.0};
  DataVector modes{number_of_modes, 0.0};
  // The analysis of theta point t times Fourier mode q, at [q][t]
  std::vector<std::vector<DataVector>> analysis(
      number_of_phis, std::vector<DataVector>(number_of_thetas));
  double largest = 0.0;
  for (size_t q = 0; q < number_of_phis; ++q) {
    for (size_t t = 0; t < number_of_thetas; ++t) {
      points = 0.0;
      for (size_t p = 0; p < number_of_phis; ++p) {
        points[t + number_of_thetas * p] = fourier_from_modes(p, q);
      }
      ylm.phys_to_spec(make_not_null(modes.data()),
                       make_not_null(std::as_const(points).data()));
      analysis[q][t] = modes;
      largest = std::max(largest, max(abs(modes)));
    }
  }
  // The coefficients of each Fourier mode
  SpherepackStages result{};
  result.modal_index.assign(number_of_modes, -1);
  std::vector<std::vector<size_t>> coefficients_of_mode(number_of_phis);
  for (size_t q = 0; q < number_of_phis; ++q) {
    for (size_t s = 0; s < number_of_modes; ++s) {
      bool used = false;
      for (size_t t = 0; t < number_of_thetas; ++t) {
        used = used or std::abs(analysis[q][t][s]) > 1.0e-13 * largest;
      }
      if (not used) {
        continue;
      }
      if (result.modal_index[s] != -1) {
        ERROR("The SPHEREPACK coefficient "
              << s << " depends on several Fourier modes in phi");
      }
      result.modal_index[s] = 0;
      coefficients_of_mode[q].push_back(s);
    }
    result.rows = std::max(result.rows, coefficients_of_mode[q].size());
  }
  std::vector<Matrix> to_theta_modes{};
  std::vector<Matrix> from_theta_modes{};
  for (size_t q = 0; q < number_of_phis; ++q) {
    const auto& coefficients = coefficients_of_mode[q];
    Matrix to(result.rows, number_of_thetas, 0.0);
    Matrix from(number_of_thetas, result.rows, 0.0);
    for (size_t k = 0; k < coefficients.size(); ++k) {
      const size_t s = coefficients[k];
      result.modal_index[s] = static_cast<int64_t>(k + result.rows * q);
      for (size_t t = 0; t < number_of_thetas; ++t) {
        to(k, t) = analysis[q][t][s];
      }
      // The synthesis of the coefficient, as Fourier modes in phi
      modes = 0.0;
      modes[s] = 1.0;
      ylm.spec_to_phys(make_not_null(points.data()),
                       make_not_null(std::as_const(modes).data()));
      for (size_t t = 0; t < number_of_thetas; ++t) {
        for (size_t mode = 0; mode < number_of_phis; ++mode) {
          double value = 0.0;
          for (size_t p = 0; p < number_of_phis; ++p) {
            value +=
                fourier_to_modes(mode, p) * points[t + number_of_thetas * p];
          }
          if (mode == q) {
            from(t, k) = value;
          } else if (std::abs(value) > 1.0e-12) {
            ERROR("The SPHEREPACK synthesis of the coefficient "
                  << s << " has the Fourier mode " << mode
                  << " in phi besides the mode " << q);
          }
        }
      }
    }
    to_theta_modes.push_back(std::move(to));
    from_theta_modes.push_back(std::move(from));
  }
  // The unused coefficients (e.g. l < m) don't contribute to the synthesis
  for (size_t s = 0; s < number_of_modes; ++s) {
    if (result.modal_index[s] != -1) {
      continue;
    }
    modes = 0.0;
    modes[s] = 1.0;
    ylm.spec_to_phys(make_not_null(points.data()),
                     make_not_null(std::as_const(modes).data()));
    if (max(abs(points)) > 1.0e-12) {
      ERROR("The SPHEREPACK coefficient "
            << s << " isn't set by the analysis but is used by the synthesis");
    }
  }
  result.to_modes = {Stage{2, {fourier_to_modes}},
                     Stage{1, std::move(to_theta_modes), 2}};
  result.from_modes = {Stage{1, std::move(from_theta_modes), 2},
                       Stage{2, {fourier_from_modes}}};
  return result;
}

const SimpleSparseMatrix& piece_matrix(
    const ylm::TensorYlm::FilterMatrixHolder& matrices,
    const DeviceTensorYlmFilter::MatrixKind kind) {
  using MatrixKind = DeviceTensorYlmFilter::MatrixKind;
  const auto& matrix = [&]() -> const std::optional<SimpleSparseMatrix>& {
    switch (kind) {
      case MatrixKind::Scalar:
        return matrices.scalar;
      case MatrixKind::I:
        return matrices.i;
      case MatrixKind::Ii:
        return matrices.ii;
      case MatrixKind::Ij:
        return matrices.ij;
      case MatrixKind::Kii:
        return matrices.kii;
      default:
        ERROR("Unknown matrix kind " << static_cast<int>(kind));
    }
  }();
  if (not matrix.has_value()) {
    ERROR("The TensorYlm filter matrices don't have the matrix of kind "
          << static_cast<int>(kind));
  }
  return *matrix;
}

template <typename T>
Kokkos::View<T*> to_device(const std::vector<T>& values, const char* label) {
  Kokkos::View<T*> result{label, values.size()};
  const auto host = Kokkos::create_mirror_view(result);
  for (size_t i = 0; i < values.size(); ++i) {
    host(i) = values[i];
  }
  Kokkos::deep_copy(result, host);
  return result;
}

KOKKOS_FUNCTION Matrix3 inverse(const Matrix3& m) {
  const double c00 = m[4] * m[8] - m[5] * m[7];
  const double c01 = m[5] * m[6] - m[3] * m[8];
  const double c02 = m[3] * m[7] - m[4] * m[6];
  const double inverse_determinant =
      1.0 / (m[0] * c00 + m[1] * c01 + m[2] * c02);
  return {c00 * inverse_determinant,
          (m[2] * m[7] - m[1] * m[8]) * inverse_determinant,
          (m[1] * m[5] - m[2] * m[4]) * inverse_determinant,
          c01 * inverse_determinant,
          (m[0] * m[8] - m[2] * m[6]) * inverse_determinant,
          (m[2] * m[3] - m[0] * m[5]) * inverse_determinant,
          c02 * inverse_determinant,
          (m[1] * m[6] - m[0] * m[7]) * inverse_determinant,
          (m[0] * m[4] - m[1] * m[3]) * inverse_determinant};
}

void gather(const Kokkos::DefaultExecutionSpace& exec,
            const Buffer& destination,
            const DeviceTensorYlmFilter::View& source,
            const Kokkos::View<const size_t*>& slots) {
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::DeviceTensorYlmFilter::gather",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>{
          exec,
          {0, 0, 0},
          {destination.extent(0), destination.extent(1),
           destination.extent(2)}},
      KOKKOS_LAMBDA(const size_t p, const size_t c, const size_t e) {
        destination(p, c, e) = source(p, c, slots(e));
      });
}

void scatter(const Kokkos::DefaultExecutionSpace& exec,
             const DeviceTensorYlmFilter::View& destination,
             const Buffer& source, const Kokkos::View<const size_t*>& slots) {
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::DeviceTensorYlmFilter::scatter",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>{
          exec,
          {0, 0, 0},
          {source.extent(0), source.extent(1), source.extent(2)}},
      KOKKOS_LAMBDA(const size_t p, const size_t c, const size_t e) {
        destination(p, c, slots(e)) = source(p, c, e);
      });
}

// The components of `destination` from those of `source` by the
// `transforms`, with the Jacobians of the `geometry` (if any). From the
// variables to the pieces (`to_pieces`) the frame changes from inertial to
// grid, else from grid to inertial.
void transform(const Kokkos::DefaultExecutionSpace& exec,
               const Buffer& destination, const Buffer& source,
               const Kokkos::View<const Transform*>& transforms,
               const std::optional<Geometry>& geometry,
               const Kokkos::View<const size_t*>& slots,
               const Index<3>& volume_extents, const size_t face_dimension,
               const bool upper_face, const bool to_pieces) {
  const size_t number_of_components = transforms.extent(0);
  const auto range =
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<2>>{
          exec, {0, 0}, {destination.extent(0), destination.extent(2)}};
  if (not geometry.has_value()) {
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceTensorYlmFilter::copy_components",
        range, KOKKOS_LAMBDA(const size_t p, const size_t e) {
          for (size_t d = 0; d < number_of_components; ++d) {
            const Transform& t = transforms(d);
            const auto& f = t.free_indices;
            destination(p, d, e) =
                source(p, t.sources[f[0] + 3 * (f[1] + 3 * f[2])], e);
          }
        });
    return;
  }
  const auto logical_to_grid = geometry->logical_to_grid;
  const auto logical_to_inertial = geometry->logical_to_inertial;
  const auto grid_components = geometry->logical_to_grid_components;
  const auto inertial_components = geometry->logical_to_inertial_components;
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::DeviceTensorYlmFilter::transform_components",
      range, KOKKOS_LAMBDA(const size_t p, const size_t e) {
        const size_t volume_point =
            face_dimension < 3
                ? ::dg::volume_point_on_face(volume_extents, face_dimension,
                                             upper_face, p)
                : p;
        const size_t slot = slots(e);
        Matrix3 grid_inverse_jacobian{};
        Matrix3 inertial_inverse_jacobian{};
        for (size_t i = 0; i < 9; ++i) {
          grid_inverse_jacobian[i] =
              logical_to_grid(volume_point, grid_components[i], slot);
          inertial_inverse_jacobian[i] =
              logical_to_inertial(volume_point, inertial_components[i], slot);
        }
        // q(a, b) = d x_grid^a / d x_inertial^b, j(a, b) = d x_inertial^a /
        // d x_grid^b
        const Matrix3 grid_jacobian = inverse(grid_inverse_jacobian);
        Matrix3 q{};
        for (size_t a = 0; a < 3; ++a) {
          for (size_t b = 0; b < 3; ++b) {
            double value = 0.0;
            for (size_t i = 0; i < 3; ++i) {
              value += grid_jacobian[a * 3 + i] *
                       inertial_inverse_jacobian[i * 3 + b];
            }
            q[a * 3 + b] = value;
          }
        }
        const Matrix3 j = inverse(q);
        // d x_source^i / d x_destination^f, as (i, f)
        const Matrix3& lower = to_pieces ? j : q;
        const Matrix3& upper = to_pieces ? q : j;
        for (size_t d = 0; d < number_of_components; ++d) {
          const Transform& t = transforms(d);
          const auto& f = t.free_indices;
          const Matrix3& m = t.upper_indices ? upper : lower;
          // T(i, f) = m(i, f) for lower and m(f, i) for upper indices
          const auto factor = [&m, &t](const size_t i, const size_t free) {
            return t.upper_indices ? m[free * 3 + i] : m[i * 3 + free];
          };
          double value = 0.0;
          const size_t n0 = t.rank > 0 ? 3 : 1;
          const size_t n1 = t.rank > 1 ? 3 : 1;
          const size_t n2 = t.rank > 2 ? 3 : 1;
          for (size_t i2 = 0; i2 < n2; ++i2) {
            for (size_t i1 = 0; i1 < n1; ++i1) {
              for (size_t i0 = 0; i0 < n0; ++i0) {
                double term = source(p, t.sources[i0 + 3 * (i1 + 3 * i2)], e);
                if (t.rank > 0) {
                  term *= factor(i0, f[0]);
                }
                if (t.rank > 1) {
                  term *= factor(i1, f[1]);
                }
                if (t.rank > 2) {
                  term *= factor(i2, f[2]);
                }
                value += term;
              }
            }
          }
          destination(p, d, e) = value;
        }
      });
}

// c -> c + M c at each radius in place, for the `blocks` of M, as
// `SimpleSparseMatrix::increment_multiply_on_right_all_offsets` with the rows
// and columns indexed by component * modes + mode. A team filters a block at
// some points (radii and elements), with the block's modes at the points in
// scratch memory, and each thread computes one row at one point. Blocks of one
// mode are only scaled, without scratch memory.
void filter_mode_blocks(const Kokkos::DefaultExecutionSpace& exec,
                        const Buffer& modes, const size_t number_of_radii,
                        const size_t number_of_modes,
                        const TensorYlmFilter_detail::ModeBlocks& blocks) {
  const size_t number_of_points = number_of_radii * modes.extent(2);
  const size_t number_of_blocks = blocks.number_of_blocks;
  if (number_of_blocks == 0 or number_of_points == 0) {
    return;
  }
  const auto mode_offsets = blocks.mode_offsets;
  const auto block_modes = blocks.modes;
  const auto row_offsets = blocks.row_offsets;
  const auto rows = blocks.rows;
  const auto entry_offsets = blocks.entry_offsets;
  const auto entry_columns = blocks.entry_columns;
  const auto entry_values = blocks.entry_values;
  if (blocks.max_modes == 1) {
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceTensorYlmFilter::scale_modes",
        Kokkos::RangePolicy<>(exec, 0, number_of_points * number_of_blocks),
        KOKKOS_LAMBDA(const size_t i) {
          const size_t k = i % number_of_points;
          const size_t block = i / number_of_points;
          const uint32_t mode = block_modes(mode_offsets(block));
          const size_t row = row_offsets(block);
          double& value = modes(
              k % number_of_radii + number_of_radii * (mode % number_of_modes),
              mode / number_of_modes, k / number_of_radii);
          double sum = 0.0;
          for (uint32_t j = entry_offsets(row); j < entry_offsets(row + 1);
               ++j) {
            sum += entry_values(j) * value;
          }
          value += sum;
        });
    return;
  }
  using Policy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using Scratch =
      Kokkos::View<double*, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  // A team per block and chunk of points, with the block's modes at the
  // chunk's points in scratch memory, and a thread per row and point
  const size_t points_per_team = blocks.points_per_team;
  const size_t scratch_size = blocks.max_modes * points_per_team;
  const size_t chunks =
      (number_of_points + points_per_team - 1) / points_per_team;
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::DeviceTensorYlmFilter::filter_mode_blocks",
      Policy(exec, static_cast<int>(number_of_blocks * chunks), Kokkos::AUTO)
          .set_scratch_size(0,
                            Kokkos::PerTeam(Scratch::shmem_size(scratch_size))),
      KOKKOS_LAMBDA(const Policy::member_type& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t block = league_rank / chunks;
        const size_t first_point = (league_rank % chunks) * points_per_team;
        const size_t points =
            Kokkos::min(points_per_team, number_of_points - first_point);
        const Scratch scratch(team.team_scratch(0), scratch_size);
        const uint32_t first = mode_offsets(block);
        const uint32_t number_of_block_modes = mode_offsets(block + 1) - first;
        const auto value = [&](const uint32_t mode, const size_t k) -> double& {
          return modes(
              k % number_of_radii + number_of_radii * (mode % number_of_modes),
              mode / number_of_modes, k / number_of_radii);
        };
        // The block's modes at the chunk's points, with the points varying
        // fastest
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, number_of_block_modes * points),
            [&](const size_t i) {
              const size_t m = i / points;
              const size_t q = i % points;
              scratch(m * points_per_team + q) =
                  value(block_modes(first + m), first_point + q);
            });
        team.team_barrier();
        const uint32_t first_row = row_offsets(block);
        const uint32_t number_of_rows = row_offsets(block + 1) - first_row;
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, number_of_rows * points),
            [&](const size_t i) {
              const uint32_t row =
                  first_row + static_cast<uint32_t>(i / points);
              const size_t q = i % points;
              const uint32_t local = rows(row);
              double sum = 0.0;
              for (uint32_t j = entry_offsets(row); j < entry_offsets(row + 1);
                   ++j) {
                sum += entry_values(j) *
                       scratch(entry_columns(j) * points_per_team + q);
              }
              value(block_modes(first + local), first_point + q) =
                  scratch(local * points_per_team + q) + sum;
            });
      });
}
}  // namespace

DeviceTensorYlmFilter::DeviceTensorYlmFilter(
    const Mesh<3>& mesh, const std::optional<Direction<3>>& direction,
    const std::vector<Piece>& pieces, const std::vector<Transform>& to_pieces,
    const std::vector<Transform>& from_pieces,
    const ylm::TensorYlm::FilterMatrixHolder& matrices,
    const std::optional<Matrix>& radial_filter,
    const std::vector<size_t>& slots, const size_t number_of_elements)
    : volume_extents_(mesh.extents()),
      number_of_piece_components_(to_pieces.size()),
      number_of_components_(from_pieces.size()) {
  if (mesh.basis(1) != Spectral::Basis::SphericalHarmonic or
      mesh.basis(2) != Spectral::Basis::SphericalHarmonic) {
    ERROR(
        "TensorYlm filters need spherical harmonics in the last two "
        "dimensions, not the mesh "
        << mesh);
  }
  if (direction.has_value()) {
    if (direction->dimension() != 0) {
      ERROR("TensorYlm filters act on radial faces, not in the direction "
            << *direction);
    }
    face_dimension_ = 0;
    upper_face_ = direction->side() == Side::Upper;
    number_of_radii_ = 1;
  } else {
    number_of_radii_ = mesh.extents(0);
  }
  const size_t l_max = mesh.extents(1) - 1;
  const SpherepackStages spherepack = spherepack_stages(l_max);
  number_of_angles_ = mesh.extents(1) * mesh.extents(2);
  number_of_modes_ = spherepack.rows * mesh.extents(2);
  const Index<3> point_extents{number_of_radii_, mesh.extents(1),
                               mesh.extents(2)};
  to_modes_ = DeviceMatrixStages{spherepack.to_modes, point_extents};
  from_modes_ = DeviceMatrixStages{
      spherepack.from_modes,
      Index<3>{number_of_radii_, spherepack.rows, mesh.extents(2)}};
  if (radial_filter.has_value() and not direction.has_value()) {
    radial_filter_ =
        DeviceMatrixStages{{Stage{0, {*radial_filter}}}, point_extents};
  }

  // The sparse matrix of all pieces, from SPHEREPACK's layout of the
  // coefficients of a piece (component * spectral size + coefficient) to the
  // modal grid
  const size_t spectral_size = spherepack.modal_index.size();
  const auto modal_index = [&](const size_t index) -> int64_t {
    const int64_t mode = spherepack.modal_index[index % spectral_size];
    return mode < 0 ? -1
                    : static_cast<int64_t>((index / spectral_size) *
                                               number_of_modes_ +
                                           static_cast<size_t>(mode));
  };
  std::vector<std::vector<std::pair<uint32_t, double>>> rows(
      number_of_piece_components_ * number_of_modes_);
  size_t next_component = 0;
  for (const Piece& piece : pieces) {
    if (piece.first_component != next_component) {
      ERROR(
          "The pieces must cover their components in order, but a piece "
          "starts at component "
          << piece.first_component << " instead of " << next_component);
    }
    next_component += piece.number_of_components;
    const size_t offset = piece.first_component * number_of_modes_;
    for (const auto& element : piece_matrix(matrices, piece.kind).elements()) {
      if (element.row_dest >= piece.number_of_components * spectral_size or
          element.column_src >= piece.number_of_components * spectral_size) {
        ERROR("The filter matrix of a piece with "
              << piece.number_of_components << " components and "
              << spectral_size << " coefficients has the element ("
              << element.row_dest << ", " << element.column_src << ")");
      }
      // The unused coefficients are zero after the analysis and ignored by
      // the synthesis
      const int64_t row = modal_index(element.row_dest);
      const int64_t column = modal_index(element.column_src);
      if (row < 0 or column < 0) {
        continue;
      }
      rows[offset + static_cast<size_t>(row)].emplace_back(
          static_cast<uint32_t>(offset + static_cast<size_t>(column)),
          element.value);
    }
  }
  if (next_component != number_of_piece_components_) {
    ERROR("The pieces have " << next_component << " components instead of "
                             << number_of_piece_components_);
  }
  // The independent blocks of modes that the matrix couples: the connected
  // components of the modes with rows, and the modes in them
  std::vector<size_t> parent(rows.size());
  std::iota(parent.begin(), parent.end(), 0_st);
  const auto root = [&parent](size_t mode) {
    while (parent[mode] != mode) {
      parent[mode] = parent[parent[mode]];
      mode = parent[mode];
    }
    return mode;
  };
  for (size_t row = 0; row < rows.size(); ++row) {
    for (const auto& entry : rows[row]) {
      parent[root(row)] = root(entry.first);
    }
  }
  std::vector<int64_t> block_of_root(rows.size(), -1);
  std::vector<std::vector<uint32_t>> blocks{};
  for (size_t row = 0; row < rows.size(); ++row) {
    if (not rows[row].empty() and block_of_root[root(row)] < 0) {
      block_of_root[root(row)] = static_cast<int64_t>(blocks.size());
      blocks.emplace_back();
    }
  }
  for (size_t mode = 0; mode < rows.size(); ++mode) {
    const int64_t block = block_of_root[root(mode)];
    if (block >= 0) {
      blocks[static_cast<size_t>(block)].push_back(static_cast<uint32_t>(mode));
    }
  }
  // Grouped by the smallest power of two of modes that holds them, so that
  // each group needs little scratch memory.
  struct HostBlocks {
    std::vector<uint32_t> mode_offsets{0};
    std::vector<uint32_t> modes{};
    std::vector<uint32_t> row_offsets{0};
    std::vector<uint32_t> rows{};
    std::vector<uint32_t> entry_offsets{0};
    std::vector<uint32_t> entry_columns{};
    std::vector<double> entry_values{};
  };
  std::map<size_t, HostBlocks> groups{};
  std::vector<uint32_t> index_in_block(rows.size());
  for (const auto& block : blocks) {
    HostBlocks& group = groups[std::bit_ceil(block.size())];
    for (size_t m = 0; m < block.size(); ++m) {
      index_in_block[block[m]] = static_cast<uint32_t>(m);
      group.modes.push_back(block[m]);
    }
    for (size_t m = 0; m < block.size(); ++m) {
      const auto& row = rows[block[m]];
      if (row.empty()) {
        continue;
      }
      group.rows.push_back(static_cast<uint32_t>(m));
      for (const auto& [column, value] : row) {
        group.entry_columns.push_back(index_in_block[column]);
        group.entry_values.push_back(value);
      }
      group.entry_offsets.push_back(
          static_cast<uint32_t>(group.entry_values.size()));
    }
    group.mode_offsets.push_back(static_cast<uint32_t>(group.modes.size()));
    group.row_offsets.push_back(static_cast<uint32_t>(group.rows.size()));
  }
  for (const auto& [max_modes, group] : groups) {
    // At most 48 KB of scratch memory per team (which all devices have, but
    // less on the host backends), with room for alignment, and at most 64
    // points
    const size_t scratch_bytes =
        std::min(size_t{49152},
                 static_cast<size_t>(std::max(
                     Kokkos::TeamPolicy<
                         Kokkos::DefaultExecutionSpace>::scratch_size_max(0),
                     0))) -
        64;
    const size_t points_per_team = std::clamp(
        scratch_bytes / (max_modes * sizeof(double)), size_t{1}, size_t{64});
    mode_blocks_.push_back(TensorYlmFilter_detail::ModeBlocks{
        .max_modes = max_modes,
        .points_per_team = points_per_team,
        .number_of_blocks = group.mode_offsets.size() - 1,
        .mode_offsets =
            to_device(group.mode_offsets, "DeviceTensorYlmFilter blocks"),
        .modes = to_device(group.modes, "DeviceTensorYlmFilter blocks"),
        .row_offsets =
            to_device(group.row_offsets, "DeviceTensorYlmFilter blocks"),
        .rows = to_device(group.rows, "DeviceTensorYlmFilter blocks"),
        .entry_offsets =
            to_device(group.entry_offsets, "DeviceTensorYlmFilter blocks"),
        .entry_columns =
            to_device(group.entry_columns, "DeviceTensorYlmFilter blocks"),
        .entry_values =
            to_device(group.entry_values, "DeviceTensorYlmFilter blocks")});
  }
  to_pieces_ = to_device(to_pieces, "DeviceTensorYlmFilter to pieces");
  from_pieces_ = to_device(from_pieces, "DeviceTensorYlmFilter from pieces");
  for (const size_t slot : slots) {
    if (slot >= number_of_elements) {
      ERROR("The slot " << slot << " isn't one of the " << number_of_elements
                        << " elements of the patch");
    }
  }
  slots_ = to_device(slots, "DeviceTensorYlmFilter slots");
}

void DeviceTensorYlmFilter::apply(const Kokkos::DefaultExecutionSpace& exec,
                                  const View& data,
                                  const std::optional<Geometry>& geometry,
                                  const Kokkos::View<const size_t*>& slots) {
  const Kokkos::View<const size_t*> filtered_slots =
      slots.extent(0) > 0 ? slots : Kokkos::View<const size_t*>{slots_};
  const size_t number_of_points = number_of_radii_ * number_of_angles_;
  ASSERT(data.extent(0) == number_of_points and
             data.extent(1) == number_of_components_,
         "The data has " << data.extent(0) << " points and " << data.extent(1)
                         << " components instead of " << number_of_points
                         << " and " << number_of_components_);
  const size_t number_of_slots = filtered_slots.extent(0);
  const size_t components =
      std::max(number_of_components_, number_of_piece_components_);
  const size_t size = number_of_radii_ *
                      std::max(number_of_angles_, number_of_modes_) *
                      components * number_of_slots;
  for (auto& buffer : buffers_) {
    if (buffer.extent(0) < size) {
      buffer = Kokkos::View<double*>{
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                             "DeviceTensorYlmFilter buffer"),
          size};
    }
  }
  const auto buffer = [&](const size_t b, const size_t points,
                          const size_t number_of_buffer_components) {
    return Buffer{gsl::at(buffers_, b).data(), points,
                  number_of_buffer_components, number_of_slots};
  };
  const size_t number_of_modal_points = number_of_radii_ * number_of_modes_;
  const Buffer variables = buffer(0, number_of_points, number_of_components_);
  const Buffer pieces =
      buffer(1, number_of_points, number_of_piece_components_);
  const Buffer modes =
      buffer(2, number_of_modal_points, number_of_piece_components_);

  gather(exec, variables, data, filtered_slots);
  transform(exec, pieces, variables, to_pieces_, geometry, filtered_slots,
            volume_extents_, face_dimension_, upper_face_, true);
  to_modes_.apply(exec, modes, pieces);
  for (const auto& blocks : mode_blocks_) {
    filter_mode_blocks(exec, modes, number_of_radii_, number_of_modes_, blocks);
  }
  from_modes_.apply(exec, pieces, modes);
  const Buffer filtered = buffer(2, number_of_points, number_of_components_);
  transform(exec, filtered, pieces, from_pieces_, geometry, filtered_slots,
            volume_extents_, face_dimension_, upper_face_, false);
  if (radial_filter_.has_value()) {
    const Buffer radially_filtered =
        buffer(0, number_of_points, number_of_components_);
    radial_filter_->apply(exec, radially_filtered, filtered);
    scatter(exec, data, radially_filtered, filtered_slots);
  } else {
    scatter(exec, data, filtered, filtered_slots);
  }
}

DeviceShellFilter::DeviceShellFilter(
    std::optional<DeviceTensorYlmFilter> volume,
    std::optional<std::vector<std::optional<DeviceTensorYlmFilter>>> faces,
    const DeviceFilter::Schedule schedule, std::vector<size_t> slots)
    : volume_(std::move(volume)),
      faces_(std::move(faces).value_or(
          std::vector<std::optional<DeviceTensorYlmFilter>>{})),
      schedule_(schedule),
      slots_(std::move(slots)) {}

bool DeviceShellFilter::filters_volume(const bool step_complete,
                                       const size_t step_number) const {
  return volume_.has_value() and schedule_.volume(step_complete, step_number);
}

bool DeviceShellFilter::filters_faces(const bool step_complete,
                                      const size_t step_number) const {
  return not faces_.empty() and schedule_.boundary(step_complete, step_number);
}

void DeviceShellFilter::apply_in_volume(
    const Kokkos::DefaultExecutionSpace& exec, const View& variables,
    const std::optional<Geometry>& geometry) {
  ASSERT(volume_.has_value(), "The filter doesn't act in the volume");
  volume_->apply(exec, variables, geometry);
}

void DeviceShellFilter::apply_on_face(
    const Kokkos::DefaultExecutionSpace& exec, const size_t face,
    const View& corrections, const std::optional<Geometry>& geometry,
    const Kokkos::View<const size_t*>& slots) {
  ASSERT(face < faces_.size(), "The filter doesn't act on the face " << face);
  if (faces_[face].has_value()) {
    faces_[face]->apply(exec, corrections, geometry, slots);
  }
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
