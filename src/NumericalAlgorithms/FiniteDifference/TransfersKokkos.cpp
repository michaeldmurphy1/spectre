// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "NumericalAlgorithms/FiniteDifference/TransfersKokkos.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace fd::device {
namespace {
template <typename T>
Kokkos::View<T*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                           const std::string& label,
                           const std::vector<T>& host_data) {
  Kokkos::View<T*> result(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, label),
      host_data.size());
  Kokkos::deep_copy(
      exec, result,
      Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
          host_data.data(), host_data.size()));
  return result;
}

// Extents in (x, y, z) order, with 1 for unused dimensions
template <size_t Dim>
std::array<size_t, 3> extents_3d(const Index<Dim>& extents) {
  std::array<size_t, 3> result{{1, 1, 1}};
  for (size_t d = 0; d < Dim; ++d) {
    gsl::at(result, d) = extents[d];
  }
  return result;
}
}  // namespace

void Transfers::add_transfer(const Transfer& transfer,
                             const std::vector<size_t>& source_points,
                             const std::vector<size_t>& destination_points) {
  ASSERT(not on_device_,
         "Cannot add transfers after copying them to the "
         "device");
  if (transfers_.size() >=
      static_cast<size_t>(std::numeric_limits<int>::max())) {
    ERROR("Too many transfers: " << transfers_.size());
  }
  const int transfer_index = static_cast<int>(transfers_.size());
  transfers_.push_back(transfer);
  const auto as_point = [](const size_t point) {
    if (point > std::numeric_limits<uint32_t>::max()) {
      ERROR("Point " << point << " of a transfer doesn't fit in 32 bits");
    }
    return static_cast<uint32_t>(point);
  };
  for (size_t i = 0; i < destination_points.size(); ++i) {
    point_transfer_.push_back(transfer_index);
    point_source_.push_back(
        as_point(source_points.empty() ? i : source_points[i]));
    point_destination_.push_back(as_point(destination_points[i]));
  }
}

void Transfers::add_copy(const size_t source_offset,
                         const size_t source_variable_stride,
                         const size_t destination_offset,
                         const size_t destination_variable_stride,
                         const std::vector<size_t>& source_points,
                         const std::vector<size_t>& destination_points) {
  ASSERT(source_points.size() == destination_points.size(),
         "Copying " << source_points.size() << " source points to "
                    << destination_points.size() << " destination points");
  add_transfer(
      Transfer{.source_offset = source_offset,
               .source_variable_stride = source_variable_stride,
               .destination_offset = destination_offset,
               .destination_variable_stride = destination_variable_stride,
               .matrix_columns = 0,
               .matrix_offset = 0,
               .matrix_rows = 0},
      source_points, destination_points);
}

size_t Transfers::store_matrix(const Matrix& matrix) {
  ASSERT(matrix.columns() > 0, "The matrix must have at least one column");
  matrices_.push_back(StoredMatrix{.offset = matrix_values_.size(),
                                   .rows = matrix.rows(),
                                   .columns = matrix.columns()});
  // Column-major, like `Matrix`, so consecutive rows are read together
  for (size_t column = 0; column < matrix.columns(); ++column) {
    for (size_t row = 0; row < matrix.rows(); ++row) {
      matrix_values_.push_back(matrix(row, column));
    }
  }
  return matrices_.size() - 1;
}

void Transfers::add_matrix(const size_t source_offset,
                           const size_t source_variable_stride,
                           const size_t destination_offset,
                           const size_t destination_variable_stride,
                           const Matrix& matrix,
                           const std::vector<size_t>& destination_points) {
  add_matrix(source_offset, source_variable_stride, destination_offset,
             destination_variable_stride, store_matrix(matrix),
             destination_points);
}

void Transfers::add_matrix(const size_t source_offset,
                           const size_t source_variable_stride,
                           const size_t destination_offset,
                           const size_t destination_variable_stride,
                           const size_t matrix_id,
                           const std::vector<size_t>& destination_points) {
  ASSERT(matrix_id < matrices_.size(),
         "Matrix " << matrix_id << " wasn't stored, there are only "
                   << matrices_.size() << " matrices");
  const StoredMatrix& matrix = matrices_[matrix_id];
  ASSERT(matrix.rows == destination_points.size(),
         "The matrix has " << matrix.rows << " rows but there are "
                           << destination_points.size()
                           << " destination points");
  add_transfer(
      Transfer{.source_offset = source_offset,
               .source_variable_stride = source_variable_stride,
               .destination_offset = destination_offset,
               .destination_variable_stride = destination_variable_stride,
               .matrix_columns = matrix.columns,
               .matrix_offset = matrix.offset,
               .matrix_rows = matrix.rows},
      {}, destination_points);
}

void Transfers::copy_to_device(const Kokkos::DefaultExecutionSpace& exec) {
  device_transfers_ = to_device(exec, "transfers", transfers_);
  device_point_transfer_ = to_device(exec, "point transfers", point_transfer_);
  device_point_source_ = to_device(exec, "point sources", point_source_);
  device_point_destination_ =
      to_device(exec, "point destinations", point_destination_);
  device_matrix_values_ = to_device(exec, "matrix values", matrix_values_);
  // The host data must stay valid until the copies are done
  exec.fence();
  on_device_ = true;
}

namespace {
// The variables that the threads of `Transfers::apply` interpolate at once
constexpr size_t variables_per_pass = 8;
}  // namespace

void Transfers::apply(const Kokkos::DefaultExecutionSpace& exec,
                      const Kokkos::View<double*>& destination,
                      const Kokkos::View<const double*>& source,
                      const size_t number_of_variables) const {
  ASSERT(on_device_, "The transfers must be copied to the device first");
  const size_t number_of_points = point_transfer_.size();
  const auto transfers = device_transfers_;
  const auto point_transfer = device_point_transfer_;
  const auto point_source = device_point_source_;
  const auto point_destination = device_point_destination_;
  const auto matrix_values = device_matrix_values_;
  // One thread per destination point, which reads the description of its
  // transfer once and loops over the variables. Consecutive threads handle
  // consecutive points.
  Kokkos::parallel_for(
      "fd::device::Transfers::apply",
      Kokkos::RangePolicy<>(exec, 0, number_of_points),
      KOKKOS_LAMBDA(const size_t point) {
        const Transfers_detail::Transfer transfer =
            transfers(point_transfer(point));
        const size_t point_in_source = point_source(point);
        // Where variable 0 is read and written
        size_t source_index =
            transfer.source_offset +
            (transfer.matrix_columns == 0 ? point_in_source : 0);
        size_t destination_index =
            transfer.destination_offset + point_destination(point);
        if (transfer.matrix_columns == 0) {
          for (size_t var = 0; var < number_of_variables; ++var) {
            destination(destination_index) = source(source_index);
            source_index += transfer.source_variable_stride;
            destination_index += transfer.destination_variable_stride;
          }
        } else {
          const size_t matrix_row = transfer.matrix_offset + point_in_source;
          // A few variables at a time, so that each entry of the matrix row
          // is read once for all of them rather than once for each (the
          // matrices are read from the L2 cache, whose bandwidth bounds the
          // kernel). Each variable is summed in the order of the columns.
          for (size_t first = 0; first < number_of_variables;
               first += variables_per_pass) {
            Kokkos::Array<double, variables_per_pass> values{};
            for (size_t column = 0; column < transfer.matrix_columns;
                 ++column) {
              const double matrix_value =
                  matrix_values(matrix_row + column * transfer.matrix_rows);
              for (size_t v = 0; v < variables_per_pass; ++v) {
                if (first + v < number_of_variables) {
                  values[v] +=
                      matrix_value *
                      source(source_index +
                             v * transfer.source_variable_stride + column);
                }
              }
            }
            for (size_t v = 0;
                 v < variables_per_pass and first + v < number_of_variables;
                 ++v) {
              destination(destination_index +
                          v * transfer.destination_variable_stride) = values[v];
            }
            source_index +=
                variables_per_pass * transfer.source_variable_stride;
            destination_index +=
                variables_per_pass * transfer.destination_variable_stride;
          }
        }
      });
}

template <size_t Dim>
std::vector<size_t> slab_points(const Index<Dim>& extents,
                                const size_t dimension, const size_t first,
                                const size_t last) {
  ASSERT(dimension < Dim and first <= last and last <= extents[dimension],
         "Invalid slab [" << first << ", " << last << ") in dimension "
                          << dimension << " of extents " << extents);
  auto lower_bounds = std::array<size_t, 3>{{0, 0, 0}};
  auto upper_bounds = extents_3d(extents);
  gsl::at(lower_bounds, dimension) = first;
  gsl::at(upper_bounds, dimension) = last;
  const auto all_extents = extents_3d(extents);
  std::vector<size_t> result{};
  for (size_t k = lower_bounds[2]; k < upper_bounds[2]; ++k) {
    for (size_t j = lower_bounds[1]; j < upper_bounds[1]; ++j) {
      for (size_t i = lower_bounds[0]; i < upper_bounds[0]; ++i) {
        result.push_back(i + all_extents[0] * (j + all_extents[1] * k));
      }
    }
  }
  return result;
}

template <size_t Dim>
std::vector<size_t> padded_ghost_zone_points(const Index<Dim>& volume_extents,
                                             const size_t ghost_width,
                                             const size_t dimension,
                                             const bool upper_side) {
  ASSERT(dimension < Dim, "Invalid dimension " << dimension);
  auto padded_extents = extents_3d(volume_extents);
  auto offsets = std::array<size_t, 3>{{0, 0, 0}};
  for (size_t d = 0; d < Dim; ++d) {
    gsl::at(padded_extents, d) += 2 * ghost_width;
    gsl::at(offsets, d) = ghost_width;
  }
  // The ghost zone has `ghost_width` cells in `dimension` and the extents of
  // the element otherwise
  auto zone_extents = extents_3d(volume_extents);
  gsl::at(zone_extents, dimension) = ghost_width;
  gsl::at(offsets, dimension) =
      upper_side ? ghost_width + volume_extents[dimension] : 0;
  std::vector<size_t> result{};
  for (size_t k = 0; k < zone_extents[2]; ++k) {
    for (size_t j = 0; j < zone_extents[1]; ++j) {
      for (size_t i = 0; i < zone_extents[0]; ++i) {
        result.push_back(
            (i + offsets[0]) +
            padded_extents[0] *
                ((j + offsets[1]) + padded_extents[1] * (k + offsets[2])));
      }
    }
  }
  return result;
}

template <size_t Dim>
std::vector<size_t> padded_interior_points(const Index<Dim>& volume_extents,
                                           const size_t ghost_width) {
  auto padded_extents = extents_3d(volume_extents);
  auto offsets = std::array<size_t, 3>{{0, 0, 0}};
  for (size_t d = 0; d < Dim; ++d) {
    gsl::at(padded_extents, d) += 2 * ghost_width;
    gsl::at(offsets, d) = ghost_width;
  }
  const auto extents = extents_3d(volume_extents);
  std::vector<size_t> result{};
  result.reserve(volume_extents.product());
  for (size_t k = 0; k < extents[2]; ++k) {
    for (size_t j = 0; j < extents[1]; ++j) {
      for (size_t i = 0; i < extents[0]; ++i) {
        result.push_back(
            (i + offsets[0]) +
            padded_extents[0] *
                ((j + offsets[1]) + padded_extents[1] * (k + offsets[2])));
      }
    }
  }
  return result;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data)                                              \
  template std::vector<size_t> slab_points(const Index<DIM(data)>& extents, \
                                           size_t dimension, size_t first,  \
                                           size_t last);                    \
  template std::vector<size_t> padded_ghost_zone_points(                    \
      const Index<DIM(data)>& volume_extents, size_t ghost_width,           \
      size_t dimension, bool upper_side);                                   \
  template std::vector<size_t> padded_interior_points(                      \
      const Index<DIM(data)>& volume_extents, size_t ghost_width);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace fd::device
#endif  // SPECTRE_KOKKOS
