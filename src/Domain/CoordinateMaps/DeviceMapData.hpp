// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "Utilities/Gsl.hpp"

namespace domain::CoordinateMaps {
/*!
 * \brief Memory for the data of the maps of `DeviceMap`s that doesn't fit into
 * them, e.g. the coefficients of
 * `domain::CoordinateMaps::TimeDependent::DeviceShape`.
 *
 * \details A map writes its data on the host into the span that `allocate`
 * returns, and keeps the address that `allocate` returns for kernels to read
 * the data at.
 *
 * By default the data stays in memory that this object owns, so the maps can
 * be evaluated on the host as long as this object lives. To evaluate the maps
 * on the device, construct this object with a host buffer and the device
 * buffer that the host buffer will be copied to, which must have the same
 * size, and copy the first `size()` values of the host buffer once the maps
 * are filled. If the buffers are too small for the data, `fits()` is false:
 * the addresses that the maps hold are then invalid, and the caller must fill
 * the maps again with buffers of at least `size()` values.
 */
class DeviceMapData {
 public:
  /// Data in memory owned by this object
  DeviceMapData() = default;
  /// Data written to `host_buffer`, which kernels read at `device_buffer`
  DeviceMapData(gsl::span<double> host_buffer, const double* device_buffer);

  DeviceMapData(const DeviceMapData&) = delete;
  DeviceMapData& operator=(const DeviceMapData&) = delete;
  DeviceMapData(DeviceMapData&&) = default;
  DeviceMapData& operator=(DeviceMapData&&) = default;
  ~DeviceMapData() = default;

  /// Memory for `size` values: where to write them on the host, and where
  /// kernels read them
  std::pair<gsl::span<double>, const double*> allocate(size_t size);

  /// The number of values allocated so far
  size_t size() const { return size_; }

  /// Whether all values allocated so far fit into the buffers passed to the
  /// constructor (always true if this object owns the memory)
  bool fits() const;

 private:
  bool owns_memory_ = true;
  gsl::span<double> host_buffer_{};
  const double* device_buffer_ = nullptr;
  size_t size_ = 0;
  // One allocation per call, so the addresses of earlier calls stay valid
  // (moving a `std::vector` keeps its data). Also takes the values that don't
  // fit into the buffers.
  std::vector<std::vector<double>> owned_{};
};
}  // namespace domain::CoordinateMaps
