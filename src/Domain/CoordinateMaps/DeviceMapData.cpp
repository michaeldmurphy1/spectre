// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/CoordinateMaps/DeviceMapData.hpp"

#include <cstddef>
#include <utility>
#include <vector>

#include "Utilities/Gsl.hpp"

namespace domain::CoordinateMaps {
DeviceMapData::DeviceMapData(const gsl::span<double> host_buffer,
                             const double* const device_buffer)
    : owns_memory_(false),
      host_buffer_(host_buffer),
      device_buffer_(device_buffer) {}

std::pair<gsl::span<double>, const double*> DeviceMapData::allocate(
    const size_t size) {
  const size_t offset = size_;
  size_ += size;
  if (not owns_memory_ and size_ <= host_buffer_.size()) {
    return {host_buffer_.subspan(offset, size),
            // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
            device_buffer_ + offset};
  }
  owned_.emplace_back(size);
  return {gsl::span<double>{owned_.back().data(), size},
          owns_memory_ ? owned_.back().data() : nullptr};
}

bool DeviceMapData::fits() const {
  return owns_memory_ or size_ <= host_buffer_.size();
}
}  // namespace domain::CoordinateMaps
