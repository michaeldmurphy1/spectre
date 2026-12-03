// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "DataStructures/Tensor/Structure.hpp"

#include <cstddef>
#include <span>
#include <string>

#include "DataStructures/Tensor/IndexType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"

namespace Tensor_detail {
std::string component_name(const std::span<const size_t> canonical_tensor_index,
                           const std::span<const size_t> index_dims,
                           const std::span<const IndexType> index_types,
                           const std::span<const std::string> axis_labels) {
  const size_t rank = index_dims.size();
  std::string result{};
  for (size_t i = 0; i < rank; ++i) {
    std::string labels = axis_labels.empty() ? std::string{} : axis_labels[i];
    if (labels.empty()) {
      if (index_types[i] == IndexType::Spacetime) {
        switch (index_dims[i]) {
          case 2:
            labels = "tx";
            break;
          case 3:
            labels = "txy";
            break;
          case 4:
            labels = "txyz";
            break;
          default:
            ERROR("Tensor dim["
                  << i
                  << "] must be 1,2,3, or 4 for default axis_labels. "
                     "Either pass a string or extend the function.");
        }
      } else {
        switch (index_dims[i]) {
          case 1:
            labels = "x";
            break;
          case 2:
            labels = "xy";
            break;
          case 3:
            labels = "xyz";
            break;
          default:
            ERROR("Tensor dim["
                  << i
                  << "] must be 1,2, or 3 for default axis_labels. "
                     "Either pass a string or extend the function.");
        }
      }
    } else if (labels.length() != index_dims[i]) {
      ERROR("Dimension mismatch: Tensor has dim = "
            << index_dims[i] << ", but you specified " << labels.length()
            << " different labels in " << labels);
    }
    result += labels[canonical_tensor_index[i]];
  }
  return result;
}

std::string component_suffix(
    const std::span<const size_t> canonical_tensor_index,
    const std::span<const size_t> index_dims,
    const std::span<const IndexType> index_types) {
  if (index_dims.empty()) {
    return "";
  }
  return "_" +
         component_name(canonical_tensor_index, index_dims, index_types, {});
}
}  // namespace Tensor_detail
