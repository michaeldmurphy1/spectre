// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <array>
#include <cstddef>
#include <cstdint>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/Gsl.hpp"

namespace evolution::dg::dg_patch {
ShellFilterPieces::ShellFilterPieces(const size_t number_of_components)
    : from_pieces(number_of_components) {}

size_t ShellFilterPieces::add_piece(const size_t number_of_components,
                                    const MatrixKind kind) {
  pieces.push_back({to_pieces.size(), number_of_components, kind});
  return to_pieces.size();
}

void ShellFilterPieces::add_scalar(const uint32_t source) {
  const size_t first = add_piece(1, MatrixKind::Scalar);
  to_pieces.push_back(transform(0, false, {}));
  to_pieces.back().sources[0] = source;
  Transform& from = from_pieces.at(source);
  from = transform(0, false, {});
  from.sources[0] = static_cast<uint32_t>(first);
}

void ShellFilterPieces::add_vector(const uint32_t source, const bool upper) {
  using Vector = tnsr::i<double, 3>;
  const size_t first = add_piece(3, MatrixKind::I);
  for (size_t k = 0; k < 3; ++k) {
    to_pieces.push_back(transform(1, upper, {k, 0, 0}));
    for (size_t i = 0; i < 3; ++i) {
      to_pieces.back().sources[flat(i)] =
          source + static_cast<uint32_t>(Vector::get_storage_index(i));
    }
  }
  for (size_t k = 0; k < 3; ++k) {
    Transform& from = from_pieces.at(source + k);
    from = transform(1, upper, {k, 0, 0});
    for (size_t s = 0; s < 3; ++s) {
      from.sources[flat(s)] = static_cast<uint32_t>(first + s);
    }
  }
}

ShellFilterPieces::Transform ShellFilterPieces::transform(
    const uint32_t rank, const bool upper_indices,
    const std::array<size_t, 3>& free_indices) {
  Transform result{};
  result.rank = rank;
  result.upper_indices = upper_indices;
  for (size_t i = 0; i < 3; ++i) {
    result.free_indices[i] = static_cast<uint32_t>(gsl::at(free_indices, i));
  }
  return result;
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
