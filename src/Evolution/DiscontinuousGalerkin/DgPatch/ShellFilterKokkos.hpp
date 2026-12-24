// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace Filters {
template <typename TagList>
class SphericalShell;
}  // namespace Filters
/// \endcond

namespace evolution::dg::dg_patch {
/*!
 * \brief The pieces of the evolved variables of a system that the TensorYlm
 * filter filters, and their transformations (see `DeviceTensorYlmFilter`), as
 * `ylm::TensorYlm::apply_tensor_ylm_filter` does for the variables on the
 * host.
 *
 * \details The pieces are spatial tensors in the grid frame. Systems add the
 * pieces of their variables (e.g. `gh::add_shell_filter_pieces()` for the
 * spatial parts of the GH spacetime tensors) in the order in which the host
 * filters them, and each variable component is the transformation of the
 * filtered pieces back into it (`from_pieces`).
 */
struct ShellFilterPieces {
  using MatrixKind = DeviceTensorYlmFilter::MatrixKind;
  using Transform = DeviceTensorYlmFilter::Transform;

  ShellFilterPieces() = default;
  /// Pieces of variables with `number_of_components` components
  explicit ShellFilterPieces(size_t number_of_components);

  /// Add a piece of `number_of_components` components filtered with the
  /// matrix of the `kind`, whose transformations from the variables the
  /// caller appends to `to_pieces`, and return its first component
  size_t add_piece(size_t number_of_components, MatrixKind kind);
  /// Add a scalar variable at the component `source` as a piece
  void add_scalar(uint32_t source);
  /// Add a vector variable at the components from `source` as a piece, with
  /// an upper or lower index
  void add_vector(uint32_t source, bool upper);

  /// The transformation of a tensor of `rank` with `upper_indices` or not,
  /// to the component with the `free_indices` (see `Transform`), without
  /// sources
  static Transform transform(uint32_t rank, bool upper_indices,
                             const std::array<size_t, 3>& free_indices);
  /// The flat index of source indices (i0, i1, i2) in `Transform::sources`
  static constexpr size_t flat(const size_t i0, const size_t i1 = 0,
                               const size_t i2 = 0) {
    return i0 + 3 * (i1 + 3 * i2);
  }

  std::vector<DeviceTensorYlmFilter::Piece> pieces{};
  std::vector<Transform> to_pieces{};
  std::vector<Transform> from_pieces{};
};

/// The index of the first component of `Tag` in the `TagsList`
template <typename Tag, typename TagsList>
uint32_t first_component() {
  static_assert(tmpl::list_contains_v<TagsList, Tag>,
                "The tag isn't one of the variables");
  uint32_t result = 0;
  bool found = false;
  tmpl::for_each<TagsList>(
      [&result, &found]<typename T>(const tmpl::type_<T> /*meta*/) {
        if (std::is_same_v<T, Tag>) {
          found = true;
        }
        if (not found) {
          result += static_cast<uint32_t>(T::type::size());
        }
      });
  return result;
}

/*!
 * \brief The `filter` on the device for the elements in the `slots` of a DG
 * patch with `number_of_elements` and the `mesh`, whose faces are in the
 * `face_directions`, checked in `exec`, with the `pieces` of the variables
 * `FilterTags`.
 *
 * \details Only the parts that the filter applies (volume or faces, in any
 * substep or step) are set up. Each is checked against the host filter on
 * pseudo-random data (with the Jacobians of a static mesh), running on the
 * device; an ERROR if they differ beyond roundoff. Defined in
 * `ShellFilterKokkos.tpp`, which systems instantiate.
 */
template <typename FilterTags>
DeviceShellFilter make_device_shell_filter(
    const Kokkos::DefaultExecutionSpace& exec,
    const Filters::SphericalShell<FilterTags>& filter, const Mesh<3>& mesh,
    const std::vector<Direction<3>>& face_directions, std::vector<size_t> slots,
    size_t number_of_elements, const ShellFilterPieces& pieces);
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
