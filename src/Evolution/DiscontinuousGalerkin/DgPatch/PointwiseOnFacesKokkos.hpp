// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <tuple>
#include <utility>

#include "DataStructures/Index.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// Helpers for pointwise kernels on the faces of the elements of DG patches,
/// e.g. that package the data of boundary corrections
namespace evolution::dg::dg_patch::pointwise {
/// A policy over the `number_of_points` points of `number_of_elements`
/// elements (e.g. of faces)
inline Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<2>>
policy(const Kokkos::DefaultExecutionSpace& exec, const size_t number_of_points,
       const size_t number_of_elements) {
  return {exec, {0, 0}, {number_of_points, number_of_elements}};
}

/// Write the `value` at a grid point of a batch of tensors
template <typename BatchTensor, typename ValueTensor>
KOKKOS_FORCEINLINE_FUNCTION void write_at(const BatchTensor& batch,
                                          const ValueTensor& value,
                                          const size_t i, const size_t e) {
  for (size_t c = 0; c < ValueTensor::size(); ++c) {
    batch[c](i, e) = value[c];
  }
}

/// The batch views of the `Tags` of the `batch`, in a tuple
template <typename... Tags, typename Batched>
auto patch_views(tmpl::list<Tags...> /*meta*/, const Batched& batch) {
  return std::tuple{get<::Tags::PatchView<Tags>>(batch)...};
}

/// The tensors at a grid point of the batch views of the `Tags`, in a tuple
template <typename... Tags, typename Views>
KOKKOS_FUNCTION auto at_index(tmpl::list<Tags...> /*meta*/, const Views& views,
                              const size_t i, const size_t e) {
  return [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
    return std::tuple{make_at_index(std::get<Is>(views), i, e)...};
  }(std::make_index_sequence<sizeof...(Tags)>{});
}

/*!
 * \brief Where the volume data of the face point `f` of element `e` (in the
 * direction's `dimension`, on the `upper` side) is: the volume grid point and
 * element in the batches of the volume data.
 *
 * \details With one mesh (`extents`) those of the element; with several
 * meshes (`element_extents` and `offsets` of the elements, see `PatchMeshes`)
 * the batches are of all grid points as one grid point per element, and the
 * faces are padded.
 */
struct FaceToVolume {
  static constexpr size_t dim = 3;
  Index<dim> extents{};
  size_t dimension = 0;
  bool upper = false;
  Kokkos::View<const Kokkos::Array<size_t, 3>*> element_extents{};
  Kokkos::View<const size_t*> offsets{};

  FaceToVolume(const PatchMeshes& meshes, const Direction<dim>& direction)
      : dimension(direction.dimension()),
        upper(direction.side() == Side::Upper) {
    if (meshes.has_several_meshes()) {
      element_extents = meshes.device_tables().extents;
      offsets = meshes.device_tables().offsets;
    } else {
      extents = meshes.mesh(0).extents();
    }
  }

  KOKKOS_FUNCTION bool several_meshes() const { return offsets.extent(0) > 0; }
  /// The points of element `e`'s face, out of the `padded_points`
  KOKKOS_FUNCTION size_t face_points(const size_t e,
                                     const size_t padded_points) const {
    if (not several_meshes()) {
      return padded_points;
    }
    const Kokkos::Array<size_t, 3>& n = element_extents(e);
    return n[0] * n[1] * n[2] / n[dimension];
  }
  KOKKOS_FUNCTION Kokkos::pair<size_t, size_t> operator()(
      const size_t f, const size_t e) const {
    if (not several_meshes()) {
      return {::dg::volume_point_on_face(extents, dimension, upper, f), e};
    }
    return {0, offsets(e) + ::dg::volume_point_on_face(element_extents(e),
                                                       dimension, upper, f)};
  }
};
}  // namespace evolution::dg::dg_patch::pointwise
#endif  // SPECTRE_KOKKOS
