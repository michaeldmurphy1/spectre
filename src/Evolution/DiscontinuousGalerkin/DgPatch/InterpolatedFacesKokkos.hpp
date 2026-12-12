// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/*!
 * \brief Interpolates the data that the neighbors of faces of a DG patch sent
 * to the points of the faces, on the device.
 *
 * \details For faces whose neighbor's data arrives on the neighbor's mortar
 * and is interpolated to the face's points by a matrix (the
 * `NonconformingSelfInterpolates` mortars, see
 * `NonconformingAndFdFaces::interpolates_neighbor`). The neighbors' data is
 * written into `device_neighbor_data()` (e.g. by `DeviceNonconformingFaces`),
 * and `apply()` enqueues multiplying each component by the face's matrix into
 * the exterior data of the faces in a direction, as
 * `dg::MortarInterpolator::interpolate_to_host` does on the host (up to the
 * order of the sums), as matrix products in tiles in shared memory (see
 * `apply_matrix_products`).
 */
class DeviceInterpolatedFaces {
 public:
  /// A face: its direction (an index of the patch's face directions), its
  /// slot in the patch, and the matrix that interpolates the neighbor's data
  /// to its points (a row for each face point)
  struct Face {
    size_t direction = 0;
    size_t slot = 0;
    Matrix matrix{};
  };

  DeviceInterpolatedFaces() = default;
  /// The `faces` of a patch with `number_of_directions` face directions,
  /// whose data has `number_of_components` components, allocated on `exec`
  DeviceInterpolatedFaces(const Kokkos::DefaultExecutionSpace& exec,
                          const std::vector<Face>& faces,
                          size_t number_of_directions,
                          size_t number_of_components);

  /// The number of faces
  size_t size() const { return slots_.extent(0); }

  /// @{
  /// The neighbors' data that `apply()` interpolates, and the offset and size
  /// of that of face `i` (in the order of the constructor's faces) in it,
  /// indexed by point of the neighbor's mortar and then component
  const Kokkos::View<double*>& device_neighbor_data() const {
    return device_neighbor_data_;
  }
  size_t data_offset(const size_t i) const { return host_data_offsets_[i]; }
  size_t data_size(const size_t i) const { return host_data_sizes_[i]; }
  /// @}

  /// Enqueue interpolating the neighbors' data of the faces in `direction`
  /// into `exterior` (indexed by face point,
  /// component and slot) on `exec`
  void apply(
      const Kokkos::DefaultExecutionSpace& exec, size_t direction,
      const Kokkos::View<double***, Kokkos::LayoutStride>& exterior) const;

 private:
  size_t number_of_components_ = 0;
  // The most rows of a face's matrix in each direction
  std::vector<size_t> max_rows_{};
  // For each direction, the faces in it
  std::vector<Kokkos::View<size_t*>> faces_in_direction_{};
  // For each face: its slot, the rows and columns of its matrix, and the
  // offsets of its matrix and of its neighbor's data
  Kokkos::View<size_t*> slots_{};
  Kokkos::View<size_t*> rows_{};
  Kokkos::View<size_t*> columns_{};
  Kokkos::View<size_t*> matrix_offsets_{};
  Kokkos::View<size_t*> data_offsets_{};
  std::vector<size_t> host_data_offsets_{};
  std::vector<size_t> host_data_sizes_{};
  // The matrices (column-major, one after the other) and the neighbors' data
  Kokkos::View<double*> matrices_{};
  Kokkos::View<double*> device_neighbor_data_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
