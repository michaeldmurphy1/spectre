// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/*!
 * \brief The exchange of the data of non-conforming interfaces between DG
 * patches of the same process in device memory.
 *
 * \details Across a non-conforming interface, each face with one neighbor
 * (e.g. a cube next to a spherical shell or a filled cylinder) interpolates
 * its neighbor's data to its points, and sends its own data interpolated to
 * the points of the neighbor's face that it covers
 * (`dg::MortarInterpolator`). The face with several neighbors averages the
 * values of its neighbors at each of its points. This class exchanges this
 * data between DG patches (see `NonconformingAndFdFaces`) in device memory,
 * through the outbox `"dg_nonconforming"` of each patch (see
 * `evolution::patches::DeviceOutbox` and, for remote patches,
 * `evolution::patches::RemoteOutboxes`), with the synchronization of
 * `DeviceFaceExchange`:
 * - `write()` writes the packaged data of the faces with several neighbors at
 *   their points, and that of the faces with one neighbor interpolated to the
 *   points of the neighbor's face that they cover (the outbox's `points`), or
 *   as it is if the neighbor's face has one neighbor too;
 * - `read()` copies the data of the neighbors of the faces with one neighbor
 *   into the neighbors' data of a `DeviceInterpolatedFaces`, which
 *   interpolates it to their points, and stages the data of the neighbors of
 *   the faces with several neighbors;
 * - `apply()` averages the staged values at each point of the faces with
 *   several neighbors into their exterior data, as an element's
 *   `receive_boundary_data` does (up to the order of the sums, which is that
 *   of the neighbors here and that of the messages there).
 *
 * The data of a face is indexed by point and then component, as the
 * `InterpolatedBoundaryData` of the messages.
 */
class DeviceNonconformingFaces {
 public:
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;

  /// A face with one non-conforming neighbor: its direction (an index of the
  /// patch's face directions), its slot, its direction and element, the
  /// neighbor's patch, the neighbor's face (its direction and element), the
  /// index of the face in the `DeviceInterpolatedFaces`, and the matrix that
  /// interpolates each component of the face's data to the `neighbor_points`
  /// of the neighbor's face (see
  /// `NonconformingAndFdFaces::matrix_to_neighbor()`). If the neighbor's face
  /// has one neighbor too (`neighbor_interpolates`), the neighbor interpolates
  /// the face's data itself, so the face sends it as it is. The face has
  /// `points` points (zero for the `face_points` of its direction, e.g. fewer
  /// in a patch with several meshes, whose faces are padded).
  struct InterpolatingFace {
    size_t face = 0;
    size_t slot = 0;
    DirectionalId<3> id{};
    size_t neighbor_patch = 0;
    DirectionalId<3> neighbor{};
    size_t interpolated = 0;
    Matrix to_neighbor{};
    std::vector<size_t> neighbor_points{};
    bool neighbor_interpolates = false;
    size_t points = 0;
  };
  /// A face with several non-conforming neighbors: its direction, its slot,
  /// its direction and element, the patch and face of each neighbor, in
  /// the order of the sums, and its points (as those of an
  /// `InterpolatingFace`)
  struct AveragingFace {
    size_t face = 0;
    size_t slot = 0;
    DirectionalId<3> id{};
    std::vector<std::pair<size_t, DirectionalId<3>>> neighbors{};
    size_t points = 0;
  };

  DeviceNonconformingFaces() = default;
  /// The faces of the `patch`, whose faces in each direction have
  /// `face_points` points (in the batches of their data, at most, see the
  /// faces' `points`) and whose packaged data has `number_of_components`
  /// components. The `interpolated_faces` interpolate the neighbors' data of
  /// the `interpolating` faces. Publishes the patch's outbox in the process.
  DeviceNonconformingFaces(const Kokkos::DefaultExecutionSpace& exec,
                           size_t patch, const std::vector<size_t>& face_points,
                           size_t number_of_components,
                           std::vector<InterpolatingFace> interpolating,
                           std::vector<AveragingFace> averaging,
                           const DeviceInterpolatedFaces& interpolated_faces);

  /// Whether there are no faces
  bool empty() const { return interpolating_.empty() and averaging_.empty(); }

  /// The patches of the neighbors of the faces other than this one, in
  /// increasing order
  const std::vector<size_t>& neighbor_patches() const {
    return neighbor_patches_;
  }

  /// Write the data of the faces from the packaged data `batches` (indexed by
  /// point, component and slot, one for each face direction) into the
  /// outbox's `buffer`, enqueued on `exec`. The patch must wait for the device
  /// before notifying its neighbor patches.
  void write(const Kokkos::DefaultExecutionSpace& exec,
             const std::vector<ConstView>& batches, size_t buffer);

  /// Read the neighbors' data from the outboxes of the neighbor patches that
  /// the `notices` (neighbor patch and buffer) name, enqueued on `exec`: into
  /// the `DeviceInterpolatedFaces` (after its `copy_to_device()`) and the
  /// staged data for `apply()`
  void read(const Kokkos::DefaultExecutionSpace& exec,
            const std::vector<std::pair<size_t, size_t>>& notices);

  /// Enqueue averaging the neighbors' data of the last `read()` at the points
  /// of the faces with several neighbors in `direction` into their `exterior`
  /// (indexed by point, component and slot)
  void apply(const Kokkos::DefaultExecutionSpace& exec, size_t direction,
             const View& exterior) const;

 private:
  // The faces of one kind in a direction
  struct InDirection {
    // The faces' slots, offsets in the outbox and points, and the most points
    Kokkos::View<size_t*> slots{};
    Kokkos::View<size_t*> offsets{};
    Kokkos::View<size_t*> points{};
    size_t max_points = 0;
    // Interpolating faces: the rows of their matrices, the most rows, and the
    // offsets of the matrices
    Kokkos::View<size_t*> rows{};
    size_t max_rows = 0;
    Kokkos::View<size_t*> matrix_offsets{};
    // Averaging faces: the index of the first point of each face in the
    // entries of the points
    Kokkos::View<size_t*> point_offsets{};
  };
  // The reads from one neighbor patch
  struct Read {
    size_t neighbor_patch = 0;
    std::array<Kokkos::View<double*>, 2> buffers{};
    // Into the interpolated faces' data and the staged data
    evolution::patches::DeviceBlockCopies to_interpolated{};
    evolution::patches::DeviceBlockCopies to_staged{};
  };
  void build_reads(const Kokkos::DefaultExecutionSpace& exec);
  // The points of a face
  template <typename Face>
  size_t points_of(const Face& face) const {
    return face.points == 0 ? face_points_[face.face] : face.points;
  }

  size_t patch_ = 0;
  size_t number_of_components_ = 0;
  std::vector<size_t> face_points_{};
  std::vector<InterpolatingFace> interpolating_{};
  std::vector<AveragingFace> averaging_{};
  std::vector<size_t> neighbor_patches_{};
  // The patches whose outboxes the faces read, including this one
  std::vector<size_t> read_patches_{};
  size_t last_buffer_ = 0;
  evolution::patches::DeviceOutbox outbox_{};
  std::vector<InDirection> interpolating_in_direction_{};
  // The interpolating faces whose neighbors interpolate their data
  std::vector<InDirection> raw_in_direction_{};
  std::vector<InDirection> averaging_in_direction_{};
  // The matrices of the interpolating faces (column-major, one after the
  // other)
  Kokkos::View<double*> matrices_{};
  // The neighbors' data of the interpolated faces, and where that of each
  // interpolating face is in it, and its size
  Kokkos::View<double*> interpolated_data_{};
  std::vector<std::pair<size_t, size_t>> interpolated_blocks_{};
  // The neighbors' data of the averaging faces, and for each of their points
  // (the points of the faces one after the other, in the order of
  // `averaging_`) the range of their entries, each the offset of a value in
  // the staged data and the stride of its components
  Kokkos::View<double*> staged_{};
  Kokkos::View<size_t*> entries_begin_{};
  Kokkos::View<size_t*> entry_values_{};
  Kokkos::View<size_t*> entry_strides_{};
  // Built at the first `read()`, when the neighbors have published their
  // outboxes
  std::vector<Read> reads_{};
  bool reads_built_ = false;
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
