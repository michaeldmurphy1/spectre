// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/// \cond
namespace FaceProjections_detail {
// One stage of the projection of a face: the extents of the face's data before
// and after it, the dimension in which it acts, and the offset of its
// row-major matrix, or -1 if it copies the data (no projection in the
// dimension)
struct Stage {
  Kokkos::Array<uint32_t, 2> source_extents{};
  Kokkos::Array<uint32_t, 2> destination_extents{};
  uint32_t dimension = 0;
  int64_t matrix = -1;
};
}  // namespace FaceProjections_detail
/// \endcond

/*!
 * \brief The projections of the data of faces with different meshes onto
 * their mortars and back, as `::dg::project_to_mortar` and
 * `::dg::project_from_mortar` do, in one batch on the device.
 *
 * \details Face `j` has the mesh `face_meshes[j]` and its mortar
 * `mortar_meshes[j]` of the size `mortar_sizes[j]` (full mortars if empty,
 * else e.g. half of the face with h refinement), all with tensor-product
 * projections (see
 * `mortar_projection_matrices_in_dimensions()`). Each projection applies the
 * matrices of the two dimensions of the faces, the first first, so the work
 * is that of the matrices in each dimension rather than that of one dense
 * matrix. One kernel applies both stages: each team of threads projects one
 * component of one face in scratch memory. Each result is the sum over the
 * matrix columns in order, as `DeviceMatrixStages` computes it (e.g. in
 * `device_mortar_projections()`), so the results are the same, bit for bit.
 *
 * The data on the faces is a batch of padded faces (face point, component,
 * element), with face `j` in the element `slots(j)`, and that on the mortars
 * a batch with mortar `j` in the element `j`, padded to the most points of a
 * mortar. Only the first points of each face and mortar are read and written.
 * The projections back onto the faces write them, except for the faces with
 * `adds_corrections[j]` (e.g. faces with several mortars, whose corrections
 * are the sums of those of their mortars), to which they are added. A face
 * may then appear only once in a batch, since the faces are projected in
 * parallel.
 */
class DeviceFaceProjections {
 public:
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;
  using MortarSize = std::array<Spectral::SegmentSize, 2>;

  DeviceFaceProjections() = default;
  /// The projections of the faces, with their matrices copied to the device
  /// on `exec`
  DeviceFaceProjections(const Kokkos::DefaultExecutionSpace& exec,
                        const std::vector<Mesh<2>>& face_meshes,
                        const std::vector<Mesh<2>>& mortar_meshes,
                        const std::vector<MortarSize>& mortar_sizes = {},
                        const std::vector<bool>& adds_corrections = {});

  /// Whether the projections between the faces and mortars are tensor
  /// products, which this class supports
  static bool supports(const Mesh<2>& face_mesh, const Mesh<2>& mortar_mesh);

  size_t number_of_faces() const { return number_of_faces_; }

  /// Project the data of the faces in the elements `slots` of the `faces`
  /// onto the `mortars`, enqueued on `exec`
  void to_mortars(const Kokkos::DefaultExecutionSpace& exec,
                  const View& mortars, const ConstView& faces,
                  const Kokkos::View<const size_t*>& slots) const;

  /// Project the data on the `mortars` back onto the faces in the elements
  /// `slots` of the `faces`, enqueued on `exec`
  void from_mortars(const Kokkos::DefaultExecutionSpace& exec,
                    const View& faces, const Kokkos::View<const size_t*>& slots,
                    const ConstView& mortars) const;

 private:
  size_t number_of_faces_ = 0;
  // The stages of each face onto the mortars and back in each dimension, the
  // most points of a face's data before, between or after them, and the most
  // points of a mortar and of a face
  std::array<Kokkos::View<const FaceProjections_detail::Stage*>, 2>
      to_mortar_stages_{};
  std::array<Kokkos::View<const FaceProjections_detail::Stage*>, 2>
      from_mortar_stages_{};
  size_t max_points_ = 0;
  size_t max_mortar_points_ = 0;
  size_t max_face_points_ = 0;
  Kokkos::View<const double*> matrices_{};
  Kokkos::View<const char*> adds_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
