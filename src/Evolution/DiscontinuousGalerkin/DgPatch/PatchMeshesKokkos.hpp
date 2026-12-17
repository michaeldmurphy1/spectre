// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/*!
 * \brief The DG meshes of the elements of a patch, whose slots are sorted by
 * mesh (see `evolution::patches::PatchTable`), and how the patch lays out
 * their data (a prototype of patches with several meshes).
 *
 * \details A patch whose elements share one mesh stores the data of its
 * volume as a `PatchVariables` of (the mesh's grid points, components,
 * elements). A patch with several meshes stores it as one "element" of all
 * grid points: the elements one after the other in slot order (each at its
 * `offset()`), so the elements of each mesh form a `segment()` with the
 * layout of a patch of that mesh, and kernels at each grid point work on the
 * whole buffer at once. `buffer_points()` and `buffer_elements()` give the
 * shape of the buffers in both cases.
 *
 * The data of the faces in each dimension keeps the layout (face point,
 * component, element), with the faces padded to the most points of a face in
 * that dimension (`face_points()`): an element's face has its first
 * `face_points(dimension, slot)` points, and `face_segment()` gives those of
 * a mesh's elements.
 */
class PatchMeshes {
 public:
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;

  PatchMeshes() = default;
  /// The meshes of the elements in slot order, those of each mesh
  /// consecutive. With `exec`, also the tables of the elements on the
  /// device (see `device_tables()`).
  explicit PatchMeshes(const std::vector<Mesh<3>>& slot_meshes);
  PatchMeshes(const Kokkos::DefaultExecutionSpace& exec,
              const std::vector<Mesh<3>>& slot_meshes);

  /// The elements on the device, for kernels on elements of several meshes:
  /// the first grid point of each slot among all grid points (and the number
  /// of all grid points at the end), the extents of each slot's mesh, and
  /// the points of each slot's faces in each dimension
  struct DeviceTables {
    Kokkos::View<const size_t*> offsets{};
    Kokkos::View<const Kokkos::Array<size_t, 3>*> extents{};
    Kokkos::Array<Kokkos::View<const size_t*>, 3> face_points{};
  };
  const DeviceTables& device_tables() const { return device_tables_; }

  size_t number_of_elements() const { return mesh_of_slot_.size(); }
  size_t number_of_meshes() const { return meshes_.size(); }
  bool has_several_meshes() const { return meshes_.size() > 1; }

  /// @{
  /// The distinct meshes in slot order, the slots of each and the mesh of
  /// each slot
  const Mesh<3>& mesh(size_t mesh_index) const;
  size_t first_slot(size_t mesh_index) const;
  size_t number_of_slots(size_t mesh_index) const;
  size_t mesh_of_slot(size_t slot) const;
  const Mesh<3>& slot_mesh(size_t slot) const {
    return mesh(mesh_of_slot(slot));
  }
  /// @}

  /// @{
  /// The shape of the patch's buffers of volume data: (grid points of the
  /// mesh, elements) with one mesh, else (all grid points, 1)
  size_t buffer_points() const {
    return has_several_meshes()
               ? number_of_points_
               : (meshes_.empty() ? 0 : meshes_[0].number_of_grid_points());
  }
  size_t buffer_elements() const {
    return has_several_meshes() ? 1 : number_of_elements();
  }
  /// @}

  /// The grid points of all elements
  size_t number_of_points() const { return number_of_points_; }

  /// The first grid point of the element in `slot` among all grid points
  size_t offset(size_t slot) const;

  /// The elements of the mesh `mesh_index` in a `buffer` of volume data with
  /// the patch's shape, as a patch of that mesh
  template <typename TagsList>
  PatchVariables<TagsList> segment(const PatchVariables<TagsList>& buffer,
                                   const size_t mesh_index) const {
    if (not has_several_meshes()) {
      return buffer;
    }
    return PatchVariables<TagsList>{segment(buffer.view(), mesh_index)};
  }
  template <typename ViewType>
  ViewType segment(const ViewType& buffer, const size_t mesh_index) const {
    if (not has_several_meshes()) {
      return buffer;
    }
    ASSERT(buffer.extent(0) == number_of_points_ and buffer.extent(2) == 1,
           "The buffer of "
               << buffer.extent(0) << " points and " << buffer.extent(2)
               << " elements isn't one of all points (" << number_of_points_
               << ")");
    const size_t points = mesh(mesh_index).number_of_grid_points();
    return ViewType{
        buffer.data() + offset(first_slot(mesh_index)),  // NOLINT
        Kokkos::LayoutStride(points, 1, buffer.extent(1), buffer.stride(1),
                             number_of_slots(mesh_index), points)};
  }

  /// A `buffer` of volume data of all grid points (with the patch's shape)
  /// as one grid point per element, the same memory, e.g. for kernels at each
  /// grid point that read data of their element (which then is the grid
  /// point's), with one mesh the `buffer` itself
  template <typename TagsList>
  PatchVariables<TagsList> points_as_elements(
      const PatchVariables<TagsList>& buffer) const {
    if (not has_several_meshes()) {
      return buffer;
    }
    return PatchVariables<TagsList>{points_as_elements(buffer.view())};
  }
  template <typename ViewType>
  ViewType points_as_elements(const ViewType& buffer) const {
    if (not has_several_meshes()) {
      return buffer;
    }
    ASSERT(buffer.extent(0) == number_of_points_ and buffer.extent(2) == 1,
           "The buffer of "
               << buffer.extent(0) << " points and " << buffer.extent(2)
               << " elements isn't one of all points (" << number_of_points_
               << ")");
    return ViewType{buffer.data(), Kokkos::LayoutStride(1, 1, buffer.extent(1),
                                                        buffer.stride(1),
                                                        number_of_points_, 1)};
  }

  /// @{
  /// The most points of a face in `dimension`, and those of the faces of the
  /// element in `slot`
  size_t face_points(size_t dimension) const;
  size_t face_points(size_t dimension, size_t slot) const;
  /// @}

  /// The faces in `dimension` of the elements of the mesh `mesh_index` in a
  /// buffer of face data (padded to `face_points(dimension)`), as a patch of
  /// those faces
  template <typename TagsList>
  PatchVariables<TagsList> face_segment(const PatchVariables<TagsList>& faces,
                                        const size_t dimension,
                                        const size_t mesh_index) const {
    if (not has_several_meshes()) {
      return faces;
    }
    return PatchVariables<TagsList>{
        face_segment(faces.view(), dimension, mesh_index)};
  }
  View face_segment(const View& faces, size_t dimension,
                    size_t mesh_index) const;

  /// The slot of each grid point among all grid points (for error messages)
  size_t slot_of_point(size_t point) const;

 private:
  std::vector<Mesh<3>> meshes_{};
  std::vector<size_t> first_slots_{};
  std::vector<size_t> mesh_of_slot_{};
  std::vector<size_t> offsets_{};
  size_t number_of_points_ = 0;
  std::array<size_t, 3> face_points_{};
  DeviceTables device_tables_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
