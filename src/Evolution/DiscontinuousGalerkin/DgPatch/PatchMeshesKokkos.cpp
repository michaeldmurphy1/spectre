// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"

namespace evolution::dg::dg_patch {
PatchMeshes::PatchMeshes(const std::vector<Mesh<3>>& slot_meshes) {
  mesh_of_slot_.reserve(slot_meshes.size());
  offsets_.reserve(slot_meshes.size() + 1);
  for (size_t slot = 0; slot < slot_meshes.size(); ++slot) {
    const Mesh<3>& mesh = slot_meshes[slot];
    if (slot == 0 or mesh != slot_meshes[slot - 1]) {
      if (std::ranges::find(meshes_, mesh) != meshes_.end()) {
        ERROR("The elements of the mesh " << mesh
                                          << " aren't consecutive slots");
      }
      meshes_.push_back(mesh);
      first_slots_.push_back(slot);
    }
    mesh_of_slot_.push_back(meshes_.size() - 1);
    offsets_.push_back(number_of_points_);
    number_of_points_ += mesh.number_of_grid_points();
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(face_points_, d) =
          std::max(gsl::at(face_points_, d),
                   mesh.number_of_grid_points() / mesh.extents(d));
    }
  }
  offsets_.push_back(number_of_points_);
  first_slots_.push_back(slot_meshes.size());
}

PatchMeshes::PatchMeshes(const Kokkos::DefaultExecutionSpace& exec,
                         const std::vector<Mesh<3>>& slot_meshes)
    : PatchMeshes(slot_meshes) {
  const size_t number_of_elements = slot_meshes.size();
  const Kokkos::View<size_t*> offsets{
      Kokkos::view_alloc(exec, "PatchMeshes offsets"), number_of_elements + 1};
  const Kokkos::View<Kokkos::Array<size_t, 3>*> extents{
      Kokkos::view_alloc(exec, "PatchMeshes extents"), number_of_elements};
  Kokkos::Array<Kokkos::View<size_t*>, 3> device_face_points{};
  for (size_t d = 0; d < 3; ++d) {
    device_face_points[d] = Kokkos::View<size_t*>{
        Kokkos::view_alloc(exec, "PatchMeshes face points"),
        number_of_elements};
  }
  const auto host_offsets = Kokkos::create_mirror_view(offsets);
  const auto host_extents = Kokkos::create_mirror_view(extents);
  std::array<decltype(Kokkos::create_mirror_view(device_face_points[0])), 3>
      host_face_points{};
  for (size_t d = 0; d < 3; ++d) {
    gsl::at(host_face_points, d) =
        Kokkos::create_mirror_view(device_face_points[d]);
  }
  for (size_t slot = 0; slot <= number_of_elements; ++slot) {
    host_offsets(slot) = offsets_[slot];
  }
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    for (size_t d = 0; d < 3; ++d) {
      host_extents(slot)[d] = slot_meshes[slot].extents(d);
      gsl::at(host_face_points, d)(slot) = face_points(d, slot);
    }
  }
  Kokkos::deep_copy(exec, offsets, host_offsets);
  Kokkos::deep_copy(exec, extents, host_extents);
  for (size_t d = 0; d < 3; ++d) {
    Kokkos::deep_copy(exec, device_face_points[d],
                      gsl::at(host_face_points, d));
  }
  device_tables_.offsets = offsets;
  device_tables_.extents = extents;
  for (size_t d = 0; d < 3; ++d) {
    device_tables_.face_points[d] = device_face_points[d];
  }
  // The host mirrors are freed when this returns
  exec.fence("PatchMeshes");
}

const Mesh<3>& PatchMeshes::mesh(const size_t mesh_index) const {
  ASSERT(mesh_index < meshes_.size(), "Mesh " << mesh_index
                                              << " is out of range; there are "
                                              << meshes_.size() << " meshes.");
  return meshes_[mesh_index];
}

size_t PatchMeshes::first_slot(const size_t mesh_index) const {
  ASSERT(mesh_index < meshes_.size(), "Mesh " << mesh_index
                                              << " is out of range; there are "
                                              << meshes_.size() << " meshes.");
  return first_slots_[mesh_index];
}

size_t PatchMeshes::number_of_slots(const size_t mesh_index) const {
  ASSERT(mesh_index < meshes_.size(), "Mesh " << mesh_index
                                              << " is out of range; there are "
                                              << meshes_.size() << " meshes.");
  return first_slots_[mesh_index + 1] - first_slots_[mesh_index];
}

size_t PatchMeshes::mesh_of_slot(const size_t slot) const {
  ASSERT(slot < mesh_of_slot_.size(),
         "Slot " << slot << " is out of range; there are "
                 << mesh_of_slot_.size() << " elements.");
  return mesh_of_slot_[slot];
}

size_t PatchMeshes::offset(const size_t slot) const {
  ASSERT(slot <= mesh_of_slot_.size(),
         "Slot " << slot << " is out of range; there are "
                 << mesh_of_slot_.size() << " elements.");
  return offsets_[slot];
}

auto PatchMeshes::segment(const View& buffer, const size_t mesh_index) const
    -> View {
  if (not has_several_meshes()) {
    return buffer;
  }
  ASSERT(buffer.extent(0) == number_of_points_ and buffer.extent(2) == 1,
         "The buffer of " << buffer.extent(0) << " points and "
                          << buffer.extent(2)
                          << " elements isn't one of all points ("
                          << number_of_points_ << ")");
  const size_t points = mesh(mesh_index).number_of_grid_points();
  const size_t first = offset(first_slot(mesh_index));
  return View{
      Kokkos::subview(buffer, std::pair{first, buffer.extent(0)}, Kokkos::ALL(),
                      0)
          .data(),
      Kokkos::LayoutStride(points, 1, buffer.extent(1), buffer.stride(1),
                           number_of_slots(mesh_index), points)};
}

size_t PatchMeshes::face_points(const size_t dimension) const {
  ASSERT(dimension < 3, "Dimension " << dimension << " is out of range");
  return gsl::at(face_points_, dimension);
}

size_t PatchMeshes::face_points(const size_t dimension,
                                const size_t slot) const {
  const Mesh<3>& mesh = slot_mesh(slot);
  return mesh.number_of_grid_points() / mesh.extents(dimension);
}

auto PatchMeshes::face_segment(const View& faces, const size_t dimension,
                               const size_t mesh_index) const -> View {
  if (not has_several_meshes()) {
    return faces;
  }
  ASSERT(faces.extent(0) == face_points(dimension) and
             faces.extent(2) == number_of_elements(),
         "The faces of " << faces.extent(0) << " points and " << faces.extent(2)
                         << " elements aren't those of the patch in dimension "
                         << dimension);
  const size_t first = first_slot(mesh_index);
  return Kokkos::subview(
      faces, std::pair{size_t{0}, face_points(dimension, first)}, Kokkos::ALL(),
      std::pair{first, first + number_of_slots(mesh_index)});
}

size_t PatchMeshes::slot_of_point(const size_t point) const {
  ASSERT(point < number_of_points_, "Point " << point << " is out of range");
  return static_cast<size_t>(
      std::distance(offsets_.begin(),
                    std::ranges::upper_bound(offsets_, point)) -
      1);
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
