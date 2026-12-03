// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/MatrixProductsKokkos.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::dg::dg_patch {
namespace {
Kokkos::View<size_t*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                                const std::vector<size_t>& values,
                                const std::string& name) {
  const Kokkos::View<size_t*> result{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, name),
      values.size()};
  const Kokkos::View<const size_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
      host{values.data(), values.size()};
  Kokkos::deep_copy(exec, result, host);
  return result;
}

// The interpolations of the neighbors' data of the faces in a direction, as
// matrix products (see `apply_matrix_products`)
struct Interpolations {
  Kokkos::View<size_t*> faces{};
  Kokkos::View<size_t*> slots{};
  Kokkos::View<size_t*> face_rows{};
  Kokkos::View<size_t*> face_columns{};
  Kokkos::View<size_t*> matrix_offsets{};
  Kokkos::View<size_t*> data_offsets{};
  Kokkos::View<double*> matrices{};
  Kokkos::View<double*> neighbor_data{};
  Kokkos::View<double***, Kokkos::LayoutStride> exterior{};

  KOKKOS_FUNCTION size_t rows(const size_t p) const {
    return face_rows(faces(p));
  }
  KOKKOS_FUNCTION size_t columns(const size_t p) const {
    return face_columns(faces(p));
  }
  KOKKOS_FUNCTION double matrix(const size_t p, const size_t i,
                                const size_t k) const {
    const size_t f = faces(p);
    return matrices(matrix_offsets(f) + i + k * face_rows(f));
  }
  KOKKOS_FUNCTION double x(const size_t p, const size_t k,
                           const size_t c) const {
    const size_t f = faces(p);
    return neighbor_data(data_offsets(f) + c * face_columns(f) + k);
  }
  KOKKOS_FUNCTION void store(const size_t p, const size_t i, const size_t c,
                             const double value) const {
    exterior(i, c, slots(faces(p))) = value;
  }
};
}  // namespace

DeviceInterpolatedFaces::DeviceInterpolatedFaces(
    const Kokkos::DefaultExecutionSpace& exec, const std::vector<Face>& faces,
    const size_t number_of_directions, const size_t number_of_components)
    : number_of_components_(number_of_components) {
  std::vector<std::vector<size_t>> in_direction(number_of_directions);
  std::vector<size_t> slots{};
  std::vector<size_t> rows{};
  std::vector<size_t> columns{};
  std::vector<size_t> matrix_offsets{};
  size_t matrix_size = 0;
  size_t data_size = 0;
  for (size_t i = 0; i < faces.size(); ++i) {
    const Face& face = faces[i];
    if (face.direction >= number_of_directions) {
      ERROR("The direction " << face.direction << " of face " << i
                             << " isn't one of the " << number_of_directions
                             << " directions of the patch");
    }
    in_direction[face.direction].push_back(i);
    slots.push_back(face.slot);
    rows.push_back(face.matrix.rows());
    columns.push_back(face.matrix.columns());
    matrix_offsets.push_back(matrix_size);
    matrix_size += face.matrix.rows() * face.matrix.columns();
    host_data_offsets_.push_back(data_size);
    host_data_sizes_.push_back(face.matrix.columns() * number_of_components);
    data_size += host_data_sizes_.back();
  }
  max_rows_.assign(number_of_directions, 0);
  for (const Face& face : faces) {
    max_rows_[face.direction] =
        std::max(max_rows_[face.direction], face.matrix.rows());
  }
  for (const auto& indices : in_direction) {
    faces_in_direction_.push_back(
        to_device(exec, indices, "DG patch interpolated faces in direction"));
  }
  slots_ = to_device(exec, slots, "DG patch interpolated face slots");
  rows_ = to_device(exec, rows, "DG patch interpolated face rows");
  columns_ = to_device(exec, columns, "DG patch interpolated face columns");
  matrix_offsets_ = to_device(exec, matrix_offsets,
                              "DG patch interpolated face matrix offsets");
  data_offsets_ = to_device(exec, host_data_offsets_,
                            "DG patch interpolated face data offsets");
  matrices_ = Kokkos::View<double*>{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "DG patch interpolation matrices"),
      matrix_size};
  const auto host_matrices =
      Kokkos::create_mirror(Kokkos::HostSpace{}, matrices_);
  for (size_t i = 0; i < faces.size(); ++i) {
    const Matrix& matrix = faces[i].matrix;
    for (size_t column = 0; column < matrix.columns(); ++column) {
      for (size_t row = 0; row < matrix.rows(); ++row) {
        host_matrices(matrix_offsets[i] + row + column * matrix.rows()) =
            matrix(row, column);
      }
    }
  }
  Kokkos::deep_copy(exec, matrices_, host_matrices);
  neighbor_data_ = Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "DG patch interpolated faces' neighbor data"),
      data_size};
  device_neighbor_data_ = Kokkos::View<double*>{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "DG patch interpolated faces' neighbor data"),
      data_size};
  exec.fence("DG patch interpolated faces");
}

gsl::span<double> DeviceInterpolatedFaces::neighbor_data(const size_t i) const {
  return {neighbor_data_.data() + host_data_offsets_[i],  // NOLINT
          host_data_sizes_[i]};
}

void DeviceInterpolatedFaces::copy_to_device(
    const Kokkos::DefaultExecutionSpace& exec) const {
  if (size() > 0) {
    Kokkos::deep_copy(exec, device_neighbor_data_, neighbor_data_);
  }
}

void DeviceInterpolatedFaces::apply(
    const Kokkos::DefaultExecutionSpace& exec, const size_t direction,
    const Kokkos::View<double***, Kokkos::LayoutStride>& exterior) const {
  if (direction >= faces_in_direction_.size() or
      faces_in_direction_[direction].extent(0) == 0) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "dg_patch::DeviceInterpolatedFaces::apply"};
  // The matrix of each face times each component of its neighbor's data, as
  // `dg::MortarInterpolator::interpolate_to_host` does on the host
  apply_matrix_products(exec, "dg_patch::DeviceInterpolatedFaces::apply",
                        faces_in_direction_[direction].extent(0),
                        max_rows_[direction], number_of_components_,
                        Interpolations{.faces = faces_in_direction_[direction],
                                       .slots = slots_,
                                       .face_rows = rows_,
                                       .face_columns = columns_,
                                       .matrix_offsets = matrix_offsets_,
                                       .data_offsets = data_offsets_,
                                       .matrices = matrices_,
                                       .neighbor_data = device_neighbor_data_,
                                       .exterior = exterior});
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
