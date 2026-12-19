// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/MatrixProductsKokkos.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::dg::dg_patch {
namespace {
constexpr const char* outbox_name = "dg_nonconforming";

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

// The data of the interpolating faces in a direction interpolated to the
// points of their neighbors' faces, as matrix products (see
// `apply_matrix_products`), into the outbox
struct InterpolationsToNeighbors {
  Kokkos::View<size_t*> slots{};
  Kokkos::View<size_t*> offsets{};
  Kokkos::View<size_t*> face_rows{};
  Kokkos::View<size_t*> matrix_offsets{};
  Kokkos::View<size_t*> face_points{};
  Kokkos::View<double*> matrices{};
  DeviceNonconformingFaces::ConstView batch{};
  Kokkos::View<double*> outbox{};

  KOKKOS_FUNCTION size_t rows(const size_t p) const { return face_rows(p); }
  KOKKOS_FUNCTION size_t columns(const size_t p) const {
    return face_points(p);
  }
  KOKKOS_FUNCTION double matrix(const size_t p, const size_t i,
                                const size_t k) const {
    return matrices(matrix_offsets(p) + i + k * face_rows(p));
  }
  KOKKOS_FUNCTION double x(const size_t p, const size_t k,
                           const size_t c) const {
    return batch(k, c, slots(p));
  }
  KOKKOS_FUNCTION void store(const size_t p, const size_t i, const size_t c,
                             const double value) const {
    outbox(offsets(p) + i + c * face_rows(p)) = value;
  }
};
}  // namespace

DeviceNonconformingFaces::DeviceNonconformingFaces(
    const Kokkos::DefaultExecutionSpace& exec, const size_t patch,
    const std::vector<size_t>& face_points, const size_t number_of_components,
    std::vector<InterpolatingFace> interpolating,
    std::vector<AveragingFace> averaging,
    const DeviceInterpolatedFaces& interpolated_faces)
    : patch_(patch),
      number_of_components_(number_of_components),
      face_points_(face_points),
      interpolating_(std::move(interpolating)),
      averaging_(std::move(averaging)) {
  if (empty()) {
    return;
  }
  const size_t number_of_directions = face_points_.size();
  // The outbox: the data of the averaging faces, followed by that of the
  // interpolating faces
  size_t outbox_size = 0;
  std::vector<std::vector<size_t>> slots(number_of_directions);
  std::vector<std::vector<size_t>> offsets(number_of_directions);
  std::vector<std::vector<size_t>> points(number_of_directions);
  // The faces' points on the device
  const auto set_points = [&exec](InDirection& in_direction,
                                  std::vector<size_t>& face_points) {
    in_direction.points =
        to_device(exec, face_points, "DG patch non-conforming face points");
    in_direction.max_points =
        face_points.empty() ? 0 : *std::ranges::max_element(face_points);
    face_points.clear();
  };
  for (const AveragingFace& face : averaging_) {
    if (face.face >= number_of_directions) {
      ERROR("The direction " << face.face << " of the face " << face.id
                             << " isn't one of the " << number_of_directions
                             << " directions of the patch");
    }
    if (points_of(face) > face_points_[face.face]) {
      ERROR("The face " << face.id << " has " << points_of(face)
                        << " points, more than the " << face_points_[face.face]
                        << " of its direction");
    }
    const size_t size = points_of(face) * number_of_components_;
    outbox_.faces.emplace(face.id, std::pair{outbox_size, size});
    slots[face.face].push_back(face.slot);
    offsets[face.face].push_back(outbox_size);
    points[face.face].push_back(points_of(face));
    outbox_size += size;
    for (const auto& neighbor : face.neighbors) {
      read_patches_.push_back(neighbor.first);
    }
  }
  averaging_in_direction_.resize(number_of_directions);
  for (size_t face = 0; face < number_of_directions; ++face) {
    InDirection& in_direction = averaging_in_direction_[face];
    in_direction.slots =
        to_device(exec, slots[face], "DG patch averaging non-conforming faces");
    in_direction.offsets = to_device(exec, offsets[face],
                                     "DG patch averaging non-conforming faces");
    set_points(in_direction, points[face]);
    slots[face].clear();
    offsets[face].clear();
  }
  std::vector<std::vector<size_t>> rows(number_of_directions);
  std::vector<std::vector<size_t>> matrix_offsets(number_of_directions);
  std::vector<std::vector<size_t>> raw_slots(number_of_directions);
  std::vector<std::vector<size_t>> raw_offsets(number_of_directions);
  std::vector<std::vector<size_t>> raw_points(number_of_directions);
  size_t matrix_size = 0;
  interpolated_data_ = interpolated_faces.device_neighbor_data();
  for (const InterpolatingFace& face : interpolating_) {
    if (face.face >= number_of_directions) {
      ERROR("The direction " << face.face << " of the face " << face.id
                             << " isn't one of the " << number_of_directions
                             << " directions of the patch");
    }
    if (face.interpolated >= interpolated_faces.size()) {
      ERROR("The face " << face.id << " is the interpolated face "
                        << face.interpolated << " of only "
                        << interpolated_faces.size());
    }
    interpolated_blocks_.emplace_back(
        interpolated_faces.data_offset(face.interpolated),
        interpolated_faces.data_size(face.interpolated));
    read_patches_.push_back(face.neighbor_patch);
    if (points_of(face) > face_points_[face.face]) {
      ERROR("The face " << face.id << " has " << points_of(face)
                        << " points, more than the " << face_points_[face.face]
                        << " of its direction");
    }
    if (face.neighbor_interpolates) {
      // The neighbor interpolates the face's data itself
      const size_t size = points_of(face) * number_of_components_;
      outbox_.faces.emplace(face.id, std::pair{outbox_size, size});
      raw_slots[face.face].push_back(face.slot);
      raw_offsets[face.face].push_back(outbox_size);
      raw_points[face.face].push_back(points_of(face));
      outbox_size += size;
      continue;
    }
    if (face.to_neighbor.columns() != points_of(face) or
        face.to_neighbor.rows() != face.neighbor_points.size()) {
      ERROR("The matrix of the face "
            << face.id << " is " << face.to_neighbor.rows() << "x"
            << face.to_neighbor.columns() << " instead of "
            << face.neighbor_points.size() << "x" << points_of(face));
    }
    const size_t size = face.neighbor_points.size() * number_of_components_;
    outbox_.faces.emplace(face.id, std::pair{outbox_size, size});
    outbox_.points.emplace(face.id, face.neighbor_points);
    slots[face.face].push_back(face.slot);
    offsets[face.face].push_back(outbox_size);
    points[face.face].push_back(points_of(face));
    rows[face.face].push_back(face.to_neighbor.rows());
    matrix_offsets[face.face].push_back(matrix_size);
    outbox_size += size;
    matrix_size += face.to_neighbor.rows() * face.to_neighbor.columns();
  }
  raw_in_direction_.resize(number_of_directions);
  for (size_t face = 0; face < number_of_directions; ++face) {
    raw_in_direction_[face].slots = to_device(
        exec, raw_slots[face], "DG patch non-conforming faces with raw data");
    raw_in_direction_[face].offsets = to_device(
        exec, raw_offsets[face], "DG patch non-conforming faces with raw data");
    set_points(raw_in_direction_[face], raw_points[face]);
  }
  interpolating_in_direction_.resize(number_of_directions);
  for (size_t face = 0; face < number_of_directions; ++face) {
    InDirection& in_direction = interpolating_in_direction_[face];
    in_direction.slots = to_device(
        exec, slots[face], "DG patch interpolating non-conforming faces");
    in_direction.offsets = to_device(
        exec, offsets[face], "DG patch interpolating non-conforming faces");
    in_direction.rows = to_device(
        exec, rows[face], "DG patch interpolating non-conforming faces");
    in_direction.matrix_offsets =
        to_device(exec, matrix_offsets[face],
                  "DG patch interpolating non-conforming faces");
    in_direction.max_rows =
        rows[face].empty() ? 0 : *std::ranges::max_element(rows[face]);
    set_points(in_direction, points[face]);
  }
  matrices_ = Kokkos::View<double*>{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "DG patch non-conforming face matrices"),
      matrix_size};
  const auto host_matrices =
      Kokkos::create_mirror(Kokkos::HostSpace{}, matrices_);
  size_t matrix_offset = 0;
  for (const InterpolatingFace& face : interpolating_) {
    if (face.neighbor_interpolates) {
      continue;
    }
    const Matrix& matrix = face.to_neighbor;
    for (size_t column = 0; column < matrix.columns(); ++column) {
      for (size_t row = 0; row < matrix.rows(); ++row) {
        host_matrices(matrix_offset + row + column * matrix.rows()) =
            matrix(row, column);
      }
    }
    matrix_offset += matrix.rows() * matrix.columns();
  }
  Kokkos::deep_copy(exec, matrices_, host_matrices);
  std::ranges::sort(read_patches_);
  const auto [first, last] = std::ranges::unique(read_patches_);
  read_patches_.erase(first, last);
  // The patch reads its own outbox without notices
  std::ranges::remove_copy(read_patches_, std::back_inserter(neighbor_patches_),
                           patch);
  for (auto& buffer : outbox_.buffers) {
    buffer = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, "DG patch non-conforming faces outbox"),
        outbox_size};
  }
  // The host mirrors are freed when the constructor returns
  exec.fence("DG patch non-conforming faces");
  evolution::patches::publish_device_outbox(patch, outbox_name, outbox_);
}

void DeviceNonconformingFaces::write(const Kokkos::DefaultExecutionSpace& exec,
                                     const std::vector<ConstView>& batches,
                                     const size_t buffer) {
  last_buffer_ = buffer;
  if (empty()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "dg_patch::DeviceNonconformingFaces::write"};
  const Kokkos::View<double*> outbox = gsl::at(outbox_.buffers, buffer);
  const size_t number_of_components = number_of_components_;
  for (size_t face = 0; face < face_points_.size(); ++face) {
    const ConstView& batch = batches[face];
    // The faces with several neighbors, and those whose neighbor interpolates
    // their data itself: their data, as it is
    for (const InDirection* const raw :
         {&averaging_in_direction_[face], &raw_in_direction_[face]}) {
      if (raw->slots.extent(0) == 0) {
        continue;
      }
      const auto slots = raw->slots;
      const auto offsets = raw->offsets;
      const auto points = raw->points;
      const size_t max_size = raw->max_points * number_of_components;
      Kokkos::parallel_for(
          "dg_patch::DeviceNonconformingFaces::write_raw",
          Kokkos::RangePolicy<>(exec, 0, slots.extent(0) * max_size),
          KOKKOS_LAMBDA(const size_t index) {
            const size_t i = index % max_size;
            const size_t j = index / max_size;
            const size_t number_of_points = points(j);
            if (i < number_of_points * number_of_components) {
              outbox(offsets(j) + i) =
                  batch(i % number_of_points, i / number_of_points, slots(j));
            }
          });
    }
    // The faces with one neighbor: their data interpolated to the points of
    // the neighbor's face, as `dg::MortarInterpolator::interpolate_to_neighbor`
    // does on the host (up to the order of the sums)
    if (const InDirection& interpolating = interpolating_in_direction_[face];
        interpolating.slots.extent(0) > 0) {
      apply_matrix_products(
          exec, "dg_patch::DeviceNonconformingFaces::write_interpolating",
          interpolating.slots.extent(0), interpolating.max_rows,
          number_of_components,
          InterpolationsToNeighbors{
              .slots = interpolating.slots,
              .offsets = interpolating.offsets,
              .face_rows = interpolating.rows,
              .matrix_offsets = interpolating.matrix_offsets,
              .face_points = interpolating.points,
              .matrices = matrices_,
              .batch = batch,
              .outbox = outbox});
    }
  }
}

void DeviceNonconformingFaces::build_reads(
    const Kokkos::DefaultExecutionSpace& exec) {
  using Block = evolution::patches::DeviceBlockCopies::Block;
  std::vector<evolution::patches::DeviceOutbox> outboxes{};
  std::vector<std::vector<Block>> to_interpolated(read_patches_.size());
  std::vector<std::vector<Block>> to_staged(read_patches_.size());
  outboxes.reserve(read_patches_.size());
  for (const size_t neighbor_patch : read_patches_) {
    outboxes.push_back(
        evolution::patches::device_outbox(patch_, neighbor_patch, outbox_name));
  }
  const auto neighbor_index = [this](const size_t neighbor_patch) {
    return static_cast<size_t>(
        std::distance(read_patches_.begin(),
                      std::ranges::lower_bound(read_patches_, neighbor_patch)));
  };
  const auto published_face = [this, &outboxes](
                                  const size_t index,
                                  const DirectionalId<3>& neighbor_face,
                                  const DirectionalId<3>& face) {
    const auto& faces = outboxes[index].faces;
    const auto published = faces.find(neighbor_face);
    if (published == faces.end()) {
      ERROR("The DG patch " << read_patches_[index]
                            << " doesn't publish the data of its face "
                            << neighbor_face << " for the face " << face);
    }
    return published->second;
  };
  // The neighbors' data of the faces with one neighbor, as it is
  for (size_t k = 0; k < interpolating_.size(); ++k) {
    const InterpolatingFace& face = interpolating_[k];
    const size_t index = neighbor_index(face.neighbor_patch);
    const auto [source, size] = published_face(index, face.neighbor, face.id);
    const auto [destination, expected_size] = interpolated_blocks_[k];
    if (size != expected_size) {
      ERROR("The DG patch " << face.neighbor_patch << " publishes " << size
                            << " values of its face " << face.neighbor
                            << " instead of " << expected_size
                            << " for the face " << face.id);
    }
    to_interpolated[index].push_back(
        {.source = source, .destination = destination, .size = size});
  }
  // The neighbors' data of the faces with several neighbors, staged one after
  // the other, and for each point the values at it, in the order of the
  // neighbors
  size_t staged_size = 0;
  std::vector<size_t> entries_begin{0};
  std::vector<size_t> entry_values{};
  std::vector<size_t> entry_strides{};
  std::vector<std::vector<size_t>> point_offsets(face_points_.size());
  for (const AveragingFace& face : averaging_) {
    const size_t number_of_points = points_of(face);
    point_offsets[face.face].push_back(entries_begin.size() - 1);
    std::vector<std::vector<std::pair<size_t, size_t>>> point_entries(
        number_of_points);
    for (const auto& [neighbor_patch, neighbor_face] : face.neighbors) {
      const size_t index = neighbor_index(neighbor_patch);
      const auto [source, size] = published_face(index, neighbor_face, face.id);
      const auto points = outboxes[index].points.find(neighbor_face);
      if (points == outboxes[index].points.end() or
          size != points->second.size() * number_of_components_) {
        ERROR("The DG patch "
              << neighbor_patch << " doesn't publish the points of the "
              << size / number_of_components_ << " values of its face "
              << neighbor_face << " on the face " << face.id);
      }
      const size_t stride = points->second.size();
      for (size_t i = 0; i < stride; ++i) {
        const size_t point = points->second[i];
        if (point >= number_of_points) {
          ERROR("The face " << neighbor_face << " has a value at the point "
                            << point << " of the face " << face.id
                            << ", which has " << number_of_points << " points");
        }
        point_entries[point].emplace_back(staged_size + i, stride);
      }
      to_staged[index].push_back(
          {.source = source, .destination = staged_size, .size = size});
      staged_size += size;
    }
    for (size_t point = 0; point < number_of_points; ++point) {
      if (point_entries[point].empty()) {
        ERROR("No neighbor of the face "
              << face.id << " has a value at its point " << point);
      }
      for (const auto& [value, stride] : point_entries[point]) {
        entry_values.push_back(value);
        entry_strides.push_back(stride);
      }
      entries_begin.push_back(entry_values.size());
    }
  }
  staged_ = Kokkos::View<double*>{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                         "DG patch non-conforming faces' staged data"),
      staged_size};
  entries_begin_ =
      to_device(exec, entries_begin, "DG patch non-conforming face entries");
  entry_values_ =
      to_device(exec, entry_values, "DG patch non-conforming face entries");
  entry_strides_ =
      to_device(exec, entry_strides, "DG patch non-conforming face entries");
  for (size_t face = 0; face < face_points_.size(); ++face) {
    averaging_in_direction_[face].point_offsets = to_device(
        exec, point_offsets[face], "DG patch averaging non-conforming faces");
  }
  for (size_t index = 0; index < read_patches_.size(); ++index) {
    reads_.push_back(Read{
        .neighbor_patch = read_patches_[index],
        .buffers = outboxes[index].buffers,
        .to_interpolated =
            evolution::patches::DeviceBlockCopies{exec, to_interpolated[index]},
        .to_staged =
            evolution::patches::DeviceBlockCopies{exec, to_staged[index]}});
  }
  // The host vectors are freed when this returns
  exec.fence("DG patch non-conforming faces");
  reads_built_ = true;
}

void DeviceNonconformingFaces::read(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<std::pair<size_t, size_t>>& notices) {
  if (empty()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "dg_patch::DeviceNonconformingFaces::read"};
  if (not reads_built_) {
    build_reads(exec);
  }
  for (const Read& read : reads_) {
    // The patch's own outbox in the buffer it wrote last, or the buffer of a
    // neighbor patch that its notice names
    size_t buffer = last_buffer_;
    if (read.neighbor_patch != patch_) {
      const auto notice = std::ranges::find_if(
          notices, [&read](const std::pair<size_t, size_t>& sender_and_buffer) {
            return sender_and_buffer.first == read.neighbor_patch;
          });
      if (notice == notices.end()) {
        ERROR("Got no notice of the data of the DG patch "
              << read.neighbor_patch << " in device memory");
      }
      buffer = notice->second;
    }
    const auto& source = gsl::at(read.buffers, buffer);
    if (not read.to_interpolated.empty()) {
      read.to_interpolated.apply(exec, interpolated_data_, source);
    }
    if (not read.to_staged.empty()) {
      read.to_staged.apply(exec, staged_, source);
    }
  }
}

void DeviceNonconformingFaces::apply(const Kokkos::DefaultExecutionSpace& exec,
                                     const size_t direction,
                                     const View& exterior) const {
  if (averaging_in_direction_.empty() or
      averaging_in_direction_[direction].slots.extent(0) == 0) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "dg_patch::DeviceNonconformingFaces::apply"};
  const InDirection& in_direction = averaging_in_direction_[direction];
  const auto slots = in_direction.slots;
  const auto point_offsets = in_direction.point_offsets;
  const auto entries_begin = entries_begin_;
  const auto entry_values = entry_values_;
  const auto entry_strides = entry_strides_;
  const auto staged = staged_;
  const auto points = in_direction.points;
  const size_t max_points = in_direction.max_points;
  const size_t number_of_components = number_of_components_;
  // A thread for each point, component and face, summing the values at the
  // point as an element's `receive_boundary_data` does, starting from zero
  Kokkos::parallel_for(
      "dg_patch::DeviceNonconformingFaces::apply",
      Kokkos::RangePolicy<>(
          exec, 0, slots.extent(0) * number_of_components * max_points),
      KOKKOS_LAMBDA(const size_t index) {
        const size_t i = index % max_points;
        const size_t c = (index / max_points) % number_of_components;
        const size_t j = index / (max_points * number_of_components);
        if (i >= points(j)) {
          return;
        }
        const size_t point = point_offsets(j) + i;
        const size_t begin = entries_begin(point);
        const size_t end = entries_begin(point + 1);
        double sum = 0.0;
        for (size_t e = begin; e < end; ++e) {
          sum += staged(entry_values(e) + c * entry_strides(e));
        }
        exterior(i, c, slots(j)) = sum / static_cast<double>(end - begin);
      });
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
