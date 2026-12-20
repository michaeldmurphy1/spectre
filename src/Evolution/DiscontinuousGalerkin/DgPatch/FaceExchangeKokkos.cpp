// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceExchangeKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::dg::dg_patch {
namespace {
template <typename T>
Kokkos::View<T*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                           const std::vector<T>& values, const char* label) {
  Kokkos::View<T*> result{Kokkos::view_alloc(exec, std::string{label}),
                          values.size()};
  const auto host = Kokkos::create_mirror_view(result);
  for (size_t i = 0; i < values.size(); ++i) {
    host(i) = values[i];
  }
  Kokkos::deep_copy(exec, result, host);
  exec.fence("DeviceFaceExchange");
  return result;
}
}  // namespace

DeviceFaceExchange::DeviceFaceExchange(
    const Kokkos::DefaultExecutionSpace& exec, const size_t patch,
    const DgPatchElements& elements, const size_t number_of_components,
    const std::vector<std::pair<size_t, size_t>>& all_sources,
    const std::vector<std::pair<size_t, size_t>>& all_destinations,
    const std::vector<bool>& included, std::string outbox_prefix,
    const size_t number_of_buffers)
    : patch_(patch),
      outbox_prefix_(std::move(outbox_prefix)),
      number_of_buffers_(number_of_buffers),
      number_of_components_(number_of_components) {
  const auto& all_faces = elements.exchanged_faces();
  if (all_sources.size() != all_faces.size() or
      all_destinations.size() != all_faces.size() or
      (not included.empty() and included.size() != all_faces.size())) {
    ERROR("Got " << all_sources.size() << " sources, "
                 << all_destinations.size() << " destinations and "
                 << included.size() << " inclusions for " << all_faces.size()
                 << " exchanged faces");
  }
  if (number_of_buffers_ < 2 or number_of_buffers_ % 2 != 0) {
    ERROR("The number of buffers must be even and at least 2, not "
          << number_of_buffers_);
  }
  // The included faces
  std::vector<std::pair<size_t, size_t>> sources{};
  for (size_t k = 0; k < all_faces.size(); ++k) {
    if (included.empty() or included[k]) {
      exchanged_faces_.push_back(all_faces[k]);
      sources.push_back(all_sources[k]);
      destinations_.push_back(all_destinations[k]);
    }
  }
  number_of_faces_ = exchanged_faces_.size();
  if (number_of_faces_ == 0) {
    return;
  }
  // The faces of each source batch whose data is written to the outbox
  std::vector<std::pair<size_t, std::vector<size_t>>> source_faces{};
  for (size_t k = 0; k < number_of_faces_; ++k) {
    const auto& face = exchanged_faces_[k];
    face_ids_.emplace_back(elements.face_directions()[face.face],
                           elements.elements()[face.slot].id());
    local_.push_back(face.neighbor_patch == patch_);
    if (not local_.back() and
        not alg::found(neighbor_patches_, face.neighbor_patch)) {
      neighbor_patches_.push_back(face.neighbor_patch);
    }
    points_per_face_ =
        std::max(points_per_face_, face.mortar_mesh.number_of_grid_points());
    if (local_.back()) {
      continue;
    }
    const auto group = std::ranges::find_if(
        source_faces,
        [&](const auto& entry) { return entry.first == sources[k].first; });
    if (group == source_faces.end()) {
      source_faces.emplace_back(sources[k].first, std::vector<size_t>{k});
    } else {
      group->second.push_back(k);
    }
  }
  std::ranges::sort(neighbor_patches_);
  build_local_gathers(exec, sources);
  for (const auto& [source, faces] : source_faces) {
    std::vector<size_t> source_elements{};
    source_elements.reserve(faces.size());
    for (const size_t k : faces) {
      source_elements.push_back(sources[k].second);
    }
    writes_.push_back(Write{
        .source = source,
        .faces = to_device(exec, faces, "DeviceFaceExchange faces"),
        .elements =
            to_device(exec, source_elements, "DeviceFaceExchange elements")});
  }
  const size_t face_size = points_per_face_ * number_of_components;
  // Each buffer holds every other substep of the ring
  for (auto& buffer : buffers_) {
    buffer = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, "DeviceFaceExchange outbox"),
        face_size * number_of_faces_ * (number_of_buffers_ / 2)};
  }
  evolution::patches::DeviceOutbox faces_outbox{.buffers = buffers_};
  evolution::patches::DeviceOutbox mortars_outbox{.buffers = buffers_,
                                                  .keyed_by_reader = true};
  for (size_t k = 0; k < number_of_faces_; ++k) {
    const auto& face = exchanged_faces_[k];
    const std::pair block{k * face_size, face_size};
    if (face.number_of_mortars == 1) {
      faces_outbox.faces.emplace(face_ids_[k], block);
    } else {
      // The data on the mortar is for the neighbor's face
      mortars_outbox.faces.emplace(
          DirectionalId<3>{face.neighbor_direction, face.neighbor}, block);
    }
  }
  exec.fence("DeviceFaceExchange");
  evolution::patches::publish_device_outbox(patch_, outbox_prefix_ + "_faces",
                                            std::move(faces_outbox));
  evolution::patches::publish_device_outbox(patch_, outbox_prefix_ + "_mortars",
                                            std::move(mortars_outbox));
}

// The data of the mortars of faces with one mortar, keyed by the face, and of
// faces with several mortars (h refinement), keyed by the neighbor's face (see
// `evolution::patches::DeviceOutbox::keyed_by_reader`). They share the
// buffers.
std::pair<std::string, DirectionalId<3>> DeviceFaceExchange::neighbor_block(
    const size_t k) const {
  const auto& face = exchanged_faces_[k];
  if (face.neighbor_has_mortars) {
    return {outbox_prefix_ + "_mortars", face_ids_[k]};
  }
  return {outbox_prefix_ + "_faces",
          DirectionalId<3>{face.neighbor_direction, face.neighbor}};
}

std::pair<Kokkos::View<double*>, size_t> DeviceFaceExchange::ring_slot(
    const std::array<Kokkos::View<double*>, 2>& buffers,
    const size_t ring_index) const {
  const Kokkos::View<double*>& buffer = gsl::at(buffers, ring_index % 2);
  return {buffer,
          (ring_index / 2) * (buffer.extent(0) / (number_of_buffers_ / 2))};
}

void DeviceFaceExchange::build_local_gathers(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<std::pair<size_t, size_t>>& sources) {
  // The exchanged faces of each face of the patch's elements
  std::unordered_map<DirectionalId<3>, std::vector<size_t>> faces_of_id{};
  for (size_t k = 0; k < number_of_faces_; ++k) {
    faces_of_id[face_ids_[k]].push_back(k);
  }
  // The faces of each (destination, source batch) whose neighbor is in the
  // patch, with the neighbor's exchanged face (whose data the neighbor would
  // write to the outbox, see `neighbor_block()`)
  std::vector<std::pair<std::pair<size_t, size_t>,
                        std::vector<std::pair<size_t, size_t>>>>
      groups{};
  for (size_t k = 0; k < number_of_faces_; ++k) {
    if (not local_[k]) {
      continue;
    }
    const auto& face = exchanged_faces_[k];
    const auto neighbor_faces = faces_of_id.find(
        DirectionalId<3>{face.neighbor_direction, face.neighbor});
    const auto neighbor_face =
        neighbor_faces == faces_of_id.end()
            ? std::vector<size_t>::const_iterator{}
            : std::ranges::find_if(
                  neighbor_faces->second, [&](const size_t neighbor_k) {
                    return exchanged_faces_[neighbor_k].neighbor ==
                           face_ids_[k].id();
                  });
    if (neighbor_faces == faces_of_id.end() or
        neighbor_face == neighbor_faces->second.end()) {
      ERROR("The patch " << patch_ << " doesn't exchange the face of "
                         << face.neighbor << " in the direction "
                         << face.neighbor_direction << " with its face "
                         << face_ids_[k]);
    }
    const auto key =
        std::pair{destinations_[k].first, sources[*neighbor_face].first};
    const auto group = std::ranges::find_if(
        groups, [&key](const auto& entry) { return entry.first == key; });
    const std::pair face_and_neighbor{k, *neighbor_face};
    if (group == groups.end()) {
      groups.emplace_back(key, std::vector{face_and_neighbor});
    } else {
      group->second.push_back(face_and_neighbor);
    }
  }
  for (const auto& [key, faces] : groups) {
    size_t number_of_points = 0;
    bool same_points = true;
    for (const auto& [k, neighbor_k] : faces) {
      const size_t points = exchanged_faces_[k].neighbor_points.size();
      same_points =
          same_points and
          points ==
              exchanged_faces_[faces.front().first].neighbor_points.size();
      number_of_points = std::max(number_of_points, points);
    }
    std::vector<size_t> destination_elements{};
    std::vector<size_t> source_elements{};
    std::vector<size_t> points_of_faces{};
    const Kokkos::View<size_t**> points{
        Kokkos::view_alloc(exec, "DeviceFaceExchange local gather"),
        number_of_points, faces.size()};
    const auto host_points = Kokkos::create_mirror_view(points);
    for (size_t j = 0; j < faces.size(); ++j) {
      const auto& [k, neighbor_k] = faces[j];
      const auto& neighbor_points = exchanged_faces_[k].neighbor_points;
      destination_elements.push_back(destinations_[k].second);
      source_elements.push_back(sources[neighbor_k].second);
      points_of_faces.push_back(neighbor_points.size());
      for (size_t f = 0; f < number_of_points; ++f) {
        host_points(f, j) = f < neighbor_points.size() ? neighbor_points[f] : 0;
      }
    }
    Kokkos::deep_copy(exec, points, host_points);
    local_gathers_.push_back(LocalGather{
        .destination = key.first,
        .source = key.second,
        .elements = to_device(exec, destination_elements,
                              "DeviceFaceExchange local gather"),
        .source_elements =
            to_device(exec, source_elements, "DeviceFaceExchange local gather"),
        .points = points,
        .number_of_points =
            same_points ? Kokkos::View<size_t*>{}
                        : to_device(exec, points_of_faces,
                                    "DeviceFaceExchange local gather")});
  }
}

size_t DeviceFaceExchange::write(const Kokkos::DefaultExecutionSpace& exec,
                                 const std::vector<ConstView>& batches) {
  const size_t buffer = next_buffer_;
  next_buffer_ = (next_buffer_ + 1) % number_of_buffers_;
  last_buffer_ = buffer;
  if (number_of_faces_ == 0) {
    return buffer;
  }
  // Indexed by point, component and face
  const auto [ring_buffer, offset] = ring_slot(buffers_, buffer);
  const Kokkos::View<double***, Kokkos::LayoutLeft, Kokkos::MemoryUnmanaged>
      outbox{
          Kokkos::subview(ring_buffer, std::pair{offset, ring_buffer.extent(0)})
              .data(),
          points_per_face_, number_of_components_, number_of_faces_};
  for (const Write& write : writes_) {
    if (write.source >= batches.size()) {
      ERROR("No source batch " << write.source << " among " << batches.size());
    }
    const ConstView& source = batches[write.source];
    const auto faces = write.faces;
    const auto elements = write.elements;
    // The faces of patches with several meshes are padded (see
    // `PatchMeshes`), possibly to more points than the largest mortar
    const size_t points = std::min(source.extent(0), points_per_face_);
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceFaceExchange::write",
        Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
            exec, {0, 0, 0}, {points, outbox.extent(1), faces.extent(0)}),
        KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t j) {
          outbox(f, c, faces(j)) = source(f, c, elements(j));
        });
  }
  return buffer;
}

void DeviceFaceExchange::build_gathers(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<size_t>& neighbor_patches) {
  // The outboxes of the neighbor patches, as they are needed
  std::map<std::pair<size_t, std::string>, evolution::patches::DeviceOutbox>
      outboxes{};
  const auto outbox =
      [&](const size_t neighbor_patch,
          const std::string& name) -> const evolution::patches::DeviceOutbox& {
    auto it = outboxes.find(std::pair{neighbor_patch, name});
    if (it == outboxes.end()) {
      it = outboxes
               .emplace(std::pair{neighbor_patch, name},
                        evolution::patches::device_outbox(patch_,
                                                          neighbor_patch, name))
               .first;
    }
    return it->second;
  };
  // The faces of each (neighbor patch, destination)
  std::vector<std::pair<std::pair<size_t, size_t>, std::vector<size_t>>>
      groups{};
  for (size_t k = 0; k < number_of_faces_; ++k) {
    // Faces whose neighbors are in the patch are read from the batches
    if (local_[k] or
        not alg::found(neighbor_patches, exchanged_faces_[k].neighbor_patch)) {
      continue;
    }
    const auto key =
        std::pair{exchanged_faces_[k].neighbor_patch, destinations_[k].first};
    const auto group = std::ranges::find_if(
        groups, [&key](const auto& entry) { return entry.first == key; });
    if (group == groups.end()) {
      groups.emplace_back(key, std::vector<size_t>{k});
    } else {
      group->second.push_back(k);
    }
  }
  for (const auto& [key, faces] : groups) {
    // The most points of the faces' mortars (which differ only in patches with
    // several meshes, whose faces are padded)
    size_t number_of_points = 0;
    bool same_points = true;
    for (const size_t k : faces) {
      const size_t points = exchanged_faces_[k].neighbor_points.size();
      same_points =
          same_points and
          points == exchanged_faces_[faces.front()].neighbor_points.size();
      number_of_points = std::max(number_of_points, points);
    }
    // Both outboxes of the neighbor patch share the buffers
    Gather gather{
        .neighbor_patch = key.first,
        .destination = key.second,
        .buffers =
            outbox(key.first, neighbor_block(faces.front()).first).buffers,
        .points_per_face = 0,
        .elements =
            Kokkos::View<size_t*>{
                Kokkos::view_alloc(exec, "DeviceFaceExchange gather"),
                faces.size()},
        .sources = Kokkos::View<size_t*>{Kokkos::view_alloc(
                                             exec, "DeviceFaceExchange gather"),
                                         faces.size()},
        .points = Kokkos::View<size_t**>{Kokkos::view_alloc(
                                             exec, "DeviceFaceExchange gather"),
                                         number_of_points, faces.size()},
        .number_of_points = {}};
    if (not same_points) {
      gather.number_of_points = Kokkos::View<size_t*>{
          Kokkos::view_alloc(exec, "DeviceFaceExchange gather"), faces.size()};
    }
    const auto host_number_of_points =
        Kokkos::create_mirror_view(gather.number_of_points);
    const auto host_elements = Kokkos::create_mirror_view(gather.elements);
    const auto host_sources = Kokkos::create_mirror_view(gather.sources);
    const auto host_points = Kokkos::create_mirror_view(gather.points);
    for (size_t j = 0; j < faces.size(); ++j) {
      const auto& face = exchanged_faces_[faces[j]];
      const auto [name, neighbor_key] = neighbor_block(faces[j]);
      const auto& neighbor_outbox = outbox(face.neighbor_patch, name);
      const auto source = neighbor_outbox.faces.find(neighbor_key);
      if (source == neighbor_outbox.faces.end() or
          neighbor_outbox.buffers[0].data() != gather.buffers[0].data()) {
        ERROR("The patch " << face.neighbor_patch
                           << " doesn't exchange the face of " << face.neighbor
                           << " in the direction " << face.neighbor_direction
                           << " with the patch " << patch_ << " in its outbox '"
                           << name << "'");
      }
      const auto [offset, size] = source->second;
      const size_t points_per_face = size / number_of_components_;
      if (j == 0) {
        gather.points_per_face = points_per_face;
      }
      if ((same_points and face.neighbor_points.size() != number_of_points) or
          points_per_face != gather.points_per_face or
          points_per_face < face.neighbor_points.size() or
          size != points_per_face * number_of_components_) {
        ERROR("The patch " << face.neighbor_patch << " has " << size
                           << " values of the face of " << face.neighbor
                           << " in the direction " << face.neighbor_direction
                           << ", which don't fit its mortar of "
                           << face.neighbor_points.size() << " points with "
                           << number_of_components_ << " components");
      }
      host_elements(j) = destinations_[faces[j]].second;
      host_sources(j) = offset;
      for (size_t f = 0; f < number_of_points; ++f) {
        host_points(f, j) =
            f < face.neighbor_points.size() ? face.neighbor_points[f] : 0;
      }
      if (not same_points) {
        host_number_of_points(j) = face.neighbor_points.size();
      }
    }
    Kokkos::deep_copy(exec, gather.elements, host_elements);
    Kokkos::deep_copy(exec, gather.sources, host_sources);
    Kokkos::deep_copy(exec, gather.points, host_points);
    Kokkos::deep_copy(exec, gather.number_of_points, host_number_of_points);
    exec.fence("DeviceFaceExchange");
    gathers_.push_back(std::move(gather));
  }
  gathered_patches_.insert(gathered_patches_.end(), neighbor_patches.begin(),
                           neighbor_patches.end());
}

void DeviceFaceExchange::gather(
    const Kokkos::DefaultExecutionSpace& exec, const View& exterior,
    const size_t destination, const std::vector<ConstView>& batches,
    const std::vector<std::pair<size_t, size_t>>& notices,
    const bool only_noticed) {
  if (number_of_faces_ == 0) {
    return;
  }
  // The faces whose neighbors are in the patch, from the source batches
  for (const LocalGather& gather : local_gathers_) {
    if (gather.destination != destination or only_noticed) {
      continue;
    }
    if (gather.source >= batches.size()) {
      ERROR("No source batch " << gather.source << " among " << batches.size());
    }
    const ConstView& source = batches[gather.source];
    const auto elements = gather.elements;
    const auto source_elements = gather.source_elements;
    const auto points = gather.points;
    const auto number_of_points = gather.number_of_points;
    const bool same_points = number_of_points.extent(0) == 0;
    const size_t points_per_face = points.extent(0);
    const size_t number_of_components = exterior.extent(1);
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceFaceExchange::gather_local",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                            Kokkos::IndexType<size_t>>(
            exec, 0,
            points_per_face * number_of_components * elements.extent(0)),
        KOKKOS_LAMBDA(const size_t index) {
          const size_t f = index % points_per_face;
          const size_t c = (index / points_per_face) % number_of_components;
          const size_t j = index / (points_per_face * number_of_components);
          if (not same_points and f >= number_of_points(j)) {
            return;
          }
          exterior(f, c, elements(j)) =
              source(points(f, j), c, source_elements(j));
        });
  }
  // The gathers of the neighbors whose data is read for the first time
  std::vector<size_t> new_patches{};
  if (only_noticed) {
    for (const auto& [neighbor_patch, buffer] : notices) {
      if (not alg::found(gathered_patches_, neighbor_patch)) {
        new_patches.push_back(neighbor_patch);
      }
    }
  } else if (gathered_patches_.empty()) {
    new_patches = neighbor_patches_;
    new_patches.push_back(patch_);
  }
  if (not new_patches.empty()) {
    build_gathers(exec, new_patches);
  }
  for (const Gather& gather : gathers_) {
    if (gather.destination != destination) {
      continue;
    }
    // The patch's own outbox in the buffer it wrote last, or the buffer of a
    // neighbor patch that its notice names
    size_t buffer = last_buffer_;
    const auto notice = std::ranges::find_if(
        notices, [&gather](const std::pair<size_t, size_t>& entry) {
          return entry.first == gather.neighbor_patch;
        });
    if (only_noticed and notice == notices.end()) {
      continue;
    }
    if (gather.neighbor_patch != patch_) {
      if (notice == notices.end() or notice->second >= number_of_buffers_) {
        ERROR("No notice of the data of the patch "
              << gather.neighbor_patch << " for the patch " << patch_);
      }
      buffer = notice->second;
    }
    const auto [ring_buffer, offset] = ring_slot(gather.buffers, buffer);
    const Kokkos::View<const double*> outbox =
        Kokkos::subview(ring_buffer, std::pair{offset, ring_buffer.extent(0)});
    const size_t points_per_face = gather.points_per_face;
    const auto elements = gather.elements;
    const auto sources = gather.sources;
    const auto points = gather.points;
    const auto number_of_points = gather.number_of_points;
    const bool same_points = number_of_points.extent(0) == 0;
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceFaceExchange::gather",
        Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
            exec, {0, 0, 0},
            {points.extent(0), exterior.extent(1), elements.extent(0)}),
        KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t j) {
          if (not same_points and f >= number_of_points(j)) {
            return;
          }
          exterior(f, c, elements(j)) =
              outbox(sources(j) + points(f, j) + points_per_face * c);
        });
  }
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
