// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceExchangeKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cstddef>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace evolution::dg::dg_patch {
namespace {
using Outboxes = std::array<Kokkos::View<double***, Kokkos::LayoutLeft>, 2>;

// The outboxes of a patch and the index in them of each face, by direction and
// element
struct PublishedFaces {
  Outboxes outboxes{};
  std::unordered_map<DirectionalId<3>, size_t> indices{};
};

// The published faces of the patches of the process
class Registry {
 public:
  // Never destroyed, as the finalize hook runs in an `std::atexit` handler
  // registered before the registry is constructed (see
  // `Parallel::device_execution_space()`)
  static Registry& instance() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    static auto* const registry = new Registry{};
    return *registry;
  }

  void publish(const size_t patch, PublishedFaces faces) {
    const std::scoped_lock lock{mutex_};
    if (not finalize_hook_pushed_) {
      // The device memory must be freed before Kokkos is finalized
      Kokkos::push_finalize_hook([]() { Registry::instance().clear(); });
      finalize_hook_pushed_ = true;
    }
    patches_.insert_or_assign(patch, std::move(faces));
  }

  PublishedFaces published(const size_t patch) {
    const std::scoped_lock lock{mutex_};
    const auto it = patches_.find(patch);
    if (it == patches_.end()) {
      ERROR("The patch " << patch
                         << " hasn't published its faces in this process");
    }
    return it->second;
  }

  void withdraw(const size_t patch) {
    const std::scoped_lock lock{mutex_};
    patches_.erase(patch);
  }

  void clear() {
    const std::scoped_lock lock{mutex_};
    patches_.clear();
  }

 private:
  std::mutex mutex_{};
  std::unordered_map<size_t, PublishedFaces> patches_{};
  bool finalize_hook_pushed_ = false;
};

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
    const std::vector<std::pair<size_t, size_t>>& sources,
    const std::vector<std::pair<size_t, size_t>>& destinations)
    : patch_(patch),
      number_of_faces_(elements.exchanged_faces().size()),
      exchanged_faces_(elements.exchanged_faces()),
      destinations_(destinations) {
  if (sources.size() != number_of_faces_ or
      destinations.size() != number_of_faces_) {
    ERROR("Got " << sources.size() << " sources and " << destinations.size()
                 << " destinations for " << number_of_faces_
                 << " exchanged faces");
  }
  if (number_of_faces_ == 0) {
    return;
  }
  size_t number_of_points = 0;
  // The faces of each source batch
  std::vector<std::pair<size_t, std::vector<size_t>>> source_faces{};
  PublishedFaces published{};
  for (size_t k = 0; k < number_of_faces_; ++k) {
    const auto& face = exchanged_faces_[k];
    if (not alg::found(neighbor_patches_, face.neighbor_patch)) {
      neighbor_patches_.push_back(face.neighbor_patch);
    }
    number_of_points =
        std::max(number_of_points, face.mortar_mesh.number_of_grid_points());
    const auto group = std::ranges::find_if(
        source_faces,
        [&](const auto& entry) { return entry.first == sources[k].first; });
    if (group == source_faces.end()) {
      source_faces.emplace_back(sources[k].first, std::vector<size_t>{k});
    } else {
      group->second.push_back(k);
    }
    published.indices.emplace(
        DirectionalId<3>{elements.face_directions()[face.face],
                         elements.elements()[face.slot].id()},
        k);
  }
  std::ranges::sort(neighbor_patches_);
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
  for (auto& outbox : outboxes_) {
    outbox = Kokkos::View<double***, Kokkos::LayoutLeft>{
        Kokkos::view_alloc(exec, "DeviceFaceExchange outbox"), number_of_points,
        number_of_components, number_of_faces_};
  }
  exec.fence("DeviceFaceExchange");
  published.outboxes = outboxes_;
  Registry::instance().publish(patch_, std::move(published));
}

size_t DeviceFaceExchange::write(const Kokkos::DefaultExecutionSpace& exec,
                                 const std::vector<ConstView>& batches) {
  const size_t buffer = next_buffer_;
  next_buffer_ = 1 - next_buffer_;
  const auto outbox = gsl::at(outboxes_, buffer);
  for (const Write& write : writes_) {
    if (write.source >= batches.size()) {
      ERROR("No source batch " << write.source << " among " << batches.size());
    }
    const ConstView& source = batches[write.source];
    const auto faces = write.faces;
    const auto elements = write.elements;
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceFaceExchange::write",
        Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
            exec, {0, 0, 0},
            {source.extent(0), outbox.extent(1), faces.extent(0)}),
        KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t j) {
          outbox(f, c, faces(j)) = source(f, c, elements(j));
        });
  }
  return buffer;
}

void DeviceFaceExchange::build_gathers(
    const Kokkos::DefaultExecutionSpace& exec) {
  std::unordered_map<size_t, PublishedFaces> neighbors{};
  for (const size_t neighbor : neighbor_patches_) {
    neighbors.emplace(neighbor, Registry::instance().published(neighbor));
  }
  // The faces of each (neighbor patch, destination)
  std::vector<std::pair<std::pair<size_t, size_t>, std::vector<size_t>>>
      groups{};
  for (size_t k = 0; k < number_of_faces_; ++k) {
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
    const auto& published = neighbors.at(key.first);
    const size_t number_of_points =
        exchanged_faces_[faces.front()].neighbor_points.size();
    Gather gather{.neighbor_patch = key.first,
                  .destination = key.second,
                  .outboxes = published.outboxes,
                  .elements =
                      Kokkos::View<size_t*>{
                          Kokkos::view_alloc(exec, "DeviceFaceExchange gather"),
                          faces.size()},
                  .sources =
                      Kokkos::View<size_t*>{
                          Kokkos::view_alloc(exec, "DeviceFaceExchange gather"),
                          faces.size()},
                  .points = Kokkos::View<size_t**>{
                      Kokkos::view_alloc(exec, "DeviceFaceExchange gather"),
                      number_of_points, faces.size()}};
    const auto host_elements = Kokkos::create_mirror_view(gather.elements);
    const auto host_sources = Kokkos::create_mirror_view(gather.sources);
    const auto host_points = Kokkos::create_mirror_view(gather.points);
    for (size_t j = 0; j < faces.size(); ++j) {
      const auto& face = exchanged_faces_[faces[j]];
      const auto source = published.indices.find(
          DirectionalId<3>{face.neighbor_direction, face.neighbor});
      if (source == published.indices.end()) {
        ERROR("The patch " << face.neighbor_patch
                           << " doesn't exchange the face of " << face.neighbor
                           << " in the direction " << face.neighbor_direction
                           << " with the patch " << patch_);
      }
      if (face.neighbor_points.size() != number_of_points) {
        ERROR("Mortars of one destination with different numbers of points: "
              << face.neighbor_points.size() << " and " << number_of_points);
      }
      host_elements(j) = destinations_[faces[j]].second;
      host_sources(j) = source->second;
      for (size_t f = 0; f < number_of_points; ++f) {
        host_points(f, j) = face.neighbor_points[f];
      }
    }
    Kokkos::deep_copy(exec, gather.elements, host_elements);
    Kokkos::deep_copy(exec, gather.sources, host_sources);
    Kokkos::deep_copy(exec, gather.points, host_points);
    exec.fence("DeviceFaceExchange");
    gathers_.push_back(std::move(gather));
  }
  gathers_built_ = true;
}

void DeviceFaceExchange::gather(
    const Kokkos::DefaultExecutionSpace& exec, const View& exterior,
    const size_t destination,
    const std::vector<std::pair<size_t, size_t>>& notices) {
  if (number_of_faces_ == 0) {
    return;
  }
  if (not gathers_built_) {
    build_gathers(exec);
  }
  for (const Gather& gather : gathers_) {
    if (gather.destination != destination) {
      continue;
    }
    const auto notice = std::ranges::find_if(
        notices, [&gather](const std::pair<size_t, size_t>& entry) {
          return entry.first == gather.neighbor_patch;
        });
    if (notice == notices.end()) {
      ERROR("No notice of the data of the patch "
            << gather.neighbor_patch << " for the patch " << patch_);
    }
    const auto outbox = gather.outboxes.at(notice->second);
    const auto elements = gather.elements;
    const auto sources = gather.sources;
    const auto points = gather.points;
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::DeviceFaceExchange::gather",
        Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
            exec, {0, 0, 0},
            {points.extent(0), exterior.extent(1), elements.extent(0)}),
        KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t j) {
          exterior(f, c, elements(j)) = outbox(points(f, j), c, sources(j));
        });
  }
}

void withdraw_published_faces(const size_t patch) {
  Registry::instance().withdraw(patch);
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
