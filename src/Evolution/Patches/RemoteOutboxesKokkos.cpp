// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"
#include "Utilities/StdHelpers.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <mutex>
#endif  // SPECTRE_KOKKOS

namespace evolution::patches {
void RemoteLayout::Face::pup(PUP::er& p) {
  p | key;
  p | offset;
  p | size;
  p | points;
}

void RemoteLayout::Outbox::pup(PUP::er& p) {
  p | name;
  p | faces;
}

void RemoteLayout::pup(PUP::er& p) {
  p | outboxes;
  p | size;
}

void RemoteData::pup(PUP::er& p) {
  p | writer;
  p | layout;
  p | data;
}

#ifdef SPECTRE_KOKKOS
namespace {
// The data that the patches of the process received from remote patches, by
// reader and writer: the reader's copy of the writer's outboxes in device
// memory and the host data of the last message, kept until the copy from it
// is done
class Received {
 public:
  struct Entry {
    Kokkos::View<double*> buffer{};
    std::vector<double> host_data{};
  };

  // Never destroyed, as the finalize hook runs in an `std::atexit` handler
  // registered before the registry is constructed (see
  // `Parallel::device_execution_space()`)
  static Received& instance() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    static auto* const received = new Received{};
    return *received;
  }

  // Runs `function` on the entry of the reader and writer under the lock
  template <typename Function>
  void with_entry(const size_t reader, const size_t writer,
                  const Function& function) {
    const std::scoped_lock lock{mutex_};
    if (not finalize_hook_pushed_) {
      // The device memory must be freed before Kokkos is finalized
      Kokkos::push_finalize_hook([]() { Received::instance().clear(); });
      finalize_hook_pushed_ = true;
    }
    function(entries_[std::pair{reader, writer}]);
  }

  void withdraw(const size_t reader) {
    const std::scoped_lock lock{mutex_};
    std::erase_if(entries_, [&reader](const auto& entry) {
      return entry.first.first == reader;
    });
  }

  void clear() {
    const std::scoped_lock lock{mutex_};
    entries_.clear();
  }

 private:
  std::mutex mutex_{};
  std::map<std::pair<size_t, size_t>, Entry> entries_{};
  bool finalize_hook_pushed_ = false;
};
}  // namespace

RemoteOutboxes::RemoteOutboxes(
    const Kokkos::DefaultExecutionSpace& exec, const size_t patch,
    const std::vector<Element<3>>& elements, const PatchTable<3>& patch_table,
    const std::function<bool(const std::string&)>& include_outbox,
    const size_t number_of_buffers)
    : patch_(patch), number_of_buffers_(number_of_buffers) {
  if (not has_remote_patches()) {
    return;
  }
  std::unordered_map<ElementId<3>, const Element<3>*> elements_by_id{};
  for (const Element<3>& element : elements) {
    elements_by_id.emplace(element.id(), &element);
  }
  auto outboxes = published_device_outboxes(patch);
  if (include_outbox) {
    std::erase_if(outboxes, [&include_outbox](const auto& name_and_outbox) {
      return not include_outbox(name_and_outbox.first);
    });
  }
  // The faces of each outbox in a fixed order, so that the data is the same
  // in every run
  std::vector<std::vector<DirectionalId<3>>> keys(outboxes.size());
  // For each reader and outbox: the blocks of the outbox (offset and size)
  // that it reads, and the faces (indices in `keys`) of each block
  using Blocks = std::map<std::pair<size_t, size_t>, std::vector<size_t>>;
  std::map<size_t, std::vector<Blocks>> blocks_of_readers{};
  for (size_t o = 0; o < outboxes.size(); ++o) {
    const auto& [name, outbox] = outboxes[o];
    for (const auto& [key, block] : outbox.faces) {
      keys[o].push_back(key);
    }
    std::ranges::sort(keys[o], [&outbox](const DirectionalId<3>& lhs,
                                         const DirectionalId<3>& rhs) {
      const auto& lhs_block = outbox.faces.at(lhs);
      const auto& rhs_block = outbox.faces.at(rhs);
      return lhs_block < rhs_block or (lhs_block == rhs_block and lhs < rhs);
    });
    for (size_t k = 0; k < keys[o].size(); ++k) {
      const DirectionalId<3>& key = keys[o][k];
      const auto add_reader = [&](const ElementId<3>& reader_element) {
        const size_t reader = patch_table.location(reader_element).patch;
        if (not is_remote(patch, reader)) {
          return;
        }
        auto& reader_blocks = blocks_of_readers[reader];
        reader_blocks.resize(outboxes.size());
        auto& faces = reader_blocks[o][outbox.faces.at(key)];
        if (not alg::found(faces, k)) {
          faces.push_back(k);
        }
      };
      // The reading face, or the neighbors of the writing face
      if (outbox.keyed_by_reader) {
        add_reader(key.id());
        continue;
      }
      const auto element = elements_by_id.find(key.id());
      if (element == elements_by_id.end()) {
        ERROR("The outbox '" << name << "' of the patch " << patch
                             << " has the face " << key
                             << ", whose element isn't in the patch");
      }
      const auto& neighbors = element->second->neighbors();
      const auto in_direction = neighbors.find(key.direction());
      if (in_direction == neighbors.end()) {
        continue;
      }
      for (const ElementId<3>& neighbor : in_direction->second) {
        add_reader(neighbor);
      }
    }
  }
  for (const auto& [reader, reader_blocks] : blocks_of_readers) {
    readers_.push_back(reader);
    Reader& data = reader_data_.emplace_back();
    data.patch = reader;
    size_t size = 0;
    for (size_t o = 0; o < outboxes.size(); ++o) {
      const auto& [name, outbox] = outboxes[o];
      if (reader_blocks[o].empty()) {
        continue;
      }
      RemoteLayout::Outbox& layout = data.layout.outboxes.emplace_back();
      layout.name = name;
      std::vector<DeviceBlockCopies::Block> blocks{};
      for (const auto& [block, faces] : reader_blocks[o]) {
        blocks.push_back(
            {.source = block.first, .destination = size, .size = block.second});
        for (const size_t k : faces) {
          const DirectionalId<3>& key = keys[o][k];
          const auto points = outbox.points.find(key);
          layout.faces.push_back(RemoteLayout::Face{
              .key = key,
              .offset = size,
              .size = block.second,
              .points = points == outbox.points.end()
                            ? std::nullopt
                            : std::optional{points->second}});
        }
        size += block.second;
      }
      data.reads.push_back(Reads{.buffers = outbox.buffers,
                                 .copies = DeviceBlockCopies{exec, blocks}});
    }
    data.layout.size = size;
    data.buffer = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "RemoteOutboxes buffer"),
        size};
    data.host_buffer = Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "RemoteOutboxes host buffer"),
        size};
  }
  exec.fence("RemoteOutboxes");
}

void RemoteOutboxes::check_readers(
    const std::vector<size_t>& neighbor_patches) const {
  std::vector<size_t> remote_neighbors{};
  for (const size_t neighbor : neighbor_patches) {
    if (is_remote(neighbor, patch_)) {
      remote_neighbors.push_back(neighbor);
    }
  }
  std::ranges::sort(remote_neighbors);
  if (remote_neighbors != readers_) {
    ERROR("The patch " << patch_ << " exchanges data with the remote patches "
                       << remote_neighbors
                       << ", but its outboxes have faces for the patches "
                       << readers_);
  }
}

void RemoteOutboxes::enqueue(const Kokkos::DefaultExecutionSpace& exec,
                             const size_t buffer) {
  if (readers_.empty()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{"RemoteOutboxes::enqueue"};
  for (const Reader& reader : reader_data_) {
    for (const Reads& reads : reader.reads) {
      // The substep `buffer` of the ring (each buffer holds every other
      // substep)
      const Kokkos::View<double*>& ring_buffer =
          gsl::at(reads.buffers, buffer % 2);
      const size_t offset =
          (buffer / 2) * (ring_buffer.extent(0) / (number_of_buffers_ / 2));
      reads.copies.apply(
          exec, reader.buffer,
          Kokkos::subview(ring_buffer,
                          std::pair{offset, ring_buffer.extent(0)}));
    }
    Kokkos::deep_copy(exec, reader.host_buffer, reader.buffer);
  }
}

std::vector<std::pair<size_t, RemoteData>> RemoteOutboxes::data() {
  std::vector<std::pair<size_t, RemoteData>> result{};
  result.reserve(reader_data_.size());
  for (Reader& reader : reader_data_) {
    RemoteData& data = result.emplace_back(reader.patch, RemoteData{}).second;
    data.writer = patch_;
    if (not reader.layout_sent) {
      data.layout = reader.layout;
      reader.layout_sent = true;
    }
    const gsl::span<const double> values{reader.host_buffer.data(),
                                         reader.host_buffer.size()};
    data.data.assign(values.begin(), values.end());
  }
  return result;
}

std::pair<size_t, size_t> receive_remote_data(
    const Kokkos::DefaultExecutionSpace& exec, const size_t reader,
    RemoteData data) {
  const Kokkos::Profiling::ScopedRegion region{"receive_remote_data"};
  const size_t writer = data.writer;
  Received::instance().with_entry(reader, writer, [&](Received::Entry& entry) {
    if (data.layout.has_value()) {
      // The copies of the writer's outboxes, which share the buffer
      entry.buffer = Kokkos::View<double*>{
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                             "Copy of remote outboxes"),
          data.layout->size};
      for (const RemoteLayout::Outbox& layout : data.layout->outboxes) {
        DeviceOutbox outbox{.buffers = {{entry.buffer, entry.buffer}},
                            .faces = {},
                            .points = {}};
        for (const RemoteLayout::Face& face : layout.faces) {
          outbox.faces.emplace(face.key, std::pair{face.offset, face.size});
          if (face.points.has_value()) {
            outbox.points.emplace(face.key, *face.points);
          }
        }
        set_remote_device_outbox(reader, writer, layout.name,
                                 std::move(outbox));
      }
    }
    if (entry.buffer.empty() and not data.data.empty()) {
      ERROR("The patch " << reader << " got data of the remote patch " << writer
                         << " without its layout, which the "
                            "first data after the patch was "
                            "built has");
    }
    if (entry.buffer.size() != data.data.size()) {
      ERROR("The patch " << reader << " got " << data.data.size()
                         << " values from the remote patch " << writer
                         << " instead of " << entry.buffer.size());
    }
    // Kept until the next data of the writer, so that the copy can
    // complete asynchronously
    entry.host_data = std::move(data.data);
    const Kokkos::View<const double*, Kokkos::HostSpace,
                       Kokkos::MemoryUnmanaged>
        host{entry.host_data.data(), entry.host_data.size()};
    Kokkos::deep_copy(exec, entry.buffer, host);
  });
  return {writer, 0};
}

void withdraw_remote_data(const size_t reader) {
  Received::instance().withdraw(reader);
}
#endif  // SPECTRE_KOKKOS
}  // namespace evolution::patches
