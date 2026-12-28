// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/LtsFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iterator>
#include <map>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Element.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceExchangeKokkos.hpp"
#include "Evolution/Patches/DeviceOutboxesKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Time/SelfStart.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/BoundarySlotHistory.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace evolution::dg::dg_patch {
namespace LtsFaces_detail {
template <typename T>
Kokkos::View<T*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                           const std::vector<T>& values) {
  Kokkos::View<T*> result{Kokkos::view_alloc(exec, "DG patch LTS faces"),
                          values.size()};
  const auto host = Kokkos::create_mirror_view(result);
  for (size_t i = 0; i < values.size(); ++i) {
    host(i) = values[i];
  }
  Kokkos::deep_copy(exec, result, host);
  exec.fence("DG patch LTS faces");
  return result;
}

// The most terms the kernel of `sum_couplings` takes at once
constexpr size_t max_terms_per_kernel = 72;

// magnitudes(f, j) = full(f, slots(j))
inline void gather_magnitudes(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double**>& magnitudes,
    const Kokkos::View<const double**, Kokkos::LayoutStride>& full,
    const Kokkos::View<const size_t*>& slots) {
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::LtsFaces::gather_magnitudes",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<2>>(
          exec, {0, 0}, {magnitudes.extent(0), magnitudes.extent(1)}),
      KOKKOS_LAMBDA(const size_t f, const size_t j) {
        magnitudes(f, j) = full(f, slots(j));
      });
}

// storage(f, c, j, entry) = magnitude(f, j) * corrections(f, c, j) on the
// first `points(j)` points of each face if given (faces of patches with
// several meshes are padded)
template <typename Storage>
void store_coupling(
    const Kokkos::DefaultExecutionSpace& exec, const Storage& storage,
    const size_t entry,
    const Kokkos::View<const double***, Kokkos::LayoutStride>& corrections,
    const Kokkos::View<const double**>& magnitude,
    const Kokkos::View<const size_t*>& points) {
  const bool padded = points.extent(0) > 0;
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::LtsFaces::store_coupling",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {corrections.extent(0), corrections.extent(1),
           corrections.extent(2)}),
      KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t j) {
        storage(f, c, j, entry) = (padded and f >= points(j))
                                      ? 0.0
                                      : magnitude(f, j) * corrections(f, c, j);
      });
}

// sum(f, c, j) (+)= sum_k coefficients[k] * storage(f, c, j, entries[k])
template <typename Storage>
void sum_couplings(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& sum,
    const Storage& storage,
    const Kokkos::Array<size_t, max_terms_per_kernel>& entries,
    const Kokkos::Array<double, max_terms_per_kernel>& coefficients,
    const size_t number_of_terms, const bool accumulate) {
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::LtsFaces::sum_couplings",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0}, {sum.extent(0), sum.extent(1), sum.extent(2)}),
      KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t j) {
        double result = accumulate ? sum(f, c, j) : 0.0;
        for (size_t k = 0; k < number_of_terms; ++k) {
          result += coefficients[k] * storage(f, c, j, entries[k]);
        }
        sum(f, c, j) = result;
      });
}
// The step of the substep `time_step_id`, whose next substep is
// `next_time_step_id`
inline double step_of(const TimeStepId& time_step_id,
                      const TimeStepId& next_time_step_id) {
  return next_time_step_id.substep() != 0
             ? std::abs(next_time_step_id.step_size().value())
             : std::abs(next_time_step_id.step_time().value() -
                        time_step_id.step_time().value());
}

// Serializes a view with contiguous data in device memory through the host:
// its extents, then its values
template <typename ViewType>
void pup_view(PUP::er& p, ViewType& view) {
  constexpr size_t rank = ViewType::rank();
  std::array<size_t, rank> extents{};
  for (size_t d = 0; d < rank; ++d) {
    gsl::at(extents, d) = view.extent(d);
  }
  p | extents;
  if (p.isUnpacking()) {
    view = std::apply(
        [](const auto... extent) {
          return ViewType{Kokkos::view_alloc("DG patch LTS faces"), extent...};
        },
        extents);
  }
  ASSERT(view.span_is_contiguous(), "Only contiguous views are serialized");
  const auto host = Kokkos::create_mirror_view(view);
  if (not p.isUnpacking()) {
    Kokkos::deep_copy(host, view);
  }
  PUParray(p, host.data(), host.span());
  if (p.isUnpacking()) {
    Kokkos::deep_copy(view, host);
  }
}
}  // namespace LtsFaces_detail

template <typename PackagedTags, typename CorrectionTags>
LtsFaces<PackagedTags, CorrectionTags>::LtsFaces(
    const Kokkos::DefaultExecutionSpace& exec, const size_t patch,
    const evolution::patches::PatchTable<3>& patch_table,
    const evolution::dg::dg_patch::DgPatchElements& elements,
    const std::vector<size_t>& face_points,
    std::vector<Kokkos::View<const size_t*>> points_of_faces,
    const size_t number_of_buffers, BoundaryTerms boundary_terms)
    : patch_(patch),
      boundary_terms_(std::move(boundary_terms)),
      face_points_(face_points) {
  const size_t region = patch_table.region(patch);
  const auto other_region = [&](const size_t neighbor_patch) {
    return patch_table.region(neighbor_patch) != region;
  };
  const auto& face_directions = elements.face_directions();
  const size_t number_of_directions = face_directions.size();
  const size_t number_of_slots = elements.number_of_elements();
  // The faces with FD and non-conforming neighbors, whose exterior data the
  // patch computes from the neighbors' data every substep
  for (const auto& [slot, face] : elements.nonconforming_and_fd_faces()) {
    for (const auto& neighbor : elements.elements()[slot]
                                    .neighbors()
                                    .at(face_directions[face])
                                    .ids()) {
      if (other_region(patch_table.location(neighbor).patch)) {
        ERROR("The element "
              << elements.elements()[slot].id()
              << " has the FD or non-conforming neighbor " << neighbor
              << " in a patch of another equal-rate region, which "
                 "local time stepping in patches doesn't "
                 "support.");
      }
    }
  }
  const auto& faces = elements.exchanged_faces();
  exchanged_.resize(faces.size(), false);
  slots_.resize(number_of_directions);
  unprojected_slots_.resize(number_of_directions);
  // The groups of the faces of each neighbor patch with another region: the
  // faces in one direction with their data on their points, or those whose
  // data is projected onto mortars of one mesh and size from faces of one
  // mesh (see `Projection`), as their indices among the exchanged faces
  struct GroupKey {
    size_t face = 0;
    bool projected = false;
    Mesh<2> face_mesh{};
    Mesh<2> mortar_mesh{};
    std::array<Spectral::SegmentSize, 2> mortar_size{};
    bool operator==(const GroupKey& rhs) const = default;
  };
  std::map<size_t, std::vector<std::pair<GroupKey, std::vector<size_t>>>>
      neighbor_groups{};
  for (size_t k = 0; k < faces.size(); ++k) {
    const auto& face = faces[k];
    if (face.neighbor_patch == patch or not other_region(face.neighbor_patch)) {
      continue;
    }
    exchanged_[k] = true;
    if (face.number_of_mortars == 1) {
      slots_[face.face].push_back(face.slot);
    }
    GroupKey key{.face = face.face, .projected = face.projected};
    if (face.projected) {
      key.face_mesh = elements.slot_meshes()[face.slot].on_interface(
          face_directions[face.face].dimension());
      key.mortar_mesh = face.mortar_mesh;
      key.mortar_size = face.mortar_size;
    } else {
      unprojected_slots_[face.face].push_back(face.slot);
    }
    auto& groups = neighbor_groups[face.neighbor_patch];
    auto group = std::ranges::find_if(
        groups, [&key](const auto& entry) { return entry.first == key; });
    if (group == groups.end()) {
      group = groups.insert(groups.end(), {key, {}});
    }
    group->second.push_back(k);
  }
  if (neighbor_groups.empty()) {
    return;
  }
  // The exchange writes the data of the faces from the patch's packaged data
  // of each direction, or for faces with mortars from the data on the mortars
  // of their group (numbered after the directions, in the order of the
  // groups), and gathers the neighbors' data into the compact batches of the
  // groups (numbered in the order of the neighbors and their groups), at the
  // index of the face in its group
  std::vector<std::pair<size_t, size_t>> sources(faces.size());
  std::vector<std::pair<size_t, size_t>> destinations(faces.size());
  size_t group_index = 0;
  size_t projected_index = 0;
  for (const auto& [neighbor_patch, groups] : neighbor_groups) {
    Neighbor& neighbor = neighbors_.emplace_back();
    neighbor.patch = neighbor_patch;
    neighbor.first_group = group_index;
    neighbor.is_remote = evolution::patches::is_remote(patch, neighbor_patch);
    for (const auto& [key, group_faces] : groups) {
      const size_t face = key.face;
      std::vector<size_t> slots{};
      for (size_t j = 0; j < group_faces.size(); ++j) {
        const size_t k = group_faces[j];
        slots.push_back(faces[k].slot);
        sources[k] = key.projected
                         ? std::pair{number_of_directions + projected_index, j}
                         : std::pair{face, faces[k].slot};
        destinations[k] = {group_index, j};
      }
      const size_t number_of_faces = slots.size();
      neighbor.faces.push_back(face);
      neighbor.host_slots.push_back(slots);
      neighbor.slots.push_back(LtsFaces_detail::to_device(exec, slots));
      if (key.projected) {
        // The faces of the group have one mesh, at the first of their (padded)
        // points
        const size_t points_of_face = key.face_mesh.number_of_grid_points();
        const size_t points_of_mortar = key.mortar_mesh.number_of_grid_points();
        neighbor.face_points.push_back(points_of_face);
        neighbor.data_points.push_back(points_of_mortar);
        neighbor.points.emplace_back();
        Projection& projection = neighbor.projections.emplace_back().emplace();
        std::tie(projection.to_mortar, projection.from_mortar) =
            evolution::dg::dg_patch::device_mortar_projections(
                key.face_mesh, key.mortar_mesh, key.mortar_size);
        projection.local_on_faces =
            PackagedData{exec, points_of_face, number_of_faces};
        projection.local_on_mortars =
            PackagedData{exec, points_of_mortar, number_of_faces};
        projection.corrections_on_faces =
            Corrections{exec, points_of_face, number_of_faces};
        ++projected_index;
      } else {
        neighbor.face_points.push_back(face_points_[face]);
        neighbor.data_points.push_back(face_points_[face]);
        neighbor.projections.emplace_back();
        if (points_of_faces[face].extent(0) > 0) {
          const auto host_points = Kokkos::create_mirror_view_and_copy(
              Kokkos::HostSpace{}, points_of_faces[face]);
          std::vector<size_t> points{};
          points.reserve(slots.size());
          for (const size_t slot : slots) {
            points.push_back(host_points(slot));
          }
          neighbor.points.push_back(LtsFaces_detail::to_device(exec, points));
        } else {
          neighbor.points.emplace_back();
        }
      }
      neighbor.corrections.emplace_back(exec, neighbor.data_points.back(),
                                        number_of_faces);
      // Zero, so that the padding of faces of patches with several meshes is
      // valid for the filters
      Kokkos::deep_copy(exec, neighbor.corrections.back().view(), 0.0);
      neighbor.sums.emplace_back(exec, neighbor.face_points.back(),
                                 number_of_faces);
      neighbor.couplings.emplace_back(
          Kokkos::view_alloc(exec, "DG patch LTS couplings"),
          neighbor.face_points.back(),
          Variables<CorrectionTags>::number_of_independent_components,
          number_of_faces, 0);
      ++group_index;
    }
  }
  exchange_ = evolution::dg::dg_patch::DeviceFaceExchange{
      exec,
      patch,
      elements,
      Variables<PackagedTags>::number_of_independent_components,
      sources,
      destinations,
      exchanged_,
      "dg_lts",
      number_of_buffers};
  // The remote neighbors get the data of these outboxes in messages
  remote_outboxes_ = evolution::patches::RemoteOutboxes{
      exec,
      patch,
      elements.elements(),
      patch_table,
      [](const std::string& name) { return name.starts_with("dg_lts_"); },
      number_of_buffers};
  remote_outboxes_.check_readers(neighbor_patches());
  for (size_t face = 0; face < number_of_directions; ++face) {
    // Zero, so that the filters read valid values on the other faces
    filtered_.emplace_back(exec, face_points_[face], number_of_slots);
    Kokkos::deep_copy(exec, filtered_.back().view(), 0.0);
    sums_.emplace_back(exec, face_points_[face], number_of_slots);
    ones_.emplace_back(Kokkos::view_alloc(exec, "DG patch LTS faces"),
                       face_points_[face], number_of_slots);
    Kokkos::deep_copy(exec, ones_.back(), 1.0);
  }
  exec.fence("DG patch LTS faces");
}

template <typename PackagedTags, typename CorrectionTags>
size_t LtsFaces<PackagedTags, CorrectionTags>::max_step_quotient() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const text = std::getenv("SPECTRE_LTS_MAX_STEP_QUOTIENT");
  return text == nullptr
             ? 8
             : static_cast<size_t>(std::strtoull(text, nullptr, 10));
}

template <typename PackagedTags, typename CorrectionTags>
size_t LtsFaces<PackagedTags, CorrectionTags>::number_of_buffers(
    const evolution::patches::PatchTable<3>& patch_table) {
  for (size_t patch = 1; patch < patch_table.number_of_patches(); ++patch) {
    if (patch_table.region(patch) != patch_table.region(0)) {
      // A patch writes two substeps per step (predictor-corrector steppers),
      // and a neighbor with steps up to `max_step_quotient` times as large
      // reads them at the end of its step, so the patch can write the
      // substeps of one of the neighbor's steps and a few more before the
      // neighbor reads them. Twice that, so the patch can't overwrite a
      // substep the neighbor still needs.
      return 4 * max_step_quotient() + 4;
    }
  }
  return 2;
}

template <typename PackagedTags, typename CorrectionTags>
std::vector<size_t> LtsFaces<PackagedTags, CorrectionTags>::neighbor_patches()
    const {
  std::vector<size_t> result{};
  result.reserve(neighbors_.size());
  for (const Neighbor& neighbor : neighbors_) {
    result.push_back(neighbor.patch);
  }
  return result;
}

template <typename PackagedTags, typename CorrectionTags>
std::vector<std::pair<size_t, std::vector<size_t>>>
LtsFaces<PackagedTags, CorrectionTags>::groups() const {
  std::vector<std::pair<size_t, std::vector<size_t>>> result{};
  for (const Neighbor& neighbor : neighbors_) {
    for (size_t i = 0; i < neighbor.faces.size(); ++i) {
      result.emplace_back(neighbor.faces[i], neighbor.host_slots[i]);
    }
  }
  return result;
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::write(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<ConstView>& batches) {
  if (empty()) {
    return;
  }
  // The packaged data of each direction, followed by that on the mortars of
  // the groups with mortars (see the constructor)
  std::vector<ConstView> sources(
      batches.begin(),
      batches.begin() + static_cast<std::ptrdiff_t>(face_points_.size()));
  for (Neighbor& neighbor : neighbors_) {
    for (size_t i = 0; i < neighbor.faces.size(); ++i) {
      if (not neighbor.projections[i].has_value()) {
        continue;
      }
      Projection& projection = *neighbor.projections[i];
      evolution::dg::dg_patch::gather_device_elements(
          exec, projection.local_on_faces.view(), batches[neighbor.faces[i]],
          neighbor.slots[i]);
      projection.to_mortar.apply(exec, projection.local_on_mortars.view(),
                                 projection.local_on_faces.view());
      sources.emplace_back(projection.local_on_mortars.view());
    }
  }
  buffer_ = exchange_.write(exec, sources);
  remote_outboxes_.enqueue(exec, buffer_);
}

template <typename PackagedTags, typename CorrectionTags>
std::vector<size_t>
LtsFaces<PackagedTags, CorrectionTags>::device_neighbor_patches() const {
  std::vector<size_t> result{};
  for (const Neighbor& neighbor : neighbors_) {
    if (not neighbor.is_remote) {
      result.push_back(neighbor.patch);
    }
  }
  return result;
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::device_waited() {
  for (Neighbor& neighbor : neighbors_) {
    neighbor.host_data_in_flight.clear();
  }
}

template <typename PackagedTags, typename CorrectionTags>
bool LtsFaces<PackagedTags, CorrectionTags>::receive(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
    const gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
        remote_inbox,
    const LtsTimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id) {
  // The steps of the self start (which goes back to its start) aren't the
  // steps of the evolution
  self_starting_ = ::SelfStart::is_self_starting(time_step_id) or
                   ::SelfStart::is_self_starting(next_time_step_id);
  step_ = LtsFaces_detail::step_of(time_step_id, next_time_step_id);
  bool received_all = true;
  size_t batch = 0;
  for (Neighbor& neighbor : neighbors_) {
    const size_t first_batch = batch;
    batch += neighbor.faces.size();
    // All patches start at the same time
    if (not neighbor.next_remote_id.has_value()) {
      neighbor.next_remote_id = time_step_id;
    }
    while (time_stepper.neighbor_data_required(next_time_step_id,
                                               *neighbor.next_remote_id)) {
      if (not(neighbor.is_remote
                  ? receive_remote(exec, make_not_null(&neighbor), remote_inbox,
                                   first_batch)
                  : receive_local(exec, make_not_null(&neighbor), inbox,
                                  first_batch))) {
        received_all = false;
        break;
      }
    }
  }
  return received_all;
}

template <typename PackagedTags, typename CorrectionTags>
bool LtsFaces<PackagedTags, CorrectionTags>::receive_local(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<Neighbor*> neighbor,
    const gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
    const size_t first_batch) {
  const auto messages = inbox->find(*neighbor->next_remote_id);
  if (messages == inbox->end()) {
    return false;
  }
  const auto notice = std::ranges::find_if(
      messages->second,
      [&neighbor](const evolution::patches::Tags::LtsNotice& entry) {
        return entry.patch == neighbor->patch;
      });
  if (notice == messages->second.end()) {
    return false;
  }
  const size_t slot =
      insert_remote(exec, neighbor, messages->first, notice->next_time_step_id,
                    notice->integration_order);
  for (size_t i = 0; i < neighbor->faces.size(); ++i) {
    exchange_.gather(exec, neighbor->remote[slot][i].view(), first_batch + i,
                     {}, {{neighbor->patch, notice->buffer}}, true);
  }
  neighbor->next_remote_id = notice->next_time_step_id;
  messages->second.erase(notice);
  if (messages->second.empty()) {
    inbox->erase(messages);
  }
  return true;
}

template <typename PackagedTags, typename CorrectionTags>
bool LtsFaces<PackagedTags, CorrectionTags>::receive_remote(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<Neighbor*> neighbor,
    const gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
        remote_inbox,
    const size_t first_batch) {
  const auto messages = remote_inbox->find(*neighbor->next_remote_id);
  if (messages == remote_inbox->end()) {
    return false;
  }
  const auto message = std::ranges::find_if(
      messages->second,
      [&neighbor](const evolution::patches::Tags::LtsRemoteData& entry) {
        return entry.data.writer == neighbor->patch;
      });
  if (message == messages->second.end()) {
    return false;
  }
  const size_t slot =
      insert_remote(exec, neighbor, messages->first, message->next_time_step_id,
                    message->integration_order);
  // The first message has the layout of the data, from which the patch makes
  // its copy of the neighbor's outboxes, as `receive_remote_data()` does
  auto& remote_data = message->data;
  if (remote_data.layout.has_value()) {
    neighbor->remote_copy = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "Copy of remote outboxes for LTS"),
        remote_data.layout->size};
    for (const auto& layout : remote_data.layout->outboxes) {
      evolution::patches::DeviceOutbox outbox{
          .buffers = {{neighbor->remote_copy, neighbor->remote_copy}},
          .faces = {},
          .points = {}};
      for (const auto& face : layout.faces) {
        outbox.faces.emplace(face.key, std::pair{face.offset, face.size});
        if (face.points.has_value()) {
          outbox.points.emplace(face.key, *face.points);
        }
      }
      evolution::patches::set_remote_device_outbox(
          patch_, neighbor->patch, layout.name, std::move(outbox));
    }
  }
  if (neighbor->remote_copy.size() != remote_data.data.size()) {
    ERROR("The patch " << patch_ << " got " << remote_data.data.size()
                       << " values from the remote patch " << neighbor->patch
                       << " instead of " << neighbor->remote_copy.size()
                       << " (the first data after the patch was built has "
                          "the layout)");
  }
  // Kept until the patch's next wait for the device, so that the copy can
  // complete asynchronously
  const auto& host_data =
      neighbor->host_data_in_flight.emplace_back(std::move(remote_data.data));
  Kokkos::deep_copy(
      exec, neighbor->remote_copy,
      Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>{
          host_data.data(), host_data.size()});
  for (size_t i = 0; i < neighbor->faces.size(); ++i) {
    exchange_.gather(exec, neighbor->remote[slot][i].view(), first_batch + i,
                     {}, {{neighbor->patch, 0}}, true);
  }
  neighbor->next_remote_id = message->next_time_step_id;
  messages->second.erase(message);
  if (messages->second.empty()) {
    remote_inbox->erase(messages);
  }
  return true;
}

template <typename PackagedTags, typename CorrectionTags>
size_t LtsFaces<PackagedTags, CorrectionTags>::insert_remote(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<Neighbor*> neighbor, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id, const size_t integration_order) const {
  // The outboxes hold enough substeps only for steps of neighbors up to
  // `max_step_quotient` times as large (see `number_of_buffers()`)
  if (const double neighbor_step =
          LtsFaces_detail::step_of(time_step_id, next_time_step_id);
      not self_starting_ and not ::SelfStart::is_self_starting(time_step_id) and
      not ::SelfStart::is_self_starting(next_time_step_id) and
      std::max(step_, neighbor_step) >
          1.5 * static_cast<double>(max_step_quotient()) *
              std::min(step_, neighbor_step)) {
    ERROR("The patch " << patch_ << " steps by " << step_
                       << " and its neighbor patch " << neighbor->patch
                       << " by " << neighbor_step
                       << ", but local time stepping in patches supports "
                          "steps of neighbors that differ by at most a factor "
                       << max_step_quotient() << ".");
  }
  const size_t slot =
      neighbor->history.insert_remote(time_step_id, integration_order);
  forget_couplings(neighbor, std::nullopt, slot);
  if (slot >= neighbor->remote.size()) {
    auto& batches = neighbor->remote.emplace_back();
    for (size_t i = 0; i < neighbor->faces.size(); ++i) {
      batches.emplace_back(exec, neighbor->data_points[i],
                           neighbor->slots[i].extent(0));
    }
  }
  return slot;
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::record(
    const Kokkos::DefaultExecutionSpace& exec, const TimeStepId& time_step_id,
    const size_t integration_order,
    const std::vector<PackagedData>& packaged_data,
    const std::vector<MagnitudeView>& magnitudes_of_normals) {
  for (Neighbor& neighbor : neighbors_) {
    const size_t slot =
        neighbor.history.insert_local(time_step_id, integration_order);
    forget_couplings(make_not_null(&neighbor), slot, std::nullopt);
    if (slot >= neighbor.local.size()) {
      auto& batches = neighbor.local.emplace_back();
      auto& magnitudes = neighbor.local_magnitudes.emplace_back();
      for (size_t i = 0; i < neighbor.faces.size(); ++i) {
        batches.emplace_back(exec, neighbor.data_points[i],
                             neighbor.slots[i].extent(0));
        magnitudes.emplace_back(Kokkos::view_alloc(exec, "DG patch LTS faces"),
                                neighbor.face_points[i],
                                neighbor.slots[i].extent(0));
      }
    }
    for (size_t i = 0; i < neighbor.faces.size(); ++i) {
      const size_t face = neighbor.faces[i];
      if (neighbor.projections[i].has_value()) {
        // On the mortars, as `write()` projected it
        Projection& projection = *neighbor.projections[i];
        evolution::dg::dg_patch::gather_device_elements(
            exec, projection.local_on_faces.view(), packaged_data[face].view(),
            neighbor.slots[i]);
        projection.to_mortar.apply(exec, neighbor.local[slot][i].view(),
                                   projection.local_on_faces.view());
      } else {
        evolution::dg::dg_patch::gather_device_elements(
            exec, neighbor.local[slot][i].view(), packaged_data[face].view(),
            neighbor.slots[i]);
      }
      LtsFaces_detail::gather_magnitudes(
          exec, neighbor.local_magnitudes[slot][i], magnitudes_of_normals[face],
          neighbor.slots[i]);
    }
  }
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::forget_couplings(
    const gsl::not_null<Neighbor*> neighbor,
    const std::optional<size_t> local_slot,
    const std::optional<size_t> remote_slot) {
  for (auto it = neighbor->coupling_entries.begin();
       it != neighbor->coupling_entries.end();) {
    if (it->first.first == local_slot or it->first.second == remote_slot) {
      neighbor->free_entries.push_back(it->second);
      it = neighbor->coupling_entries.erase(it);
    } else {
      ++it;
    }
  }
}

template <typename PackagedTags, typename CorrectionTags>
size_t LtsFaces<PackagedTags, CorrectionTags>::coupling(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<Neighbor*> neighbor, const size_t local_slot,
    const size_t remote_slot, const Filter* const filter) {
  const std::pair key{local_slot, remote_slot};
  if (const auto found = neighbor->coupling_entries.find(key);
      found != neighbor->coupling_entries.end()) {
    return found->second;
  }
  size_t entry = neighbor->number_of_entries;
  if (neighbor->free_entries.empty()) {
    ++neighbor->number_of_entries;
  } else {
    entry = neighbor->free_entries.back();
    neighbor->free_entries.pop_back();
  }
  neighbor->coupling_entries.emplace(key, entry);
  for (size_t i = 0; i < neighbor->faces.size(); ++i) {
    const size_t face = neighbor->faces[i];
    auto& storage = neighbor->couplings[i];
    if (entry >= storage.extent(3)) {
      // In steps of a quarter, since the couplings of the faces between
      // regions with very different steps take much device memory
      Kokkos::resize(
          Kokkos::view_alloc(exec), storage, storage.extent(0),
          storage.extent(1), storage.extent(2),
          storage.extent(3) + std::max(size_t{8}, storage.extent(3) / 4));
    }
    // The boundary corrections of the pair's faces (on their mortars, then
    // projected onto the faces), filtered as `compute_correction_coupling`
    // does on the host (on all faces of the direction, which the filters act
    // on)
    boundary_terms_(exec, make_not_null(&neighbor->corrections[i]),
                    neighbor->local[local_slot][i],
                    neighbor->remote[remote_slot][i], neighbor->points[i]);
    const Corrections& corrections =
        neighbor->projections[i].has_value()
            ? neighbor->projections[i]->corrections_on_faces
            : neighbor->corrections[i];
    if (neighbor->projections[i].has_value()) {
      neighbor->projections[i]->from_mortar.apply(
          exec, corrections.view(), neighbor->corrections[i].view());
    }
    if (filter != nullptr) {
      evolution::dg::dg_patch::scatter_device_elements(
          exec, filtered_[face].view(), corrections.view(), neighbor->slots[i]);
      (*filter)(face, filtered_[face].view(), neighbor->first_group + i);
      evolution::dg::dg_patch::gather_device_elements(
          exec, corrections.view(), filtered_[face].view(), neighbor->slots[i]);
    }
    // Times the magnitude of the normal of the local data, which the lift
    // would multiply by
    LtsFaces_detail::store_coupling(exec, storage, entry, corrections.view(),
                                    neighbor->local_magnitudes[local_slot][i],
                                    neighbor->points[i]);
  }
  return entry;
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::add_boundary_delta(
    const Kokkos::DefaultExecutionSpace& exec,
    const LtsTimeStepper& time_stepper, const TimeDelta& time_step,
    const Filter& filter, const Lift& lift) {
  for (Neighbor& neighbor : neighbors_) {
    add_terms(exec, make_not_null(&neighbor),
              neighbor.history.boundary_delta(time_stepper, time_step), &filter,
              lift);
  }
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::add_dense_output(
    const Kokkos::DefaultExecutionSpace& exec,
    const LtsTimeStepper& time_stepper, const double time, const Lift& lift) {
  for (Neighbor& neighbor : neighbors_) {
    add_terms(exec, make_not_null(&neighbor),
              neighbor.history.dense_output(time_stepper, time), nullptr, lift);
  }
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::clean(
    const LtsTimeStepper& time_stepper) {
  for (Neighbor& neighbor : neighbors_) {
    neighbor.history.clean(time_stepper);
  }
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::Neighbor::pup(PUP::er& p) {
  p | patch;
  p | faces;
  p | host_slots;
  p | history;
  p | local;
  size_t number_of_slots = local_magnitudes.size();
  p | number_of_slots;
  if (p.isUnpacking()) {
    local_magnitudes.resize(number_of_slots);
  }
  for (auto& magnitudes : local_magnitudes) {
    size_t number_of_faces = magnitudes.size();
    p | number_of_faces;
    if (p.isUnpacking()) {
      magnitudes.resize(number_of_faces);
    }
    for (auto& magnitude : magnitudes) {
      LtsFaces_detail::pup_view(p, magnitude);
    }
  }
  p | remote;
  size_t number_of_couplings = couplings.size();
  p | number_of_couplings;
  if (p.isUnpacking()) {
    couplings.resize(number_of_couplings);
  }
  for (auto& storage : couplings) {
    LtsFaces_detail::pup_view(p, storage);
  }
  p | coupling_entries;
  p | free_entries;
  p | number_of_entries;
  p | next_remote_id;
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::pup(PUP::er& p) {
  // Only the histories (see `restore()`)
  p | neighbors_;
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::restore(LtsFaces checkpointed) {
  if (checkpointed.neighbors_.size() != neighbors_.size()) {
    ERROR("The patch " << patch_ << " has faces with " << neighbors_.size()
                       << " neighbor patches of other equal-rate regions, but "
                          "the checkpoint has "
                       << checkpointed.neighbors_.size());
  }
  for (size_t n = 0; n < neighbors_.size(); ++n) {
    Neighbor& neighbor = neighbors_[n];
    Neighbor& saved = checkpointed.neighbors_[n];
    if (saved.patch != neighbor.patch or saved.faces != neighbor.faces or
        saved.host_slots != neighbor.host_slots) {
      ERROR("The faces of the patch "
            << patch_ << " with the neighbor patch " << neighbor.patch
            << " aren't those of the checkpoint (neighbor patch " << saved.patch
            << ")");
    }
    neighbor.history = std::move(saved.history);
    neighbor.local = std::move(saved.local);
    neighbor.local_magnitudes = std::move(saved.local_magnitudes);
    neighbor.remote = std::move(saved.remote);
    neighbor.couplings = std::move(saved.couplings);
    neighbor.coupling_entries = std::move(saved.coupling_entries);
    neighbor.free_entries = std::move(saved.free_entries);
    neighbor.number_of_entries = saved.number_of_entries;
    neighbor.next_remote_id = std::move(saved.next_remote_id);
  }
}

template <typename PackagedTags, typename CorrectionTags>
void LtsFaces<PackagedTags, CorrectionTags>::add_terms(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<Neighbor*> neighbor,
    const std::vector<TimeSteppers::BoundarySlotTerm>& terms,
    const Filter* const filter, const Lift& lift) {
  if (terms.empty()) {
    return;
  }
  std::vector<size_t> entries{};
  entries.reserve(terms.size());
  for (const auto& term : terms) {
    entries.push_back(
        coupling(exec, neighbor, term.local_slot, term.remote_slot, filter));
  }
  for (size_t i = 0; i < neighbor->faces.size(); ++i) {
    const size_t face = neighbor->faces[i];
    const auto sum = neighbor->sums[i].view();
    // The weighted sum of the couplings, in kernels of at most
    // `max_terms_per_kernel` terms
    for (size_t first = 0; first < terms.size();
         first += LtsFaces_detail::max_terms_per_kernel) {
      const size_t count =
          std::min(LtsFaces_detail::max_terms_per_kernel, terms.size() - first);
      Kokkos::Array<size_t, LtsFaces_detail::max_terms_per_kernel>
          term_entries{};
      Kokkos::Array<double, LtsFaces_detail::max_terms_per_kernel>
          coefficients{};
      for (size_t k = 0; k < count; ++k) {
        term_entries[k] = entries[first + k];
        coefficients[k] = terms[first + k].coefficient;
      }
      LtsFaces_detail::sum_couplings(exec, sum, neighbor->couplings[i],
                                     term_entries, coefficients, count,
                                     first > 0);
    }
    // Lifted on the faces of the direction, zero but for these
    Kokkos::deep_copy(exec, sums_[face].view(), 0.0);
    evolution::dg::dg_patch::scatter_device_elements(exec, sums_[face].view(),
                                                     sum, neighbor->slots[i]);
    lift(face, sums_[face].view(), ones_[face]);
  }
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
