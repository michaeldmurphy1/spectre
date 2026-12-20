// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/LtsFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <map>
#include <optional>
#include <string>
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
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/BoundarySlotHistory.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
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
void gather_magnitudes(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double**>& magnitudes,
    const Kokkos::View<const double**, Kokkos::LayoutStride>& full,
    const Kokkos::View<const size_t*>& slots) {
  Kokkos::parallel_for(
      "grmhd::GhValenciaDivClean::dg_patch::LtsFaces::gather_magnitudes",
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
      "grmhd::GhValenciaDivClean::dg_patch::LtsFaces::store_coupling",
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
      "grmhd::GhValenciaDivClean::dg_patch::LtsFaces::sum_couplings",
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
}  // namespace

LtsFaces::LtsFaces(
    const Kokkos::DefaultExecutionSpace& exec, const size_t patch,
    const evolution::patches::PatchTable<3>& patch_table,
    const evolution::dg::dg_patch::DgPatchElements& elements,
    const std::vector<std::pair<size_t, size_t>>& exchange_batches,
    const std::vector<size_t>& face_points,
    std::vector<Kokkos::View<const size_t*>> points_of_faces,
    const size_t number_of_buffers)
    : face_points_(face_points) {
  const size_t step_ratio = patch_table.step_ratio(patch);
  const auto other_ratio = [&](const size_t neighbor_patch) {
    return patch_table.step_ratio(neighbor_patch) != step_ratio;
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
      if (other_ratio(patch_table.location(neighbor).patch)) {
        ERROR("The element " << elements.elements()[slot].id()
                             << " has the FD or non-conforming neighbor "
                             << neighbor
                             << " in a patch of another step ratio, which "
                                "local time stepping in patches doesn't "
                                "support.");
      }
    }
  }
  const auto& faces = elements.exchanged_faces();
  exchanged_.resize(faces.size(), false);
  slots_.resize(number_of_directions);
  // For each neighbor patch with another ratio, the slots of the elements
  // whose faces in each direction are faces with it
  std::map<size_t, std::vector<std::vector<size_t>>> neighbor_slots{};
  for (size_t k = 0; k < faces.size(); ++k) {
    const auto& face = faces[k];
    if (face.neighbor_patch == patch or not other_ratio(face.neighbor_patch)) {
      continue;
    }
    const auto& element_id = elements.elements()[face.slot].id();
    if (face.projected or face.number_of_mortars != 1 or
        face.neighbor_has_mortars) {
      ERROR("The face of the element "
            << element_id << " in the direction " << face_directions[face.face]
            << " has its neighbor in a patch of another step ratio and isn't "
               "conforming with the same mesh on both sides, which local "
               "time stepping in patches doesn't support.");
    }
    if (evolution::patches::is_remote(patch, face.neighbor_patch)) {
      ERROR("The neighbor patch " << face.neighbor_patch << " of the patch "
                                  << patch
                                  << " has another step ratio and is remote "
                                     "(in another process), which local "
                                     "time stepping in patches doesn't "
                                     "support yet.");
    }
    exchanged_[k] = true;
    slots_[face.face].push_back(face.slot);
    auto& slots = neighbor_slots[face.neighbor_patch];
    slots.resize(number_of_directions);
    slots[face.face].push_back(face.slot);
  }
  if (neighbor_slots.empty()) {
    return;
  }
  // The exchange gathers the neighbors' data into the compact batches of
  // each neighbor and direction (numbered in that order), at the index of
  // the face among them
  std::vector<std::pair<size_t, size_t>> destinations = exchange_batches;
  size_t batch = 0;
  for (const auto& [neighbor_patch, slots] : neighbor_slots) {
    Neighbor& neighbor = neighbors_.emplace_back();
    neighbor.patch = neighbor_patch;
    neighbor.step_ratio = patch_table.step_ratio(neighbor_patch);
    for (size_t face = 0; face < number_of_directions; ++face) {
      if (slots[face].empty()) {
        continue;
      }
      for (size_t k = 0; k < faces.size(); ++k) {
        if (exchanged_[k] and faces[k].neighbor_patch == neighbor_patch and
            faces[k].face == face) {
          const auto j = static_cast<size_t>(
              std::distance(slots[face].begin(),
                            std::ranges::find(slots[face], faces[k].slot)));
          destinations[k] = {batch, j};
        }
      }
      ++batch;
      neighbor.faces.push_back(face);
      neighbor.slots.push_back(to_device(exec, slots[face]));
      if (points_of_faces[face].extent(0) > 0) {
        const auto host_points = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, points_of_faces[face]);
        std::vector<size_t> points{};
        for (const size_t slot : slots[face]) {
          points.push_back(host_points(slot));
        }
        neighbor.points.push_back(to_device(exec, points));
      } else {
        neighbor.points.emplace_back();
      }
      neighbor.corrections.emplace_back(exec, face_points_[face],
                                        slots[face].size());
      // Zero, so that the padding of faces of patches with several meshes is
      // valid for the filters
      Kokkos::deep_copy(exec, neighbor.corrections.back().view(), 0.0);
      neighbor.sums.emplace_back(exec, face_points_[face], slots[face].size());
      neighbor.couplings.emplace_back(
          Kokkos::view_alloc(exec, "DG patch LTS couplings"),
          face_points_[face],
          Variables<subcell::evolved_tags_on_device>::
              number_of_independent_components,
          slots[face].size(), 0);
    }
  }
  exchange_ = evolution::dg::dg_patch::DeviceFaceExchange{
      exec,
      patch,
      elements,
      Variables<packaged_data_tags>::number_of_independent_components,
      exchange_batches,
      destinations,
      exchanged_,
      "dg_lts",
      number_of_buffers};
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
size_t LtsFaces::number_of_buffers(
    const evolution::patches::PatchTable<3>& patch_table) {
  size_t smallest = 0;
  size_t largest = 0;
  for (size_t patch = 0; patch < patch_table.number_of_patches(); ++patch) {
    const size_t ratio = patch_table.step_ratio(patch);
    smallest = patch == 0 ? ratio : std::min(smallest, ratio);
    largest = std::max(largest, ratio);
  }
  // A patch writes two substeps per step (predictor-corrector steppers), and
  // a neighbor with steps `largest / smallest` times as large reads them at
  // the end of its step, so the patch can write the substeps of one of the
  // neighbor's steps and a few more before the neighbor reads them. Twice
  // that, so the patch can't overwrite a substep the neighbor still needs.
  return largest == smallest ? 2 : 4 * (largest / smallest) + 4;
}

std::vector<size_t> LtsFaces::neighbor_patches() const {
  std::vector<size_t> result{};
  result.reserve(neighbors_.size());
  for (const Neighbor& neighbor : neighbors_) {
    result.push_back(neighbor.patch);
  }
  return result;
}

void LtsFaces::write(const Kokkos::DefaultExecutionSpace& exec,
                     const std::vector<ConstView>& batches) {
  if (empty()) {
    return;
  }
  buffer_ = exchange_.write(exec, batches);
}

bool LtsFaces::receive(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
    const LtsTimeStepper& time_stepper, const TimeStepId& time_step_id,
    const TimeStepId& next_time_step_id) {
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
      const auto messages = inbox->find(*neighbor.next_remote_id);
      if (messages == inbox->end()) {
        received_all = false;
        break;
      }
      const auto notice = std::ranges::find_if(
          messages->second,
          [&neighbor](const evolution::patches::Tags::LtsNotice& entry) {
            return entry.patch == neighbor.patch;
          });
      if (notice == messages->second.end()) {
        received_all = false;
        break;
      }
      const size_t slot = neighbor.history.insert_remote(
          messages->first, notice->integration_order);
      forget_couplings(make_not_null(&neighbor), std::nullopt, slot);
      if (slot >= neighbor.remote.size()) {
        auto& batches = neighbor.remote.emplace_back();
        for (size_t i = 0; i < neighbor.faces.size(); ++i) {
          batches.emplace_back(exec, face_points_[neighbor.faces[i]],
                               neighbor.slots[i].extent(0));
        }
      }
      for (size_t i = 0; i < neighbor.faces.size(); ++i) {
        exchange_.gather(exec, neighbor.remote[slot][i].view(), first_batch + i,
                         {}, {{neighbor.patch, notice->buffer}}, true);
      }
      neighbor.next_remote_id = notice->next_time_step_id;
      messages->second.erase(notice);
      if (messages->second.empty()) {
        inbox->erase(messages);
      }
    }
  }
  return received_all;
}

void LtsFaces::record(const Kokkos::DefaultExecutionSpace& exec,
                      const TimeStepId& time_step_id,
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
        batches.emplace_back(exec, face_points_[neighbor.faces[i]],
                             neighbor.slots[i].extent(0));
        magnitudes.emplace_back(Kokkos::view_alloc(exec, "DG patch LTS faces"),
                                face_points_[neighbor.faces[i]],
                                neighbor.slots[i].extent(0));
      }
    }
    for (size_t i = 0; i < neighbor.faces.size(); ++i) {
      const size_t face = neighbor.faces[i];
      evolution::dg::dg_patch::gather_device_elements(
          exec, neighbor.local[slot][i].view(), packaged_data[face].view(),
          neighbor.slots[i]);
      gather_magnitudes(exec, neighbor.local_magnitudes[slot][i],
                        magnitudes_of_normals[face], neighbor.slots[i]);
    }
  }
}

void LtsFaces::forget_couplings(const gsl::not_null<Neighbor*> neighbor,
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

size_t LtsFaces::coupling(const Kokkos::DefaultExecutionSpace& exec,
                          const gsl::not_null<Neighbor*> neighbor,
                          const size_t local_slot, const size_t remote_slot,
                          const Filter* const filter) {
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
      Kokkos::resize(Kokkos::view_alloc(exec), storage, storage.extent(0),
                     storage.extent(1), storage.extent(2),
                     std::max(size_t{8}, 2 * storage.extent(3)));
    }
    // The boundary corrections of the pair's faces, filtered as
    // `compute_correction_coupling` does on the host (on all faces of the
    // direction, which the filters act on)
    boundary_terms_on_device(exec, make_not_null(&neighbor->corrections[i]),
                             neighbor->local[local_slot][i],
                             neighbor->remote[remote_slot][i], {},
                             neighbor->points[i]);
    if (filter != nullptr) {
      evolution::dg::dg_patch::scatter_device_elements(
          exec, filtered_[face].view(), neighbor->corrections[i].view(),
          neighbor->slots[i]);
      (*filter)(face, filtered_[face].view());
      evolution::dg::dg_patch::gather_device_elements(
          exec, neighbor->corrections[i].view(), filtered_[face].view(),
          neighbor->slots[i]);
    }
    // Times the magnitude of the normal of the local data, which the lift
    // would multiply by
    store_coupling(exec, storage, entry, neighbor->corrections[i].view(),
                   neighbor->local_magnitudes[local_slot][i],
                   neighbor->points[i]);
  }
  return entry;
}

void LtsFaces::add_boundary_delta(const Kokkos::DefaultExecutionSpace& exec,
                                  const LtsTimeStepper& time_stepper,
                                  const TimeDelta& time_step,
                                  const Filter& filter, const Lift& lift) {
  for (Neighbor& neighbor : neighbors_) {
    add_terms(exec, make_not_null(&neighbor),
              neighbor.history.boundary_delta(time_stepper, time_step), &filter,
              lift);
  }
}

void LtsFaces::add_dense_output(const Kokkos::DefaultExecutionSpace& exec,
                                const LtsTimeStepper& time_stepper,
                                const double time, const Lift& lift) {
  for (Neighbor& neighbor : neighbors_) {
    add_terms(exec, make_not_null(&neighbor),
              neighbor.history.dense_output(time_stepper, time), nullptr, lift);
  }
}

void LtsFaces::clean(const LtsTimeStepper& time_stepper) {
  for (Neighbor& neighbor : neighbors_) {
    neighbor.history.clean(time_stepper);
  }
}

void LtsFaces::add_terms(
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
         first += max_terms_per_kernel) {
      const size_t count = std::min(max_terms_per_kernel, terms.size() - first);
      Kokkos::Array<size_t, max_terms_per_kernel> term_entries{};
      Kokkos::Array<double, max_terms_per_kernel> coefficients{};
      for (size_t k = 0; k < count; ++k) {
        term_entries[k] = entries[first + k];
        coefficients[k] = terms[first + k].coefficient;
      }
      sum_couplings(exec, sum, neighbor->couplings[i], term_entries,
                    coefficients, count, first > 0);
    }
    // Lifted on the faces of the direction, zero but for these
    Kokkos::deep_copy(exec, sums_[face].view(), 0.0);
    evolution::dg::dg_patch::scatter_device_elements(exec, sums_[face].view(),
                                                     sum, neighbor->slots[i]);
    lift(face, sums_[face].view(), ones_[face]);
  }
}
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
