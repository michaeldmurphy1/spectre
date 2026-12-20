// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <map>
#include <pup.h>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Gsl.hpp"

namespace evolution::patches::Tags {
/*!
 * \brief The inbox of a patch for the notices of other patches in its process
 * that they wrote the data of their faces with the patch's elements to device
 * memory, keyed by `TimeStepId`.
 *
 * \details Each notice is the sending patch and the buffer it wrote (see
 * `Patch::device_neighbor_patches()` and `Patch::device_data_buffer()`).
 * Remote patches (e.g. in other processes) send the data instead
 * (`RemoteDataInbox`).
 */
struct DeviceDataInbox {
  using temporal_id = TimeStepId;
  /// The sending patch and its buffer
  using stored_type = std::pair<size_t, size_t>;
  using messages_type = std::vector<stored_type>;
  using type = std::map<temporal_id, messages_type>;

  static bool insert_into_inbox(const gsl::not_null<type*> inbox,
                                const temporal_id& temporal_id_of_data,
                                stored_type&& data) {
    (*inbox)[temporal_id_of_data].push_back(data);
    return true;
  }

  static std::string output_inbox(const type& inbox,
                                  const size_t padding_size) {
    std::stringstream ss{};
    const std::string pad(padding_size, ' ');
    ss << pad << "DeviceDataInbox:\n";
    for (const auto& [temporal_id_of_data, messages] : inbox) {
      ss << pad << " Temporal id: " << temporal_id_of_data << "\n";
      for (const auto& [patch, buffer] : messages) {
        ss << pad << "  Patch: " << patch << ", buffer: " << buffer << "\n";
      }
    }
    return ss.str();
  }
};

/// A notice of a patch to a neighbor patch with another step size (local time
/// stepping) that it wrote the data of their faces for its substep: the
/// sending patch, the index of the data in the ring of its outboxes (see
/// `evolution::dg::dg_patch::DeviceFaceExchange`), the integration order of
/// its step, and the `TimeStepId` of its next substep, until which the data
/// is valid (as `evolution::dg::BoundaryData::validity_range`)
struct LtsNotice {
  size_t patch = 0;
  size_t buffer = 0;
  size_t integration_order = 0;
  TimeStepId next_time_step_id{};

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) {
    p | patch;
    p | buffer;
    p | integration_order;
    p | next_time_step_id;
  }
};

/*!
 * \brief The inbox of a patch for the `LtsNotice`s of neighbor patches with
 * other step sizes in its process, keyed by the `TimeStepId` of the sender.
 *
 * \details With local time stepping, a patch needs the data of such a
 * neighbor not at its own substeps but when the time stepper requires it (see
 * `LtsTimeStepper::neighbor_data_required`), so the notices stay in the inbox
 * until the patch reads them.
 */
struct LtsDataInbox {
  using temporal_id = TimeStepId;
  using stored_type = LtsNotice;
  using messages_type = std::vector<stored_type>;
  using type = std::map<temporal_id, messages_type>;

  static bool insert_into_inbox(const gsl::not_null<type*> inbox,
                                const temporal_id& temporal_id_of_data,
                                stored_type&& data) {
    (*inbox)[temporal_id_of_data].push_back(data);
    return true;
  }

  static std::string output_inbox(const type& inbox,
                                  const size_t padding_size) {
    std::stringstream ss{};
    const std::string pad(padding_size, ' ');
    ss << pad << "LtsDataInbox:\n";
    for (const auto& [temporal_id_of_data, messages] : inbox) {
      ss << pad << " Temporal id: " << temporal_id_of_data << "\n";
      for (const auto& notice : messages) {
        ss << pad << "  Patch: " << notice.patch
           << ", buffer: " << notice.buffer
           << ", order: " << notice.integration_order << "\n";
      }
    }
    return ss.str();
  }
};

/// The data of a remote neighbor patch with another step size (local time
/// stepping) for its substep (as the `LtsNotice` of a patch in the process):
/// the data of the faces (see `RemoteOutboxes`), the integration order of its
/// step and the `TimeStepId` of its next substep
struct LtsRemoteData {
  RemoteData data{};
  size_t integration_order = 0;
  TimeStepId next_time_step_id{};

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) {
    p | data;
    p | integration_order;
    p | next_time_step_id;
  }
};

/// The inbox of a patch for the `LtsRemoteData` of remote neighbor patches with
/// other step sizes, keyed by the `TimeStepId` of the sender (see
/// `LtsDataInbox`)
struct LtsRemoteDataInbox {
  using temporal_id = TimeStepId;
  using stored_type = LtsRemoteData;
  using messages_type = std::vector<stored_type>;
  using type = std::map<temporal_id, messages_type>;

  static bool insert_into_inbox(const gsl::not_null<type*> inbox,
                                const temporal_id& temporal_id_of_data,
                                stored_type&& data) {
    (*inbox)[temporal_id_of_data].push_back(std::move(data));
    return true;
  }

  static std::string output_inbox(const type& inbox,
                                  const size_t padding_size) {
    std::stringstream ss{};
    const std::string pad(padding_size, ' ');
    ss << pad << "LtsRemoteDataInbox:\n";
    for (const auto& [temporal_id_of_data, messages] : inbox) {
      ss << pad << " Temporal id: " << temporal_id_of_data << "\n";
      for (const auto& message : messages) {
        ss << pad << "  Patch: " << message.data.writer
           << ", values: " << message.data.data.size() << "\n";
      }
    }
    return ss.str();
  }
};

/*!
 * \brief The inbox of a patch for the data of the outboxes of remote patches
 * (e.g. in other processes) that it reads, keyed by `TimeStepId` (see
 * `evolution::patches::RemoteOutboxes`).
 *
 * \details The data of a remote patch replaces the notice
 * (`DeviceDataInbox`) of a patch of the process.
 */
struct RemoteDataInbox {
  using temporal_id = TimeStepId;
  using stored_type = RemoteData;
  using messages_type = std::vector<stored_type>;
  using type = std::map<temporal_id, messages_type>;

  static bool insert_into_inbox(const gsl::not_null<type*> inbox,
                                const temporal_id& temporal_id_of_data,
                                stored_type&& data) {
    (*inbox)[temporal_id_of_data].push_back(std::move(data));
    return true;
  }

  static std::string output_inbox(const type& inbox,
                                  const size_t padding_size) {
    std::stringstream ss{};
    const std::string pad(padding_size, ' ');
    ss << pad << "RemoteDataInbox:\n";
    for (const auto& [temporal_id_of_data, messages] : inbox) {
      ss << pad << " Temporal id: " << temporal_id_of_data << "\n";
      for (const auto& data : messages) {
        ss << pad << "  Patch: " << data.writer
           << ", values: " << data.data.size() << "\n";
      }
    }
    return ss.str();
  }
};
}  // namespace evolution::patches::Tags
