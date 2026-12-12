// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <map>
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
