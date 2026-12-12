// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/BoundaryData.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Gsl.hpp"

namespace evolution::patches::Tags {
/*!
 * \brief An inbox of a patch for data sent to its elements, keyed by
 * `TemporalId`.
 *
 * \details The data is the same as an element receives, with the
 * `DirectionalId` of the sender (the direction from the receiver to the sender
 * in the receiver's frame). Since a patch receives data for all its elements,
 * the data also holds the `ElementId` of the receiving element.
 *
 * Every message triggers the patch's algorithm, which checks whether all data
 * has arrived.
 */
template <size_t Dim, typename TemporalId, typename Data>
struct ElementsInbox {
  using temporal_id = TemporalId;
  using stored_type = Data;
  /// The receiving element, the sender and the data
  using message_type =
      std::tuple<ElementId<Dim>, DirectionalId<Dim>, stored_type>;
  /// The messages of a temporal id. A `std::vector`, so that Charm++
  /// registers `message_type` as the type of the data that is sent.
  using messages_type = std::vector<message_type>;
  using type = std::map<temporal_id, messages_type>;

  static bool insert_into_inbox(const gsl::not_null<type*> inbox,
                                const temporal_id& temporal_id_of_data,
                                message_type&& data) {
    (*inbox)[temporal_id_of_data].push_back(std::move(data));
    return true;
  }

  static std::string output_inbox(const type& inbox,
                                  const size_t padding_size) {
    std::stringstream ss{};
    const std::string pad(padding_size, ' ');
    ss << pad << "PatchElementsInbox:\n";
    for (const auto& [temporal_id_of_data, messages] : inbox) {
      ss << pad << " Temporal id: " << temporal_id_of_data << "\n";
      for (const auto& [receiver, sender, data] : messages) {
        ss << pad << "  Receiver: " << receiver << ", sender: " << sender
           << "\n";
      }
    }
    return ss.str();
  }
};

/// The inbox of a patch for the boundary data that the elements of other
/// patches send to its elements, as
/// `evolution::dg::Tags::BoundaryCorrectionAndGhostCellsInbox` for an element.
template <size_t Dim>
struct BoundaryDataInbox
    : ElementsInbox<Dim, TimeStepId, evolution::dg::BoundaryData<Dim>> {};

/*!
 * \brief The inbox of a patch for the notices of other patches in its process
 * that they wrote the data of their faces with the patch's elements to device
 * memory, keyed by `TimeStepId`.
 *
 * \details Remote patches (e.g. in other processes) send the data instead
 * (`RemoteDataInbox`).
 *
 * \details Each notice is the sending patch and the buffer it wrote (see
 * `Patch::device_neighbor_patches()` and `Patch::device_data_buffer()`). One
 * notice replaces the boundary data messages of all faces between the two
 * patches.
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
