// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <pup.h>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "Evolution/Patches/PatchElementsKokkos.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Time/StepperErrorEstimate.hpp"
#include "Time/StepperErrorTolerances.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::patches {
/*!
 * \brief A patch of any of the `Patches` (e.g. an FD patch or a DG patch of a
 * system), so that one array of patches (see `PatchElementArray`) holds patches
 * of different methods.
 *
 * \details The patch of each array element is constructed with the method of
 * its patch in the patch table (see `PatchTable::method()`), by the system's
 * actions that set up patches, which use `variant()`. The generic actions of
 * patches (see `evolution::patches::Actions`) call the patch's operations
 * through this class, which forwards them to the patch it holds. So all
 * `Patches` have the same state (`state_tags`), the same host variables of
 * the elements for events (`ElementVariables`), and the same sources of
 * observables on the device (`device_observable_sources`), and their
 * operations take the same arguments.
 *
 * The patch's `with_element_box()` calls a function with the DataBox of an
 * element, whose type depends on the patch it holds, so the function must be
 * callable with the DataBoxes of all `Patches`.
 *
 * The patches are rebuilt after a restart from a checkpoint, and take over
 * the state that the serialized patches kept (see `restore()`).
 */
template <typename... Patches>
class PatchVariant {
  using FirstPatch = tmpl::front<tmpl::list<Patches...>>;

 public:
  using state_tags = typename FirstPatch::state_tags;
  using ElementVariables = typename FirstPatch::ElementVariables;
  using device_observable_sources =
      typename FirstPatch::device_observable_sources;

  static_assert((... and
                 std::is_same_v<typename Patches::state_tags, state_tags>),
                "All patches must have the same state.");
  static_assert(
      (... and
       std::is_same_v<typename Patches::ElementVariables, ElementVariables>),
      "All patches must give their elements the same variables.");
  static_assert((... and
                 std::is_same_v<typename Patches::device_observable_sources,
                                device_observable_sources>),
                "All patches must have the same sources of observables.");

  PatchVariant() = default;
  PatchVariant(const PatchVariant&) = delete;
  PatchVariant& operator=(const PatchVariant&) = delete;
  PatchVariant(PatchVariant&&) = default;
  PatchVariant& operator=(PatchVariant&&) = default;
  ~PatchVariant() = default;

  template <typename Patch>
    requires(... or std::is_same_v<Patch, Patches>)
  explicit PatchVariant(Patch patch) : patch_(std::move(patch)) {}

  /// @{
  /// The patch
  const std::variant<Patches...>& variant() const { return patch_; }
  std::variant<Patches...>& variant() { return patch_; }
  /// @}

  /// The elements of the patch
  const PatchElements& patch_elements() const {
    return std::visit(
        [](const auto& patch) -> const PatchElements& {
          return patch.patch_elements();
        },
        patch_);
  }

  /// @{
  /// Forwarded to the patch
  template <typename... Args>
  decltype(auto) prepare_send(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.prepare_send(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) received_all(Args&&... args) const {
    return visit([&](const auto& patch) -> decltype(auto) {
      return patch.received_all(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) receive(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.receive(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) compute_time_derivative(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.compute_time_derivative(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) update_variables(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.update_variables(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) fix_variables(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.fix_variables(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) check_last_step(Args&&... args) const {
    return visit([&](const auto& patch) -> decltype(auto) {
      return patch.check_last_step(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) initial_history(Args&&... args) const {
    return visit([&](const auto& patch) -> decltype(auto) {
      return patch.initial_history(std::forward<Args>(args)...);
    });
  }
  const std::vector<size_t>& device_neighbor_patches() const {
    return visit([](const auto& patch) -> const std::vector<size_t>& {
      return patch.device_neighbor_patches();
    });
  }
  size_t device_data_buffer() const {
    return visit([](const auto& patch) { return patch.device_data_buffer(); });
  }
  decltype(auto) remote_data() {
    return visit(
        [](auto& patch) -> decltype(auto) { return patch.remote_data(); });
  }
  /// With local time stepping, the neighbor patches of other equal-rate
  /// regions than the patch's (none for patches without
  /// `lts_neighbor_patches()`)
  std::vector<size_t> lts_neighbor_patches() const {
    return visit([](const auto& patch) -> std::vector<size_t> {
      if constexpr (requires { patch.lts_neighbor_patches(); }) {
        return patch.lts_neighbor_patches();
      } else {
        return {};
      }
    });
  }
  std::vector<std::pair<size_t, RemoteData>> lts_remote_data() {
    return visit([](auto& patch) -> std::vector<std::pair<size_t, RemoteData>> {
      if constexpr (requires { patch.lts_remote_data(); }) {
        return patch.lts_remote_data();
      } else {
        return {};
      }
    });
  }
  size_t lts_buffer() const {
    return visit([](const auto& patch) -> size_t {
      if constexpr (requires { patch.lts_buffer(); }) {
        return patch.lts_buffer();
      } else {
        return 0;
      }
    });
  }
  /// Returns true for patches without `receive_lts()`
  template <typename... Args>
  bool receive_lts(Args&&... args) {
    return visit([&](auto& patch) -> bool {
      if constexpr (requires {
                      patch.receive_lts(std::forward<Args>(args)...);
                    }) {
        return patch.receive_lts(std::forward<Args>(args)...);
      } else {
        return true;
      }
    });
  }
  template <typename... Args>
  decltype(auto) save_initial_values(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.save_initial_values(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) restore_initial_values(Args&&... args) const {
    return visit([&](const auto& patch) -> decltype(auto) {
      return patch.restore_initial_values(std::forward<Args>(args)...);
    });
  }
  void discard_initial_values() {
    visit([](auto& patch) { patch.discard_initial_values(); });
  }
  size_t element_variables_points() const {
    return visit(
        [](const auto& patch) { return patch.element_variables_points(); });
  }
  template <typename... Args>
  decltype(auto) element_variables_without_values(Args&&... args) const {
    return visit([&](const auto& patch) -> decltype(auto) {
      return patch.element_variables_without_values(
          std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) element_variables(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.element_variables(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) dense_output(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.dense_output(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) dense_element_variables(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.dense_element_variables(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) observable_sources(Args&&... args) {
    return visit([&](auto& patch) -> decltype(auto) {
      return patch.observable_sources(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) prepare_element_boxes(Args&&... args) const {
    return visit([&](const auto& patch) -> decltype(auto) {
      return patch.prepare_element_boxes(std::forward<Args>(args)...);
    });
  }
  template <typename... Args>
  decltype(auto) with_element_box(Args&&... args) const {
    return visit([&](const auto& patch) -> decltype(auto) {
      return patch.with_element_box(std::forward<Args>(args)...);
    });
  }
  /// @}

  /// The tolerances of the error estimates of the time stepper (see
  /// `set_stepper_error_tolerances()` of the patches)
  void set_stepper_error_tolerances(const StepperErrorTolerances& tolerances) {
    visit([&tolerances](auto& patch) {
      patch.set_stepper_error_tolerances(tolerances);
    });
  }
  /// The error estimates of the time stepper of the last two steps (see
  /// `stepper_errors()` of the patches)
  const std::array<std::optional<StepperErrorEstimate>, 2>& stepper_errors()
      const {
    return visit(
        [](const auto& patch)
            -> const std::array<std::optional<StepperErrorEstimate>, 2>& {
          return patch.stepper_errors();
        });
  }

  /// Serializes which patch it holds and that patch, whose state after a
  /// restart the rebuilt patch takes over with `restore()`
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) {
    size_t index = patch_.index();
    p | index;
    if (p.isUnpacking()) {
      [this, index]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
        ((Is == index ? (patch_.template emplace<Is>(), true) : false) or ...);
      }(std::index_sequence_for<Patches...>{});
    }
    visit([&p](auto& patch) { patch.pup(p); });
  }

  /// Take over the state of the deserialized `checkpointed` patch (see
  /// `pup()`) if it is of the same method and keeps any (`restore()` of the
  /// patch), after a restart
  void restore(PatchVariant checkpointed) {
    visit([&checkpointed]<typename Patch>(Patch& patch) {
      if constexpr (requires(Patch other) {
                      patch.restore(std::move(other));
                    }) {
        if (auto* const old = std::get_if<Patch>(&checkpointed.patch_);
            old != nullptr) {
          patch.restore(std::move(*old));
        }
      }
    });
  }

 private:
  template <typename Function>
  decltype(auto) visit(Function&& function) {
    return std::visit(std::forward<Function>(function), patch_);
  }
  template <typename Function>
  decltype(auto) visit(Function&& function) const {
    return std::visit(std::forward<Function>(function), patch_);
  }

  std::variant<Patches...> patch_{};
};
}  // namespace evolution::patches
#endif  // SPECTRE_KOKKOS
