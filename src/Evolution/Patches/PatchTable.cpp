// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/PatchTable.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <ostream>
#include <pup.h>
#include <pup_stl.h>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Domain/Block.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/ZCurve.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Serialization/PupStlCpp11.hpp"

namespace evolution::patches {
template <size_t Dim>
void PatchTable<Dim>::Location::pup(PUP::er& p) {
  p | patch;
  p | slot;
}

std::ostream& operator<<(std::ostream& os, const Method method) {
  switch (method) {
    case Method::FiniteDifference:
      return os << "FiniteDifference";
    case Method::DiscontinuousGalerkin:
      return os << "DiscontinuousGalerkin";
    default:
      ERROR("Unknown patch method " << static_cast<int>(method));
  }
}

template <size_t Dim>
void PatchTable<Dim>::Kind::pup(PUP::er& p) {
  p | method;
  p | dg_mesh;
}

template <size_t Dim>
PatchTable<Dim>::PatchTable(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const PatchKind& patch_kind,
    const std::optional<size_t>& max_elements_per_patch,
    const bool dedicated_procs,
    const std::optional<size_t>& max_elements_per_dg_patch)
    : dedicated_procs_(dedicated_procs) {
  if ((max_elements_per_patch.has_value() and *max_elements_per_patch == 0) or
      (max_elements_per_dg_patch.has_value() and
       *max_elements_per_dg_patch == 0)) {
    ERROR("The maximum number of elements per patch must be positive.");
  }
  // The elements in patches of each kind (in order of first appearance), in
  // the order of the blocks and along the Z-curve of each block, with their
  // positions in the order of the blocks and of `initial_element_ids()`
  std::vector<Kind> kinds{};
  std::vector<std::vector<std::pair<size_t, ElementId<Dim>>>> sequences{};
  size_t position = 0;
  for (const auto& block : blocks) {
    const auto block_element_ids =
        initial_element_ids(block.id(), initial_refinement_levels[block.id()]);
    // (Z-curve index, kind, position, element ID) of the elements in patches
    std::vector<std::tuple<size_t, size_t, size_t, ElementId<Dim>>>
        block_patch_elements{};
    for (const auto& element_id : block_element_ids) {
      const Element<Dim> element = domain::create_initial_element(
          element_id, blocks, initial_refinement_levels);
      const std::optional<Kind> element_kind = patch_kind(element);
      if (not element_kind.has_value()) {
        ++number_of_elements_outside_patches_;
        ++position;
        continue;
      }
      const auto kind_it = alg::find(kinds, *element_kind);
      const auto kind =
          static_cast<size_t>(std::distance(kinds.begin(), kind_it));
      if (kind_it == kinds.end()) {
        kinds.push_back(*element_kind);
        sequences.emplace_back();
      }
      block_patch_elements.emplace_back(domain::z_curve_index(element_id), kind,
                                        position, element_id);
      ++position;
    }
    std::sort(block_patch_elements.begin(), block_patch_elements.end(),
              [](const auto& lhs, const auto& rhs) {
                return std::get<0>(lhs) < std::get<0>(rhs);
              });
    for (const auto& [z_curve_index, kind, element_position, element_id] :
         block_patch_elements) {
      sequences[kind].emplace_back(element_position, element_id);
    }
  }

  // Cut each sequence into consecutive pieces
  for (size_t kind = 0; kind < kinds.size(); ++kind) {
    const auto& sequence = sequences[kind];
    const size_t number_of_patch_elements = sequence.size();
    const std::optional<size_t>& max_elements =
        kinds[kind].method == Method::DiscontinuousGalerkin and
                max_elements_per_dg_patch.has_value()
            ? max_elements_per_dg_patch
            : max_elements_per_patch;
    const size_t number_of_pieces =
        max_elements.has_value()
            ? (number_of_patch_elements + *max_elements - 1) / *max_elements
            : 1;
    // Piece `p` of the `k` pieces of the `n` elements holds the ranks
    // [floor(p * n / k), floor((p + 1) * n / k)).
    for (size_t piece = 0; piece < number_of_pieces; ++piece) {
      std::vector<std::pair<size_t, ElementId<Dim>>> piece_elements(
          std::next(sequence.begin(),
                    static_cast<std::ptrdiff_t>(
                        piece * number_of_patch_elements / number_of_pieces)),
          std::next(
              sequence.begin(),
              static_cast<std::ptrdiff_t>(
                  (piece + 1) * number_of_patch_elements / number_of_pieces)));
      // Within a piece the elements keep the order of the blocks and of
      // `initial_element_ids()`
      std::sort(piece_elements.begin(), piece_elements.end(),
                [](const auto& lhs, const auto& rhs) {
                  return lhs.first < rhs.first;
                });
      const size_t patch = element_ids_.size();
      auto& patch_element_ids = element_ids_.emplace_back();
      kinds_.push_back(kinds[kind]);
      for (const auto& [element_position, element_id] : piece_elements) {
        locations_.emplace(element_id,
                           Location{patch, patch_element_ids.size()});
        patch_element_ids.push_back(element_id);
      }
    }
  }
}

template <size_t Dim>
const std::vector<ElementId<Dim>>& PatchTable<Dim>::element_ids(
    const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return element_ids_[patch];
}

template <size_t Dim>
const Mesh<Dim>& PatchTable<Dim>::dg_mesh(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return kinds_[patch].dg_mesh;
}

template <size_t Dim>
Method PatchTable<Dim>::method(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return kinds_[patch].method;
}

template <size_t Dim>
auto PatchTable<Dim>::location(const ElementId<Dim>& element_id) const
    -> std::optional<Location> {
  const auto it = locations_.find(element_id);
  if (it == locations_.end()) {
    return std::nullopt;
  }
  return it->second;
}

template <size_t Dim>
void PatchTable<Dim>::pup(PUP::er& p) {
  p | element_ids_;
  p | kinds_;
  p | locations_;
  p | number_of_elements_outside_patches_;
  p | dedicated_procs_;
}

template <size_t Dim>
bool operator==(const PatchTable<Dim>& lhs, const PatchTable<Dim>& rhs) {
  return lhs.element_ids_ == rhs.element_ids_ and lhs.kinds_ == rhs.kinds_ and
         lhs.locations_ == rhs.locations_ and
         lhs.number_of_elements_outside_patches_ ==
             rhs.number_of_elements_outside_patches_ and
         lhs.dedicated_procs_ == rhs.dedicated_procs_;
}

template <size_t Dim>
bool operator!=(const PatchTable<Dim>& lhs, const PatchTable<Dim>& rhs) {
  return not(lhs == rhs);
}

std::vector<size_t> patch_procs(
    const size_t number_of_patches,
    const std::vector<std::vector<size_t>>& procs_on_nodes) {
  std::vector<const std::vector<size_t>*> nodes{};
  for (const auto& procs : procs_on_nodes) {
    if (not procs.empty()) {
      nodes.push_back(&procs);
    }
  }
  if (nodes.empty() and number_of_patches > 0) {
    ERROR("No processor may hold the " << number_of_patches << " patches.");
  }
  std::vector<size_t> result(number_of_patches);
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    const auto& procs = *nodes[patch % nodes.size()];
    result[patch] = procs[(patch / nodes.size()) % procs.size()];
  }
  return result;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data)                                \
  template class PatchTable<DIM(data)>;                       \
  template bool operator==(const PatchTable<DIM(data)>& lhs,  \
                           const PatchTable<DIM(data)>& rhs); \
  template bool operator!=(const PatchTable<DIM(data)>& lhs,  \
                           const PatchTable<DIM(data)>& rhs);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace evolution::patches
