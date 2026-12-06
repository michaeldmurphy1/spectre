// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/PatchTable.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iomanip>
#include <iterator>
#include <numeric>
#include <optional>
#include <ostream>
#include <pup.h>
#include <pup_stl.h>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Block.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/Neighbors.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Structure/ZCurve.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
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
size_t PatchTable<Dim>::number_of_points(const Kind& kind) {
  size_t points = 1;
  for (size_t d = 0; d < Dim; ++d) {
    // FD elements are evolved on their subcell grids, with 2N-1 cells in
    // each dimension for N DG grid points
    points *= kind.method == Method::FiniteDifference
                  ? 2 * kind.dg_mesh.extents(d) - 1
                  : kind.dg_mesh.extents(d);
  }
  return points;
}

template <size_t Dim>
double PatchTable<Dim>::cost(const Kind& kind) {
  double cost_per_point = 1.0;
  if (kind.method == Method::DiscontinuousGalerkin) {
    cost_per_point = 2.6;
    for (const auto basis : kind.dg_mesh.basis()) {
      if (basis == Spectral::Basis::ZernikeB1 or
          basis == Spectral::Basis::ZernikeB2 or
          basis == Spectral::Basis::ZernikeB3) {
        cost_per_point = 9.0;
        break;
      }
      if (basis == Spectral::Basis::SphericalHarmonic or
          basis == Spectral::Basis::Fourier or
          basis == Spectral::Basis::HalfFourier) {
        cost_per_point = 4.5;
      }
    }
  }
  return cost_per_point * static_cast<double>(number_of_points(kind));
}

namespace {
// The partition of each element (indices into `centers` and `costs`) in
// `number_of_partitions` partitions, by recursive coordinate bisection
template <size_t Dim>
std::vector<size_t> bisect(const std::vector<std::array<double, Dim>>& centers,
                           const std::vector<double>& costs,
                           const size_t number_of_partitions) {
  std::vector<size_t> partition_of_elements(costs.size(), 0);
  // The groups of elements still to cut: the elements, the first of their
  // partitions and their number of partitions
  struct Group {
    std::vector<size_t> elements{};
    size_t first_partition = 0;
    size_t number_of_partitions = 0;
  };
  std::vector<Group> groups{};
  {
    std::vector<size_t> all_elements(costs.size());
    std::iota(all_elements.begin(), all_elements.end(), 0_st);
    groups.push_back(Group{std::move(all_elements), 0, number_of_partitions});
  }
  while (not groups.empty()) {
    auto [elements, first_partition, group_partitions] =
        std::move(groups.back());
    groups.pop_back();
    if (group_partitions == 1 or elements.empty()) {
      for (const size_t element : elements) {
        partition_of_elements[element] = first_partition;
      }
      continue;
    }
    // The axis in which the centers spread the most
    size_t axis = 0;
    double largest_spread = -1.0;
    for (size_t d = 0; d < Dim; ++d) {
      const auto [lowest, highest] = std::minmax_element(
          elements.begin(), elements.end(),
          [&](const size_t a, const size_t b) {
            return gsl::at(centers[a], d) < gsl::at(centers[b], d);
          });
      const double spread =
          gsl::at(centers[*highest], d) - gsl::at(centers[*lowest], d);
      if (spread > largest_spread) {
        largest_spread = spread;
        axis = d;
      }
    }
    std::stable_sort(
        elements.begin(), elements.end(), [&](const size_t a, const size_t b) {
          return gsl::at(centers[a], axis) < gsl::at(centers[b], axis);
        });
    // The first `lower_partitions` partitions get the elements before the one
    // whose middle passes their share of the cost
    const size_t lower_partitions = group_partitions / 2;
    double total_cost = 0.0;
    for (const size_t element : elements) {
      total_cost += costs[element];
    }
    const double lower_cost = total_cost *
                              static_cast<double>(lower_partitions) /
                              static_cast<double>(group_partitions);
    size_t cut = 0;
    double cost_before = 0.0;
    while (cut < elements.size() and
           cost_before + 0.5 * costs[elements[cut]] < lower_cost) {
      cost_before += costs[elements[cut]];
      ++cut;
    }
    // Move the cut to the nearest one between elements with different centers
    // (a plane, rather than through a layer of elements) if that changes the
    // cost of the lower partitions by at most 2% of the total
    const auto plane = [&](const size_t candidate) {
      return candidate == 0 or candidate == elements.size() or
             gsl::at(centers[elements[candidate - 1]], axis) <
                 gsl::at(centers[elements[candidate]], axis);
    };
    if (not plane(cut)) {
      const double tolerance = 0.02 * total_cost;
      double down_cost = cost_before;
      double up_cost = cost_before;
      for (size_t step = 1; step <= elements.size(); ++step) {
        const bool down_possible = step <= cut;
        const bool up_possible = cut + step <= elements.size();
        if (down_possible) {
          down_cost -= costs[elements[cut - step]];
        }
        if (up_possible) {
          up_cost += costs[elements[cut + step - 1]];
        }
        const bool down_ok = down_possible and
                             cost_before - down_cost <= tolerance and
                             plane(cut - step);
        const bool up_ok = up_possible and
                           up_cost - cost_before <= tolerance and
                           plane(cut + step);
        if (down_ok or up_ok) {
          cut = (down_ok and (not up_ok or
                              cost_before - down_cost <= up_cost - cost_before))
                    ? cut - step
                    : cut + step;
          break;
        }
        if ((not down_possible or cost_before - down_cost > tolerance) and
            (not up_possible or up_cost - cost_before > tolerance)) {
          break;
        }
      }
    }
    const auto cut_it =
        std::next(elements.begin(), static_cast<std::ptrdiff_t>(cut));
    groups.push_back(Group{std::vector<size_t>(cut_it, elements.end()),
                           first_partition + lower_partitions,
                           group_partitions - lower_partitions});
    groups.push_back(Group{std::vector<size_t>(elements.begin(), cut_it),
                           first_partition, lower_partitions});
  }
  return partition_of_elements;
}

// The center of the element in the grid frame (the inertial frame for blocks
// that don't move)
template <size_t Dim>
std::array<double, Dim> element_center(const Block<Dim>& block,
                                       const ElementId<Dim>& element_id) {
  tnsr::I<double, Dim, Frame::BlockLogical> logical_center{};
  for (size_t d = 0; d < Dim; ++d) {
    logical_center.get(d) = gsl::at(element_id.segment_ids(), d).midpoint();
  }
  std::array<double, Dim> result{};
  if (block.is_time_dependent()) {
    const auto center = block.moving_mesh_logical_to_grid_map()(logical_center);
    for (size_t d = 0; d < Dim; ++d) {
      gsl::at(result, d) = center.get(d);
    }
  } else {
    const auto center = block.stationary_map()(logical_center);
    for (size_t d = 0; d < Dim; ++d) {
      gsl::at(result, d) = center.get(d);
    }
  }
  return result;
}
}  // namespace

template <size_t Dim>
PatchTable<Dim>::PatchTable(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const PatchKind& patch_kind,
    const std::optional<size_t>& max_elements_per_patch,
    const bool dedicated_procs,
    const std::optional<size_t>& max_elements_per_dg_patch,
    const size_t number_of_partitions, const PatchTable* const layout)
    : dedicated_procs_(dedicated_procs),
      max_elements_per_patch_(max_elements_per_patch),
      max_elements_per_dg_patch_(max_elements_per_dg_patch) {
  if ((max_elements_per_patch.has_value() and *max_elements_per_patch == 0) or
      (max_elements_per_dg_patch.has_value() and
       *max_elements_per_dg_patch == 0)) {
    ERROR("The maximum number of elements per patch must be positive.");
  }
  if (number_of_partitions == 0) {
    ERROR("The number of partitions must be positive.");
  }
  // The elements in patches, in the order of the blocks and along the Z-curve
  // of each block, with their positions in the order of the blocks and of
  // `initial_element_ids()`, their kinds (in order of first appearance),
  // centers, costs and neighbors
  std::vector<Kind> kinds{};
  std::vector<ElementId<Dim>> patch_element_ids{};
  std::vector<size_t> positions{};
  std::vector<size_t> element_kinds{};
  std::vector<std::array<double, Dim>> centers{};
  std::vector<double> costs{};
  std::vector<std::vector<ElementId<Dim>>> neighbors{};
  size_t position = 0;
  for (const auto& block : blocks) {
    const auto block_element_ids =
        initial_element_ids(block.id(), initial_refinement_levels[block.id()]);
    // (Z-curve index, kind, position, element) of the elements in patches
    std::vector<std::tuple<size_t, size_t, size_t, Element<Dim>>>
        block_patch_elements{};
    for (const auto& element_id : block_element_ids) {
      Element<Dim> element = domain::create_initial_element(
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
      }
      block_patch_elements.emplace_back(domain::z_curve_index(element_id), kind,
                                        position, std::move(element));
      ++position;
    }
    std::sort(block_patch_elements.begin(), block_patch_elements.end(),
              [](const auto& lhs, const auto& rhs) {
                return std::get<0>(lhs) < std::get<0>(rhs);
              });
    for (const auto& [z_curve_index, kind, element_position, element] :
         block_patch_elements) {
      patch_element_ids.push_back(element.id());
      positions.push_back(element_position);
      element_kinds.push_back(kind);
      centers.push_back(element_center(block, element.id()));
      costs.push_back(cost(kinds[kind]));
      auto& element_neighbors = neighbors.emplace_back();
      for (const auto& [direction, neighbors_in_direction] :
           element.neighbors()) {
        element_neighbors.insert(element_neighbors.end(),
                                 neighbors_in_direction.ids().begin(),
                                 neighbors_in_direction.ids().end());
      }
    }
  }

  // The partitions
  const size_t number_of_patch_elements = patch_element_ids.size();
  // With a layout, the elements keep their partitions there
  std::vector<size_t> partition_of_elements{};
  if (layout != nullptr) {
    partition_of_elements.reserve(number_of_patch_elements);
    for (const auto& id : patch_element_ids) {
      const auto location = layout->location(id);
      if (not location.has_value()) {
        ERROR("The element " << id << " isn't in a patch of the layout.");
      }
      partition_of_elements.push_back(layout->partition(location->patch));
    }
  } else {
    partition_of_elements = bisect(centers, costs, number_of_partitions);
  }
  partition_costs_.assign(number_of_partitions, 0.0);
  std::unordered_map<ElementId<Dim>, size_t> partition_of_ids{};
  for (size_t element = 0; element < number_of_patch_elements; ++element) {
    partition_costs_[partition_of_elements[element]] += costs[element];
    partition_of_ids.emplace(patch_element_ids[element],
                             partition_of_elements[element]);
  }
  for (size_t element = 0; element < number_of_patch_elements; ++element) {
    for (const auto& neighbor : neighbors[element]) {
      const auto neighbor_partition = partition_of_ids.find(neighbor);
      if (neighbor_partition != partition_of_ids.end()) {
        ++neighbor_pairs_[0];
        if (neighbor_partition->second != partition_of_elements[element]) {
          ++neighbor_pairs_[1];
        }
      }
    }
  }

  // The elements of a kind in a partition, in the order of the blocks and
  // along the Z-curves
  const auto sequence_of = [&](const std::optional<size_t>& kind,
                               const size_t partition) {
    std::vector<size_t> sequence{};
    if (kind.has_value()) {
      for (size_t element = 0; element < number_of_patch_elements; ++element) {
        if (element_kinds[element] == *kind and
            partition_of_elements[element] == partition) {
          sequence.push_back(element);
        }
      }
    }
    return sequence;
  };
  // Cut a sequence into `number_of_pieces` consecutive pieces, which become
  // patches
  const auto add_patches = [&](const Kind& kind, const size_t partition,
                               const std::vector<size_t>& sequence,
                               const size_t number_of_pieces) {
    const size_t sequence_size = sequence.size();
    // Piece `p` of the `k` pieces of the `n` elements holds the ranks
    // [floor(p * n / k), floor((p + 1) * n / k)).
    for (size_t piece = 0; piece < number_of_pieces; ++piece) {
      std::vector<size_t> piece_elements(
          std::next(sequence.begin(),
                    static_cast<std::ptrdiff_t>(piece * sequence_size /
                                                number_of_pieces)),
          std::next(sequence.begin(),
                    static_cast<std::ptrdiff_t>((piece + 1) * sequence_size /
                                                number_of_pieces)));
      // Within a piece the elements keep the order of the blocks and of
      // `initial_element_ids()`
      std::sort(piece_elements.begin(), piece_elements.end(),
                [&positions](const size_t lhs, const size_t rhs) {
                  return positions[lhs] < positions[rhs];
                });
      const size_t patch = element_ids_.size();
      auto& ids_of_patch = element_ids_.emplace_back();
      kinds_.push_back(kind);
      partitions_.push_back(partition);
      for (const size_t element : piece_elements) {
        locations_.emplace(patch_element_ids[element],
                           Location{patch, ids_of_patch.size()});
        ids_of_patch.push_back(patch_element_ids[element]);
      }
    }
  };
  if (layout != nullptr) {
    // The patches of the layout, in its order: each run of patches of the
    // same kind and partition gets the elements of that kind and partition
    for (size_t patch = 0; patch < layout->number_of_patches();) {
      const Kind& kind = layout->kinds_[patch];
      const size_t partition = layout->partitions_[patch];
      size_t pieces = 0;
      while (patch + pieces < layout->number_of_patches() and
             layout->kinds_[patch + pieces] == kind and
             layout->partitions_[patch + pieces] == partition) {
        ++pieces;
      }
      const auto kind_it = alg::find(kinds, kind);
      add_patches(kind, partition,
                  sequence_of(kind_it == kinds.end()
                                  ? std::nullopt
                                  : std::optional<size_t>{static_cast<size_t>(
                                        std::distance(kinds.begin(), kind_it))},
                              partition),
                  pieces);
      patch += pieces;
    }
    if (locations_.size() != number_of_patch_elements) {
      for (size_t element = 0; element < number_of_patch_elements; ++element) {
        if (not locations_.contains(patch_element_ids[element])) {
          ERROR("The element " << patch_element_ids[element] << " has a kind ("
                               << kinds[element_kinds[element]].method << ", "
                               << kinds[element_kinds[element]].dg_mesh
                               << ") or partition ("
                               << partition_of_elements[element]
                               << ") without a patch in the layout.");
        }
      }
    }
    return;
  }
  // Cut the sequence of each kind in each partition into consecutive pieces
  for (size_t kind = 0; kind < kinds.size(); ++kind) {
    const std::optional<size_t>& max_elements =
        kinds[kind].method == Method::DiscontinuousGalerkin and
                max_elements_per_dg_patch.has_value()
            ? max_elements_per_dg_patch
            : max_elements_per_patch;
    for (size_t partition = 0; partition < number_of_partitions; ++partition) {
      const auto sequence = sequence_of(kind, partition);
      if (sequence.empty()) {
        continue;
      }
      add_patches(kinds[kind], partition, sequence,
                  max_elements.has_value()
                      ? (sequence.size() + *max_elements - 1) / *max_elements
                      : 1);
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
size_t PatchTable<Dim>::partition(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return partitions_[patch];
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
  p | partitions_;
  p | locations_;
  p | number_of_elements_outside_patches_;
  p | dedicated_procs_;
  p | max_elements_per_patch_;
  p | max_elements_per_dg_patch_;
  p | partition_costs_;
  p | neighbor_pairs_;
}

template <size_t Dim>
bool operator==(const PatchTable<Dim>& lhs, const PatchTable<Dim>& rhs) {
  return lhs.element_ids_ == rhs.element_ids_ and lhs.kinds_ == rhs.kinds_ and
         lhs.partitions_ == rhs.partitions_ and
         lhs.locations_ == rhs.locations_ and
         lhs.number_of_elements_outside_patches_ ==
             rhs.number_of_elements_outside_patches_ and
         lhs.dedicated_procs_ == rhs.dedicated_procs_ and
         lhs.max_elements_per_patch_ == rhs.max_elements_per_patch_ and
         lhs.max_elements_per_dg_patch_ == rhs.max_elements_per_dg_patch_;
}

template <size_t Dim>
bool operator!=(const PatchTable<Dim>& lhs, const PatchTable<Dim>& rhs) {
  return not(lhs == rhs);
}

template <size_t Dim>
std::string partition_summary(const PatchTable<Dim>& patch_table) {
  std::ostringstream summary{};
  const auto& costs = patch_table.partition_costs();
  summary << "Patches: " << patch_table.number_of_patches() << " in "
          << costs.size() << " partition" << (costs.size() == 1 ? "" : "s");
  if (costs.size() > 1) {
    const double mean = std::accumulate(costs.begin(), costs.end(), 0.0) /
                        static_cast<double>(costs.size());
    summary << ", costs relative to their mean:" << std::fixed
            << std::setprecision(3);
    for (const double partition_cost : costs) {
      summary << " " << partition_cost / std::max(mean, 1e-300);
    }
    const auto [pairs, pairs_between] = patch_table.neighbor_pairs();
    summary << ", " << std::setprecision(1)
            << 100.0 * static_cast<double>(pairs_between) /
                   static_cast<double>(std::max(pairs, 1_st))
            << "% of the neighbor pairs between partitions";
  }
  return summary.str();
}

std::vector<size_t> patch_procs(
    const std::vector<size_t>& partitions,
    const std::vector<std::vector<size_t>>& procs_on_nodes) {
  std::vector<const std::vector<size_t>*> nodes{};
  for (const auto& procs : procs_on_nodes) {
    if (not procs.empty()) {
      nodes.push_back(&procs);
    }
  }
  if (nodes.empty() and not partitions.empty()) {
    ERROR("No processor may hold the " << partitions.size() << " patches.");
  }
  std::vector<size_t> result(partitions.size());
  // The number of patches given to each node so far
  std::vector<size_t> patches_on_nodes(nodes.size(), 0);
  for (size_t patch = 0; patch < partitions.size(); ++patch) {
    const size_t node = partitions[patch] % nodes.size();
    const auto& procs = *nodes[node];
    result[patch] = procs[patches_on_nodes[node] % procs.size()];
    ++patches_on_nodes[node];
  }
  return result;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data)                                \
  template class PatchTable<DIM(data)>;                       \
  template bool operator==(const PatchTable<DIM(data)>& lhs,  \
                           const PatchTable<DIM(data)>& rhs); \
  template bool operator!=(const PatchTable<DIM(data)>& lhs,  \
                           const PatchTable<DIM(data)>& rhs); \
  template std::string partition_summary(                     \
      const PatchTable<DIM(data)>& patch_table);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace evolution::patches
