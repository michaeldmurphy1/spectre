// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/PatchTable.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
std::ostream& operator<<(std::ostream& os, const Method method) {
  switch (method) {
    case Method::Uninitialized:
      return os << "Uninitialized";
    case Method::FiniteDifference:
      return os << "FiniteDifference";
    case Method::DiscontinuousGalerkin:
      return os << "DiscontinuousGalerkin";
    default:
      ERROR("Unknown patch method " << static_cast<int>(method));
  }
}

template <size_t Dim>
void PatchTable<Dim>::Location::pup(PUP::er& p) {
  p | patch;
  p | slot;
}

template <size_t Dim>
void PatchTable<Dim>::Kind::pup(PUP::er& p) {
  p | method;
  p | dg_mesh;
  p | step_ratio;
}

template <size_t Dim>
size_t PatchTable<Dim>::number_of_points(const Kind& kind) {
  size_t points = 1;
  for (size_t d = 0; d < Dim; ++d) {
    // FD elements are evolved on their subcell grids, with 2N-1 cells in
    // each dimension for N DG grid points (patches only support the default
    // NumberOfSubcellPoints, see
    // `evolution::dg::subcell::patches::check_options()`)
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
  return cost_per_point * static_cast<double>(number_of_points(kind)) *
         static_cast<double>(kind.step_ratio);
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
    const std::optional<size_t>& max_elements_per_dg_patch,
    const size_t number_of_partitions, const PatchTable* const layout,
    const bool multi_mesh_dg_patches, const size_t patches_per_partition)
    : max_elements_per_patch_(max_elements_per_patch),
      max_elements_per_dg_patch_(max_elements_per_dg_patch),
      patches_per_partition_(patches_per_partition) {
  if (patches_per_partition == 0) {
    ERROR("The number of patches per partition must be positive.");
  }
  if ((max_elements_per_patch.has_value() and *max_elements_per_patch == 0) or
      (max_elements_per_dg_patch.has_value() and
       *max_elements_per_dg_patch == 0)) {
    ERROR("The maximum number of elements per patch must be positive.");
  }
  if (number_of_partitions == 0) {
    ERROR("The number of partitions must be positive.");
  }
  if (multi_mesh_dg_patches and layout != nullptr) {
    ERROR("Patches with several DG meshes don't support a layout yet.");
  }
  // The distinct kinds, in order of their first element, and the elements
  // with their kinds, centers, costs and neighbors
  struct PatchElement {
    ElementId<Dim> id;
    size_t kind;
    std::array<double, Dim> center;
    double cost;
    std::vector<ElementId<Dim>> neighbors;
  };
  std::vector<Kind> kinds{};
  std::vector<PatchElement> patch_elements{};
  for (const auto& block : blocks) {
    for (const auto& element_id : initial_element_ids(
             block.id(), initial_refinement_levels[block.id()])) {
      const Element<Dim> element = domain::create_initial_element(
          element_id, blocks, initial_refinement_levels);
      Kind element_kind = patch_kind(element);
      ASSERT(element_kind.method != Method::Uninitialized and
                 element_kind.dg_mesh != Mesh<Dim>{},
             "The patch kind of element "
                 << element_id << " has an uninitialized method ("
                 << element_kind.method << ") or DG mesh ("
                 << element_kind.dg_mesh << ").");
      const auto kind = static_cast<size_t>(
          std::distance(kinds.begin(), alg::find(kinds, element_kind)));
      if (kind == kinds.size()) {
        kinds.push_back(std::move(element_kind));
      }
      std::vector<ElementId<Dim>> neighbors{};
      for (const auto& [direction, neighbors_in_direction] :
           element.neighbors()) {
        neighbors.insert(neighbors.end(), neighbors_in_direction.ids().begin(),
                         neighbors_in_direction.ids().end());
      }
      patch_elements.push_back(
          PatchElement{element_id, kind, element_center(block, element_id),
                       cost(kinds[kind]), std::move(neighbors)});
    }
  }
  // Order the elements by block and along the Z-curve of each block
  std::ranges::sort(patch_elements, {}, [](const PatchElement& element) {
    return std::pair{element.id.block_id(), domain::z_curve_index(element.id)};
  });

  // The partitions
  const size_t number_of_patch_elements = patch_elements.size();
  std::vector<std::array<double, Dim>> centers(number_of_patch_elements);
  std::vector<double> costs(number_of_patch_elements);
  for (size_t element = 0; element < number_of_patch_elements; ++element) {
    centers[element] = patch_elements[element].center;
    costs[element] = patch_elements[element].cost;
  }
  // With a layout, the elements keep their partitions there
  std::vector<size_t> partition_of_elements{};
  if (layout != nullptr) {
    partition_of_elements.reserve(number_of_patch_elements);
    for (const auto& element : patch_elements) {
      partition_of_elements.push_back(
          layout->partition(layout->location(element.id).patch));
    }
  } else {
    partition_of_elements = bisect(centers, costs, number_of_partitions);
  }
  partition_costs_.assign(number_of_partitions, 0.0);
  std::unordered_map<ElementId<Dim>, size_t> partition_of_ids{};
  std::unordered_map<ElementId<Dim>, size_t> kind_of_id{};
  for (const auto& element : patch_elements) {
    kind_of_id.emplace(element.id, element.kind);
  }
  for (size_t element = 0; element < number_of_patch_elements; ++element) {
    partition_costs_[partition_of_elements[element]] += costs[element];
    partition_of_ids.emplace(patch_elements[element].id,
                             partition_of_elements[element]);
  }
  for (size_t element = 0; element < number_of_patch_elements; ++element) {
    for (const auto& neighbor : patch_elements[element].neighbors) {
      ++neighbor_pairs_[0];
      if (partition_of_ids.at(neighbor) != partition_of_elements[element]) {
        ++neighbor_pairs_[1];
      }
    }
  }

  // The elements of a kind in a partition, in the order of the blocks and
  // along the Z-curves
  const auto elements_of = [&](const std::optional<size_t>& kind,
                               const size_t partition) {
    std::vector<ElementId<Dim>> element_ids{};
    if (kind.has_value()) {
      for (size_t element = 0; element < number_of_patch_elements; ++element) {
        if (patch_elements[element].kind == *kind and
            partition_of_elements[element] == partition) {
          element_ids.push_back(patch_elements[element].id);
        }
      }
    }
    return element_ids;
  };
  // Cut the `element_ids` into `number_of_pieces` patches. Without
  // `element_costs`, piece `p` of the `k` pieces of the `n` elements holds
  // the elements [floor(p * n / k), floor((p + 1) * n / k)), so the sizes of
  // the pieces differ by at most one. With the cost of each element, each
  // piece ends at the element whose middle passes its share of the cost, and
  // holds at least one element.
  const auto add_patches = [&](const Kind& kind, const size_t partition,
                               const std::vector<ElementId<Dim>>& element_ids,
                               const size_t number_of_pieces,
                               const std::vector<double>& element_costs = {}) {
    const size_t number_of_elements = element_ids.size();
    std::vector<size_t> boundaries(number_of_pieces + 1, number_of_elements);
    boundaries[0] = 0;
    if (element_costs.empty()) {
      for (size_t piece = 1; piece < number_of_pieces; ++piece) {
        boundaries[piece] = piece * number_of_elements / number_of_pieces;
      }
    } else {
      ASSERT(element_costs.size() == number_of_elements,
             "Got the costs of " << element_costs.size() << " elements for "
                                 << number_of_elements);
      // The cost of the elements before each element
      std::vector<double> cost_before(number_of_elements + 1, 0.0);
      for (size_t element = 0; element < number_of_elements; ++element) {
        cost_before[element + 1] =
            cost_before[element] + element_costs[element];
      }
      size_t element = 0;
      for (size_t piece = 1; piece < number_of_pieces; ++piece) {
        const double share = cost_before.back() * static_cast<double>(piece) /
                             static_cast<double>(number_of_pieces);
        while (element < number_of_elements and
               cost_before[element] + 0.5 * element_costs[element] < share) {
          ++element;
        }
        // At least one element in this piece and in each of the others
        boundaries[piece] =
            std::clamp(element, boundaries[piece - 1] + 1,
                       number_of_elements - (number_of_pieces - piece));
        element = boundaries[piece];
      }
    }
    const auto piece_boundary = [&](const size_t piece) {
      return std::next(element_ids.begin(),
                       static_cast<std::ptrdiff_t>(boundaries[piece]));
    };
    for (size_t piece = 0; piece < number_of_pieces; ++piece) {
      std::vector<ElementId<Dim>> patch_element_ids(piece_boundary(piece),
                                                    piece_boundary(piece + 1));
      std::ranges::sort(patch_element_ids);
      // The meshes of the elements, if they differ: the slots sorted by mesh
      std::vector<Mesh<Dim>> meshes{};
      if (multi_mesh_dg_patches and
          kind.method == Method::DiscontinuousGalerkin) {
        const auto mesh_of = [&](const ElementId<Dim>& id) -> const Mesh<Dim>& {
          return kinds[kind_of_id.at(id)].dg_mesh;
        };
        const auto key = [&](const ElementId<Dim>& id) {
          const Mesh<Dim>& mesh = mesh_of(id);
          std::array<size_t, Dim> extents{};
          for (size_t d = 0; d < Dim; ++d) {
            gsl::at(extents, d) = mesh.extents(d);
          }
          return std::pair{mesh.number_of_grid_points(), extents};
        };
        std::ranges::stable_sort(
            patch_element_ids,
            [&](const auto& a, const auto& b) { return key(a) < key(b); });
        for (const auto& id : patch_element_ids) {
          meshes.push_back(mesh_of(id));
        }
      }
      // The kind of the patch has the mesh of its first slot: a piece of a
      // group of kinds may have elements of only one of them
      Kind patch_kind = kind;
      if (not meshes.empty()) {
        patch_kind.dg_mesh = meshes.front();
        if (alg::all_of(meshes, [&meshes](const Mesh<Dim>& mesh) {
              return mesh == meshes.front();
            })) {
          meshes.clear();
        }
      }
      const size_t patch = element_ids_.size();
      for (size_t slot = 0; slot < patch_element_ids.size(); ++slot) {
        locations_.emplace(patch_element_ids[slot], Location{patch, slot});
      }
      element_ids_.push_back(std::move(patch_element_ids));
      kinds_.push_back(std::move(patch_kind));
      partitions_.push_back(partition);
      slot_meshes_.push_back(std::move(meshes));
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
                  elements_of(kind_it == kinds.end()
                                  ? std::nullopt
                                  : std::optional<size_t>{static_cast<size_t>(
                                        std::distance(kinds.begin(), kind_it))},
                              partition),
                  pieces);
      patch += pieces;
    }
    for (size_t element = 0; element < number_of_patch_elements; ++element) {
      if (not locations_.contains(patch_elements[element].id)) {
        const Kind& kind = kinds[patch_elements[element].kind];
        ERROR("The element " << patch_elements[element].id << " has a kind ("
                             << kind.method << ", " << kind.dg_mesh
                             << ") or partition ("
                             << partition_of_elements[element]
                             << ") without a patch in the layout.");
      }
    }
    return;
  }
  // The kinds that form one kind of patch: each kind alone, or with
  // `multi_mesh_dg_patches` the DG kinds whose meshes have the same bases and
  // quadratures together
  std::vector<std::vector<size_t>> patch_kinds{};
  for (size_t kind = 0; kind < kinds.size(); ++kind) {
    const auto same_family = [&](const std::vector<size_t>& group) {
      const Kind& other = kinds[group.front()];
      return multi_mesh_dg_patches and
             kinds[kind].method == Method::DiscontinuousGalerkin and
             other.method == Method::DiscontinuousGalerkin and
             kinds[kind].dg_mesh.basis() == other.dg_mesh.basis() and
             kinds[kind].dg_mesh.quadrature() == other.dg_mesh.quadrature() and
             kinds[kind].step_ratio == other.step_ratio;
    };
    const auto group = alg::find_if(patch_kinds, same_family);
    if (group == patch_kinds.end()) {
      patch_kinds.push_back({kind});
    } else {
      group->push_back(kind);
    }
  }
  for (const auto& group : patch_kinds) {
    const Kind& kind = kinds[group.front()];
    const std::optional<size_t>& max_elements =
        kind.method == Method::DiscontinuousGalerkin and
                max_elements_per_dg_patch.has_value()
            ? max_elements_per_dg_patch
            : max_elements_per_patch;
    for (size_t partition = 0; partition < number_of_partitions; ++partition) {
      // The elements of the group's kinds, in the order of the blocks and
      // along the Z-curves, and their costs
      std::vector<ElementId<Dim>> element_ids{};
      std::vector<double> element_costs{};
      for (size_t element = 0; element < number_of_patch_elements; ++element) {
        if (alg::found(group, patch_elements[element].kind) and
            partition_of_elements[element] == partition) {
          element_ids.push_back(patch_elements[element].id);
          element_costs.push_back(costs[element]);
        }
      }
      if (element_ids.empty()) {
        continue;
      }
      if (max_elements.has_value()) {
        add_patches(kind, partition, element_ids,
                    (element_ids.size() + *max_elements - 1) / *max_elements);
        continue;
      }
      // About the group's share of the partition's cost times the patches
      // per partition, of about equal cost
      const double group_cost =
          std::accumulate(element_costs.begin(), element_costs.end(), 0.0);
      const auto pieces = static_cast<size_t>(
          std::lround(group_cost * static_cast<double>(patches_per_partition) /
                      partition_costs_[partition]));
      add_patches(kind, partition, element_ids,
                  std::clamp(pieces, size_t{1}, element_ids.size()),
                  element_costs);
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
  if (has_several_meshes(patch)) {
    ERROR("The elements of patch " << patch
                                   << " have different DG meshes, so the "
                                      "patch has no DG mesh.");
  }
  return kinds_[patch].dg_mesh;
}

template <size_t Dim>
bool PatchTable<Dim>::has_several_meshes(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return not slot_meshes_[patch].empty();
}

template <size_t Dim>
const Mesh<Dim>& PatchTable<Dim>::dg_mesh(const size_t patch,
                                          const size_t slot) const {
  ASSERT(patch < number_of_patches() and slot < element_ids_[patch].size(),
         "Slot " << slot << " of patch " << patch << " is out of range.");
  return has_several_meshes(patch) ? slot_meshes_[patch][slot]
                                   : kinds_[patch].dg_mesh;
}

template <size_t Dim>
Method PatchTable<Dim>::method(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return kinds_[patch].method;
}

template <size_t Dim>
size_t PatchTable<Dim>::step_ratio(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return kinds_[patch].step_ratio;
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
    -> const Location& {
  const auto it = locations_.find(element_id);
  if (it == locations_.end()) {
    ERROR("The element " << element_id << " isn't in the patch table.");
  }
  return it->second;
}

template <size_t Dim>
void PatchTable<Dim>::pup(PUP::er& p) {
  p | element_ids_;
  p | kinds_;
  p | partitions_;
  p | locations_;
  p | max_elements_per_patch_;
  p | max_elements_per_dg_patch_;
  p | patches_per_partition_;
  p | partition_costs_;
  p | neighbor_pairs_;
  p | slot_meshes_;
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
    const std::vector<size_t>& partitions, const size_t number_of_partitions,
    const std::vector<std::vector<size_t>>& procs_on_nodes) {
  std::vector<const std::vector<size_t>*> nodes{};
  for (const auto& procs : procs_on_nodes) {
    if (not procs.empty()) {
      nodes.push_back(&procs);
    }
  }
  if (nodes.empty() and not partitions.empty()) {
    ERROR("All processors of the "
          << procs_on_nodes.size()
          << " nodes are ignored, so none can hold the " << partitions.size()
          << " patches.");
  }
  if (not partitions.empty() and number_of_partitions < nodes.size()) {
    ERROR("The patches are in "
          << number_of_partitions << " partitions, fewer than the "
          << nodes.size()
          << " nodes with processors that may hold patches, so some nodes "
             "(GPUs) would hold no patches. Set Patches.Partitions to Auto "
             "or to at least "
          << nodes.size() << ".");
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

#define INSTANTIATION(r, data)            \
  template class PatchTable<DIM(data)>;   \
  template std::string partition_summary( \
      const PatchTable<DIM(data)>& patch_table);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace evolution::patches
