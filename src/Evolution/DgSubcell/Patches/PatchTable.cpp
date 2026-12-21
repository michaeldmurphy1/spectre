// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DgSubcell/Patches/PatchTable.hpp"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "Domain/Block.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Structure/BlockGroups.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/Neighbors.hpp"
#include "Evolution/DgSubcell/StartsOnSubcellGrid.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"

namespace evolution::dg::subcell::patches {
namespace {
// Whether DG patches may hold elements of different meshes (a prototype,
// switched on by the environment variable `SPECTRE_MULTI_MESH_DG_PATCHES=1`)
bool multi_mesh_dg_patches() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value = std::getenv("SPECTRE_MULTI_MESH_DG_PATCHES");
  return value != nullptr and std::string{value} == "1";
}
}  // namespace

template <size_t Dim>
evolution::patches::PatchTable<Dim> patch_table(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    const Spectral::Quadrature i1_quadrature,
    const std::vector<size_t>& only_dg_block_ids,
    const bool subcell_enabled_at_external_boundary, const bool dg_patches,
    const std::optional<size_t>& max_elements_per_patch,
    const std::vector<std::unordered_set<Direction<Dim>>>&
        dg_patch_external_boundaries,
    const std::optional<size_t>& max_elements_per_dg_patch,
    const size_t number_of_partitions, const size_t patches_per_partition,
    const std::function<size_t(const ElementId<Dim>&)>& region_of_element) {
  using Kind = typename evolution::patches::PatchTable<Dim>::Kind;
  const auto region = [&region_of_element](const ElementId<Dim>& id) {
    return region_of_element ? region_of_element(id) : size_t{0};
  };
  return evolution::patches::PatchTable<Dim>{
      blocks,
      initial_refinement_levels,
      [&](const Element<Dim>& element) -> Kind {
        const auto dg_mesh_of = [&](const Element<Dim>& candidate) {
          return domain::create_initial_mesh(initial_extents, candidate,
                                             Spectral::Basis::Legendre,
                                             i1_quadrature);
        };
        // Elements that never use subcell: in or bordering a DG-only block,
        // or with meshes that don't support it
        const auto never_fd = [&](const Element<Dim>& candidate) {
          return not subcell_allowed_in_element(
              candidate, dg_mesh_of(candidate), only_dg_block_ids);
        };
        // Elements that use subcell for the whole evolution, which are in FD
        // patches
        const auto always_fd = [&](const Element<Dim>& candidate) {
          return starts_on_subcell_grid(candidate, dg_mesh_of(candidate),
                                        only_dg_block_ids,
                                        subcell_enabled_at_external_boundary);
        };
        Mesh<Dim> dg_mesh = dg_mesh_of(element);
        if (always_fd(element)) {
          return Kind{evolution::patches::Method::FiniteDifference,
                      std::move(dg_mesh), region(element.id())};
        }
        if (not never_fd(element)) {
          ERROR("The element "
                << element.id()
                << " may switch between DG and FD (it doesn't start on the "
                   "subcell grid but may use subcell), which patches don't "
                   "support: every element must be DG (in a DG patch) or FD "
                   "(in an FD patch) for the whole evolution.");
        }
        if (not dg_patches) {
          ERROR("The element "
                << element.id()
                << " never uses subcell (it is in or borders a DG-only block, "
                   "or its mesh doesn't support subcell), but this executable "
                   "has only FD patches, which evolve every element.");
        }
        const size_t block = element.id().block_id();
        for (const auto& direction : element.external_boundaries()) {
          if (block >= dg_patch_external_boundaries.size() or
              not dg_patch_external_boundaries[block].contains(direction)) {
            ERROR("The element "
                  << element.id() << " of a DG patch has an external boundary "
                  << "in direction " << direction
                  << " whose boundary condition DG patches don't support.");
          }
        }
        // The neighbors that elements of DG patches support: those that never
        // use subcell, and FD elements that are the only neighbor in their
        // direction, in the same block (so aligned and conforming) and with the
        // same mesh
        for (const auto& [direction, neighbors] : element.neighbors()) {
          for (const auto& id : neighbors) {
            const Element<Dim> neighbor = domain::create_initial_element(
                id, blocks, initial_refinement_levels);
            if (not never_fd(neighbor) and
                not(neighbors.size() == 1 and id.block_id() == block and
                    dg_mesh_of(neighbor) == dg_mesh and always_fd(neighbor))) {
              ERROR("The element "
                    << element.id() << " of a DG patch has the FD neighbor "
                    << id << " in direction " << direction
                    << ", but DG patches support FD neighbors only if each is "
                       "the only neighbor in its direction, in the same block "
                       "and with the same mesh.");
            }
          }
        }
        return Kind{evolution::patches::Method::DiscontinuousGalerkin,
                    std::move(dg_mesh), region(element.id())};
      },
      max_elements_per_patch,
      max_elements_per_dg_patch,
      number_of_partitions,
      nullptr,
      multi_mesh_dg_patches(),
      patches_per_partition};
}

template <size_t Dim>
std::function<size_t(const ElementId<Dim>&)> region_of_element(
    std::shared_ptr<const evolution::dg::EqualRateRegionsBase<Dim>>
        equal_rate_regions) {
  return [equal_rate_regions =
              std::move(equal_rate_regions)](const ElementId<Dim>& id) {
    size_t result = 0;
    size_t index = 1;
    for (const auto& [region, name] : equal_rate_regions->region_names()) {
      if (equal_rate_regions->is_in_region(region, id)) {
        if (result != 0) {
          ERROR_NO_TRACE("The element " << id
                                        << " is in more than one equal-rate "
                                           "region, e.g. "
                                        << name << ".");
        }
        result = index;
      }
      ++index;
    }
    return result;
  };
}

size_t automatic_patches_per_partition() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value = std::getenv("SPECTRE_PATCHES_PER_PARTITION");
  if (value == nullptr) {
    return 4;
  }
  const auto result = static_cast<size_t>(std::stoul(std::string{value}));
  if (result == 0) {
    ERROR("SPECTRE_PATCHES_PER_PARTITION must be positive.");
  }
  return result;
}

template <size_t Dim>
evolution::patches::PatchTable<Dim> reassign(
    const evolution::patches::PatchTable<Dim>& initial_table,
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::unordered_set<ElementId<Dim>>& dg_elements) {
  using Kind = typename evolution::patches::PatchTable<Dim>::Kind;
  using evolution::patches::Method;
  const auto initial_kind = [&initial_table](const ElementId<Dim>& id) {
    const size_t patch = initial_table.location(id).patch;
    return Kind{initial_table.method(patch), initial_table.dg_mesh(patch),
                initial_table.region(patch)};
  };
  // The elements held on DG among those that may use subcell (which are FD
  // initially), left FD while some of them aren't supported in DG patches
  // Only elements with a DG patch of their mesh in their partition, which
  // they can move to
  const auto has_dg_patch = [&initial_table](const ElementId<Dim>& id) {
    const size_t patch = initial_table.location(id).patch;
    const size_t partition = initial_table.partition(patch);
    for (size_t other = 0; other < initial_table.number_of_patches(); ++other) {
      if (initial_table.partition(other) == partition and
          initial_table.method(other) == Method::DiscontinuousGalerkin and
          initial_table.dg_mesh(other) == initial_table.dg_mesh(patch)) {
        return true;
      }
    }
    return false;
  };
  std::unordered_set<ElementId<Dim>> held{};
  for (const auto& id : dg_elements) {
    if (initial_kind(id).method == Method::FiniteDifference and
        has_dg_patch(id)) {
      held.insert(id);
    }
  }
  const auto is_fd = [&initial_kind, &held](const ElementId<Dim>& id) {
    return initial_kind(id).method == Method::FiniteDifference and
           not held.contains(id);
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto it = held.begin(); it != held.end();) {
      const Element<Dim> element = domain::create_initial_element(
          *it, blocks, initial_refinement_levels);
      const Mesh<Dim>& dg_mesh = initial_kind(*it).dg_mesh;
      bool supported = element.external_boundaries().empty();
      for (const auto& [direction, neighbors] : element.neighbors()) {
        for (const auto& neighbor : neighbors.ids()) {
          if (is_fd(neighbor) and
              (neighbors.size() != 1 or neighbor.block_id() != it->block_id() or
               initial_kind(neighbor).dg_mesh != dg_mesh)) {
            supported = false;
          }
        }
      }
      if (supported) {
        ++it;
      } else {
        it = held.erase(it);
        changed = true;
      }
    }
  }
  evolution::patches::PatchTable<Dim> result{
      blocks, initial_refinement_levels,
      [&initial_kind, &held](const Element<Dim>& element) {
        Kind kind = initial_kind(element.id());
        if (held.contains(element.id())) {
          kind.method = Method::DiscontinuousGalerkin;
        }
        return kind;
      },
      initial_table.max_elements_per_patch(),
      initial_table.max_elements_per_dg_patch(),
      initial_table.number_of_partitions(),
      // The patches of the initial table, so that each keeps its kind (and
      // the patches their number) as elements change between DG and FD
      &initial_table, false, initial_table.patches_per_partition()};
  return result;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data)                                              \
  template evolution::patches::PatchTable<DIM(data)> patch_table(           \
      const std::vector<Block<DIM(data)>>& blocks,                          \
      const std::vector<std::array<size_t, DIM(data)>>&                     \
          initial_refinement_levels,                                        \
      const std::vector<std::array<size_t, DIM(data)>>& initial_extents,    \
      Spectral::Quadrature i1_quadrature,                                   \
      const std::vector<size_t>& only_dg_block_ids,                         \
      bool subcell_enabled_at_external_boundary, bool dg_patches,           \
      const std::optional<size_t>& max_elements_per_patch,                  \
      const std::vector<std::unordered_set<Direction<DIM(data)>>>&          \
          dg_patch_external_boundaries,                                     \
      const std::optional<size_t>& max_elements_per_dg_patch,               \
      size_t number_of_partitions, size_t patches_per_partition,            \
      const std::function<size_t(const ElementId<DIM(data)>&)>&             \
          region_of_element);                                               \
  template std::function<size_t(const ElementId<DIM(data)>&)>               \
  region_of_element(                                                        \
      std::shared_ptr<const evolution::dg::EqualRateRegionsBase<DIM(data)>> \
          equal_rate_regions);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#define INSTANTIATION_REASSIGN(r, data)                               \
  template evolution::patches::PatchTable<DIM(data)> reassign(        \
      const evolution::patches::PatchTable<DIM(data)>& initial_table, \
      const std::vector<Block<DIM(data)>>& blocks,                    \
      const std::vector<std::array<size_t, DIM(data)>>&               \
          initial_refinement_levels,                                  \
      const std::unordered_set<ElementId<DIM(data)>>& dg_elements);

GENERATE_INSTANTIATIONS(INSTANTIATION_REASSIGN, (1, 2, 3))

#undef INSTANTIATION_REASSIGN

#undef INSTANTIATION
#undef DIM
}  // namespace evolution::dg::subcell::patches
