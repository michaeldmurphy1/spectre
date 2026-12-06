// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DgSubcell/FdPatch/PatchTable.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include "Domain/Block.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/Neighbors.hpp"
#include "Evolution/DgSubcell/StartsOnSubcellGrid.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"

namespace evolution::dg::subcell::fd_patch {
template <size_t Dim>
evolution::patches::PatchTable<Dim> patch_table(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    const Spectral::Quadrature i1_quadrature,
    const std::vector<size_t>& only_dg_block_ids,
    const bool subcell_enabled_at_external_boundary,
    const std::optional<size_t>& max_elements_per_patch,
    const bool dedicated_procs, const bool dg_patches,
    const std::vector<std::unordered_set<Direction<Dim>>>&
        dg_patch_external_boundaries,
    const std::optional<size_t>& max_elements_per_dg_patch,
    const size_t number_of_partitions) {
  return evolution::patches::PatchTable<Dim>{
      blocks,
      initial_refinement_levels,
      [&](const Element<Dim>& element)
          -> std::optional<typename evolution::patches::PatchTable<Dim>::Kind> {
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
        // The neighbors that elements of DG patches support: those that never
        // use subcell, and FD elements that are the only neighbor in their
        // direction, in the same block (so aligned and conforming) and with the
        // same mesh
        const auto supported_neighbor = [&](const auto& neighbors,
                                            const ElementId<Dim>& id) {
          const Element<Dim> neighbor = domain::create_initial_element(
              id, blocks, initial_refinement_levels);
          return never_fd(neighbor) or
                 (neighbors.size() == 1 and
                  id.block_id() == element.id().block_id() and
                  dg_mesh_of(neighbor) == dg_mesh and always_fd(neighbor));
        };
        if (dg_patches and never_fd(element)) {
          const auto supported = [&](const Direction<Dim>& direction) {
            const size_t block = element.id().block_id();
            return block < dg_patch_external_boundaries.size() and
                   dg_patch_external_boundaries[block].contains(direction);
          };
          if (not alg::all_of(element.external_boundaries(), supported) or
              not alg::all_of(element.neighbors(), [&](const auto& neighbors) {
                return alg::all_of(neighbors.second, [&](const auto& id) {
                  return supported_neighbor(neighbors.second, id);
                });
              })) {
            return std::nullopt;
          }
          return typename evolution::patches::PatchTable<Dim>::Kind{
              evolution::patches::Method::DiscontinuousGalerkin,
              std::move(dg_mesh)};
        }
        if (not always_fd(element)) {
          return std::nullopt;
        }
        return typename evolution::patches::PatchTable<Dim>::Kind{
            evolution::patches::Method::FiniteDifference, std::move(dg_mesh)};
      },
      max_elements_per_patch,
      dedicated_procs,
      max_elements_per_dg_patch,
      number_of_partitions};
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
    const auto location = initial_table.location(id);
    if (not location.has_value()) {
      ERROR("The element " << id << " isn't in the patch table");
    }
    return Kind{initial_table.method(location->patch),
                initial_table.dg_mesh(location->patch)};
  };
  // The elements held on DG among those that may use subcell (which are FD
  // initially), left FD while some of them aren't supported in DG patches
  // Only elements with a DG patch of their mesh in their partition, which
  // they can move to
  const auto has_dg_patch = [&initial_table](const ElementId<Dim>& id) {
    const size_t patch = initial_table.location(id)->patch;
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
          // Neighbors outside patches may switch between DG and FD on the
          // host, which DG patches don't support
          if (not initial_table.location(neighbor).has_value() or
              (is_fd(neighbor) and
               (neighbors.size() != 1 or
                neighbor.block_id() != it->block_id() or
                initial_kind(neighbor).dg_mesh != dg_mesh))) {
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
      [&initial_table, &initial_kind,
       &held](const Element<Dim>& element) -> std::optional<Kind> {
        // The elements outside patches stay there
        if (not initial_table.location(element.id()).has_value()) {
          return std::nullopt;
        }
        Kind kind = initial_kind(element.id());
        if (held.contains(element.id())) {
          kind.method = Method::DiscontinuousGalerkin;
        }
        return kind;
      },
      initial_table.max_elements_per_patch(), initial_table.dedicated_procs(),
      initial_table.max_elements_per_dg_patch(),
      initial_table.number_of_partitions(),
      // The patches of the initial table, so that each keeps its kind (and
      // the patches their number) as elements change between DG and FD
      &initial_table};
  // The elements outside patches find their neighbors in patches in the
  // initial table, so those must stay in their patches
  if (initial_table.number_of_elements_outside_patches() > 0) {
    for (const auto& id : initial_element_ids(initial_refinement_levels)) {
      if (initial_table.location(id).has_value()) {
        continue;
      }
      const Element<Dim> element =
          domain::create_initial_element(id, blocks, initial_refinement_levels);
      for (const auto& [direction, neighbors] : element.neighbors()) {
        for (const auto& neighbor : neighbors.ids()) {
          if (result.location(neighbor) != initial_table.location(neighbor)) {
            ERROR("The element "
                  << neighbor << " would move to another patch, but its "
                  << "neighbor " << id
                  << " is outside patches, which can't follow the move.");
          }
        }
      }
    }
  }
  return result;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data)                                           \
  template evolution::patches::PatchTable<DIM(data)> patch_table(        \
      const std::vector<Block<DIM(data)>>& blocks,                       \
      const std::vector<std::array<size_t, DIM(data)>>&                  \
          initial_refinement_levels,                                     \
      const std::vector<std::array<size_t, DIM(data)>>& initial_extents, \
      Spectral::Quadrature i1_quadrature,                                \
      const std::vector<size_t>& only_dg_block_ids,                      \
      bool subcell_enabled_at_external_boundary,                         \
      const std::optional<size_t>& max_elements_per_patch,               \
      bool dedicated_procs, bool dg_patches,                             \
      const std::vector<std::unordered_set<Direction<DIM(data)>>>&       \
          dg_patch_external_boundaries,                                  \
      const std::optional<size_t>& max_elements_per_dg_patch,            \
      size_t number_of_partitions);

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
}  // namespace evolution::dg::subcell::fd_patch
