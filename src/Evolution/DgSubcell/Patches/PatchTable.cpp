// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DgSubcell/Patches/PatchTable.hpp"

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
#include "Evolution/DgSubcell/StartsOnSubcellGrid.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/GenerateInstantiations.hpp"

namespace evolution::dg::subcell::patches {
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
    const size_t number_of_partitions) {
  using Kind = typename evolution::patches::PatchTable<Dim>::Kind;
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
                      std::move(dg_mesh)};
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
                    std::move(dg_mesh)};
      },
      max_elements_per_patch,
      max_elements_per_dg_patch,
      number_of_partitions};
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
      bool subcell_enabled_at_external_boundary, bool dg_patches,        \
      const std::optional<size_t>& max_elements_per_patch,               \
      const std::vector<std::unordered_set<Direction<DIM(data)>>>&       \
          dg_patch_external_boundaries,                                  \
      const std::optional<size_t>& max_elements_per_dg_patch,            \
      size_t number_of_partitions);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace evolution::dg::subcell::patches
