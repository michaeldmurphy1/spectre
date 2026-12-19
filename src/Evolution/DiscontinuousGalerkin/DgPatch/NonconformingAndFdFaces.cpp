// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingAndFdFaces.hpp"

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

#include "DataStructures/Matrix.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/Mortars.hpp"
#include "Evolution/DiscontinuousGalerkin/InterfaceDataPolicy.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarInfo.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/MortarHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Projection.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"

namespace evolution::dg::dg_patch {
NonconformingAndFdFaces::NonconformingAndFdFaces(
    const Domain<3>& domain,
    const evolution::patches::PatchTable<3>& patch_table,
    const std::vector<Element<3>>& elements,
    const std::vector<Mesh<3>>& slot_meshes,
    const std::vector<std::pair<size_t, Direction<3>>>& faces,
    const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
    const std::vector<std::array<size_t, 3>>& initial_extents,
    const Spectral::Quadrature quadrature) {
  const Spectral::Basis i1_basis{Spectral::Basis::Legendre};
  const auto is_fd = [&patch_table](const ElementId<3>& id) {
    return patch_table.method(patch_table.location(id).patch) ==
           evolution::patches::Method::FiniteDifference;
  };
  faces_.reserve(faces.size());
  for (const auto& [slot, direction] : faces) {
    const Element<3>& element = elements[slot];
    const Mesh<3>& mesh = slot_meshes.at(slot);
    if (element.external_boundaries().contains(direction)) {
      ERROR("The element " << element.id()
                           << " has an external boundary in the direction "
                           << direction
                           << ", which isn't a face with FD or non-conforming "
                              "neighbors");
    }
    const auto& neighbors = element.neighbors().at(direction);
    const ElementId<3>& neighbor = *neighbors.begin();
    Face& face = faces_.emplace_back();
    if (neighbors.size() > 1 and not neighbors.are_conforming()) {
      face.kind = Kind::AveragesNeighbors;
      if (alg::any_of(neighbors, is_fd)) {
        ERROR(
            "DG patches don't support FD neighbors of a face with several "
            "non-conforming neighbors, as the face of the element "
            << element.id() << " in the direction " << direction << " has");
      }
      continue;
    }
    // The neighbor meshes and the mortars of the element, as
    // `Initialization::Domain` and `Initialization::Mortars` set them up
    ::dg::MortarMap<3, Mesh<3>> neighbor_meshes{};
    for (const auto& [neighbor_direction, direction_neighbors] :
         element.neighbors()) {
      for (const auto& direction_neighbor : direction_neighbors) {
        const auto& neighbor_block =
            domain.blocks()[direction_neighbor.block_id()];
        if (direction_neighbors.are_conforming()) {
          neighbor_meshes.emplace(
              DirectionalId<3>{neighbor_direction, direction_neighbor},
              direction_neighbors.orientation(direction_neighbor)
                  .inverse_map()(::domain::create_initial_mesh(
                      initial_extents, neighbor_block, direction_neighbor,
                      i1_basis, quadrature)));
        } else if (element.face_types().at(neighbor_direction) ==
                   ::domain::FaceType::SingleNonconforming) {
          neighbor_meshes.emplace(
              DirectionalId<3>{neighbor_direction, direction_neighbor},
              ::domain::create_initial_mesh(initial_extents, neighbor_block,
                                            direction_neighbor, i1_basis,
                                            quadrature));
        }
      }
    }
    auto mortar_infos = evolution::dg::Initialization::detail::mortar_infos(
        domain, element, mesh, neighbor_meshes, LtsMode::Off);
    const DirectionalId<3> mortar_id{direction, neighbor};
    MortarInfo<3>& info = mortar_infos.at(mortar_id);
    if (info.time_stepping_policy() != LtsMode::Off) {
      ERROR("DG patches only support global time stepping, but the mortar "
            << mortar_id << " has the time stepping policy "
            << info.time_stepping_policy());
    }
    if (is_fd(neighbor)) {
      const auto mortar_meshes =
          std::get<0>(evolution::dg::Initialization::detail::mortars_apply_impl(
              element, TimeStepId{}, mesh, neighbor_meshes));
      if (neighbors.size() != 1 or
          info.interface_data_policy() != InterfaceDataPolicy::CopyProject or
          Spectral::needs_projection(mesh.on_interface(direction.dimension()),
                                     mortar_meshes.at(mortar_id),
                                     info.mortar_size())) {
        ERROR(
            "DG patches only support FD neighbors that are the only neighbor"
            " of a face, aligned and with the same mesh, but the element "
            << element.id() << " has the FD neighbor " << neighbor
            << " in the direction " << direction);
      }
      face.kind = Kind::FdNeighbor;
      continue;
    }
    if (info.interface_data_policy() !=
        InterfaceDataPolicy::NonconformingSelfInterpolates) {
      ERROR("DG patches don't support the neighbor "
            << neighbor << " of the element " << element.id()
            << " in the direction " << direction
            << " with the interface data policy "
            << info.interface_data_policy()
            << " (e.g. a conforming neighbor with other bases on the face)");
    }
    face.kind = Kind::InterpolatesNeighbor;
    // The neighbor's face in the direction of this element
    const Element<3> neighbor_element = ::domain::create_initial_element(
        neighbor, domain.blocks(), initial_refinement_levels);
    face.neighbor_interpolates =
        neighbor_element.neighbors()
            .at(neighbors.orientation(neighbor)(direction.opposite()))
            .size() == 1;
    face.info = std::move(info);
  }
}

const MortarInfo<3>& NonconformingAndFdFaces::interpolating_info(
    const size_t f) const {
  if (not interpolates_neighbor(f)) {
    ERROR("The face " << f << " doesn't interpolate its neighbor's data");
  }
  return faces_[f].info.value();
}

const Matrix& NonconformingAndFdFaces::interpolation_matrix(
    const size_t f) const {
  return interpolating_info(f).interpolator()->neighbor_to_host_matrix();
}

const Matrix& NonconformingAndFdFaces::matrix_to_neighbor(
    const size_t f) const {
  return interpolating_info(f).interpolator()->host_to_neighbor_matrix();
}

const std::vector<size_t>& NonconformingAndFdFaces::neighbor_points(
    const size_t f) const {
  return interpolating_info(f)
      .interpolator()
      ->interpolated_neighbor_data_offsets();
}
}  // namespace evolution::dg::dg_patch
