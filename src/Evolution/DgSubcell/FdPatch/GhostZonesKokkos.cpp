// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DgSubcell/FdPatch/GhostZonesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "Domain/Block.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Domain/Structure/OrientationMapHelpers.hpp"
#include "Domain/Structure/Side.hpp"
#include "Evolution/DgSubcell/GhostZoneLogicalCoordinates.hpp"
#include "Evolution/DgSubcell/Matrices.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/SetInterpolators.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/FiniteDifference/TransfersKokkos.hpp"
#include "NumericalAlgorithms/FiniteDifference/VolumeViewKokkos.hpp"
#include "NumericalAlgorithms/Interpolation/IrregularInterpolant.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Parity.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Literals.hpp"

namespace evolution::dg::subcell::fd_patch {
namespace {
// The projection of the volume data of a DG neighbor in `direction` onto the
// ghost zone, as a dense matrix. The same dimension-by-dimension projection as
// in `insert_or_update_neighbor_volume_data_impl`.
}  // namespace

template <size_t Dim>
std::vector<size_t> cells_for_neighbor_ghost_zone(
    const Index<Dim>& extents, const size_t ghost_width,
    const Direction<Dim>& direction,
    const OrientationMap<Dim>& orientation_of_neighbor) {
  const size_t dimension = direction.dimension();
  const size_t first =
      direction.side() == Side::Lower ? 0 : extents[dimension] - ghost_width;
  auto slab =
      ::fd::device::slab_points(extents, dimension, first, first + ghost_width);
  if (orientation_of_neighbor.is_aligned()) {
    return slab;
  }
  // Reorient the positions of the cells in the slab, as the data would be
  Index<Dim> slab_extents = extents;
  slab_extents[dimension] = ghost_width;
  DataVector positions(slab.size());
  std::iota(positions.begin(), positions.end(), 0.0);
  const DataVector oriented_positions =
      orient_variables(positions, slab_extents, orientation_of_neighbor);
  std::vector<size_t> result(slab.size());
  for (size_t i = 0; i < result.size(); ++i) {
    result[i] = slab[static_cast<size_t>(oriented_positions[i])];
  }
  return result;
}

template <size_t Dim>
GhostZones<Dim>::GhostZones(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Element<Dim>>& elements,
    const std::vector<
        DirectionalIdMap<Dim, std::optional<intrp::Irregular<Dim>>>>&
        fd_to_neighbor_fd_interpolants,
    const evolution::patches::PatchTable<Dim>& patch_table, const size_t patch,
    const size_t ghost_width, const size_t number_of_variables,
    const PatchLayout layout)
    : GhostZones(
          exec, elements, fd_to_neighbor_fd_interpolants, patch_table, patch,
          ghost_width,
          {GhostVariablesPart{.number_of_variables = number_of_variables,
                              .variables_per_element = number_of_variables,
                              .layout = layout}}) {}

template <size_t Dim>
GhostZones<Dim>::GhostZones(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::vector<Element<Dim>>& elements,
    const std::vector<
        DirectionalIdMap<Dim, std::optional<intrp::Irregular<Dim>>>>&
        fd_to_neighbor_fd_interpolants,
    const evolution::patches::PatchTable<Dim>& patch_table, const size_t patch,
    const size_t ghost_width, std::vector<GhostVariablesPart> parts)
    : number_of_elements_(elements.size()),
      subcell_extents_(
          fd::mesh(patch_table.dg_mesh(patch),
                   evolution::dg::auto_number_of_subcell_points_coefficients)
              .extents()),
      ghost_width_(ghost_width),
      parts_(std::move(parts)),
      from_patch_(parts_.size()),
      to_external_(parts_.size()) {
  for (const GhostVariablesPart& part : parts_) {
    if (part.first_variable + part.number_of_variables >
        part.variables_per_element) {
      ERROR("A part of the ghost variables reads the variables "
            << part.first_variable << " to "
            << part.first_variable + part.number_of_variables
            << " (exclusive) of a batch with " << part.variables_per_element
            << " variables per element");
    }
    first_variables_.push_back(number_of_variables_);
    number_of_variables_ += part.number_of_variables;
  }
  const auto& element_ids = patch_table.element_ids(patch);
  const Mesh<Dim>& dg_mesh = patch_table.dg_mesh(patch);
  if (elements.size() != element_ids.size()) {
    ERROR("Got " << elements.size() << " elements for patch " << patch
                 << ", which has " << element_ids.size() << " elements");
  }
  if (fd_to_neighbor_fd_interpolants.size() != elements.size()) {
    ERROR("Got the interpolants of " << fd_to_neighbor_fd_interpolants.size()
                                     << " elements for the " << elements.size()
                                     << " elements of patch " << patch);
  }
  const size_t number_of_cells = subcell_extents_.product();
  size_t number_of_padded_cells = 1;
  for (size_t d = 0; d < Dim; ++d) {
    if (subcell_extents_[d] < ghost_width) {
      ERROR("The ghost zones of width "
            << ghost_width << " are wider than the " << subcell_extents_[d]
            << " cells of the elements of patch " << patch << " in dimension "
            << d);
    }
    number_of_padded_cells *= subcell_extents_[d] + 2 * ghost_width;
  }
  const size_t padded_element_stride =
      number_of_variables_ * number_of_padded_cells;

  std::vector<size_t> unpadded_points(number_of_cells);
  std::iota(unpadded_points.begin(), unpadded_points.end(), 0_st);
  const auto padded_points =
      ::fd::device::padded_interior_points(subcell_extents_, ghost_width);

  for (size_t slot = 0; slot < elements.size(); ++slot) {
    const Element<Dim>& element = elements[slot];
    if (element.id() != element_ids[slot]) {
      ERROR("Element " << element.id() << " is in slot " << slot
                       << " but the slot of patch " << patch << " is element "
                       << element_ids[slot]);
    }
    if (not element.external_boundaries().empty()) {
      ERROR("FD patches don't support external boundaries yet, but element "
            << element.id() << " has external boundaries in the directions "
            << element.external_boundaries()
            << ". Only periodic boundaries are supported.");
    }
    for (size_t part = 0; part < parts_.size(); ++part) {
      if (parts_[part].fill_interior) {
        from_patch_[part].add_copy(
            source_offset(part, slot), source_strides(part).component,
            slot * padded_element_stride +
                first_variables_[part] * number_of_padded_cells,
            number_of_padded_cells, unpadded_points, padded_points);
      }
    }

    for (const auto& direction : Direction<Dim>::all_directions()) {
      const auto& neighbors = element.neighbors().at(direction);
      if (neighbors.size() != 1) {
        ERROR("FD patches need conforming elements, but element "
              << element.id() << " has " << neighbors.size()
              << " neighbors in direction " << direction);
      }
      const ElementId<Dim>& neighbor_id = *neighbors.ids().begin();
      const auto& location = patch_table.location(neighbor_id);
      const size_t dimension = direction.dimension();
      const bool upper = direction.side() == Side::Upper;
      const auto ghost_zone_points = ::fd::device::padded_ghost_zone_points(
          subcell_extents_, ghost_width, dimension, upper);
      if (location.patch != patch) {
        // DG neighbors (of DG patches) send their volume data
        add_external_face(
            element, slot, number_of_padded_cells, direction, neighbor_id,
            patch_table.method(location.patch) ==
                evolution::patches::Method::DiscontinuousGalerkin,
            ghost_zone_points, dg_mesh, fd_to_neighbor_fd_interpolants[slot]);
        continue;
      }
      // The cells of the neighbor next to the shared face, in the order of the
      // ghost zone. The neighbor has the same subcell extents (all elements of
      // the patch have the same mesh), and if it is in another block, its
      // cells line up with the ghost cells (see
      // `check_cells_coincide_across_blocks`).
      const auto& orientation = neighbors.orientation(neighbor_id);
      const auto source_points = cells_for_neighbor_ghost_zone(
          subcell_extents_, ghost_width, orientation(direction.opposite()),
          orientation.inverse_map());
      for (size_t part = 0; part < parts_.size(); ++part) {
        from_patch_[part].add_copy(
            source_offset(part, location.slot), source_strides(part).component,
            slot * padded_element_stride +
                first_variables_[part] * number_of_padded_cells,
            number_of_padded_cells, source_points, ghost_zone_points);
      }
    }
  }
  for (size_t part = 0; part < parts_.size(); ++part) {
    from_patch_[part].copy_to_device(exec);
    to_external_[part].copy_to_device(exec);
  }
  from_external_.copy_to_device(exec);
  copy_dg_projections_to_device(exec);
}

template <size_t Dim>
void GhostZones<Dim>::add_dg_projection(
    const Mesh<Dim>& dg_mesh, const Direction<Dim>& direction,
    const std::vector<size_t>& ghost_zone_points) {
  DgProjections& projections = dg_projections_;
  const size_t index =
      2 * direction.dimension() + (direction.side() == Side::Upper ? 1 : 0);
  projections.face_directions.push_back(static_cast<uint32_t>(index));
  for (size_t d = 0; d < Dim; ++d) {
    if (not projections.data_offsets.empty() and
        gsl::at(projections.source_extents, d) != dg_mesh.extents(d)) {
      ERROR("The DG neighbors of an FD patch must have the same mesh, but got "
            << dg_mesh << " after a mesh with "
            << gsl::at(projections.source_extents, d) << " points in dimension "
            << d);
    }
    gsl::at(projections.source_extents, d) = dg_mesh.extents(d);
  }
  if (not projections.ghost_points[index].empty()) {
    return;
  }
  // The projection onto the cells next to the face in the dimension of the
  // direction, and onto all cells in the others, as the dense projection of
  // the volume onto the subcells sliced to the ghost zone
  size_t ghost_points = 1;
  for (size_t d = 0; d < 3; ++d) {
    Matrix matrix{1, 1, 1.0};
    if (d < Dim) {
      matrix = d == direction.dimension()
                   ? fd::projection_matrix(dg_mesh.slice_through(d),
                                           subcell_extents_[d], ghost_width_,
                                           direction.opposite().side(),
                                           Spectral::Parity::Uninitialized)
                   : fd::projection_matrix(dg_mesh.slice_through(d),
                                           subcell_extents_[d],
                                           Spectral::Quadrature::CellCentered,
                                           Spectral::Parity::Uninitialized);
    }
    projections.matrix_offsets[3 * index + d] = projections.matrices.size();
    projections.matrix_rows[3 * index + d] = matrix.rows();
    for (size_t row = 0; row < matrix.rows(); ++row) {
      for (size_t column = 0; column < matrix.columns(); ++column) {
        projections.matrices.push_back(matrix(row, column));
      }
    }
    ghost_points *= matrix.rows();
  }
  if (ghost_points != ghost_zone_points.size()) {
    ERROR("The projection onto the ghost zone in direction "
          << direction << " has " << ghost_points << " points instead of "
          << ghost_zone_points.size());
  }
  projections.max_ghost_points =
      std::max(projections.max_ghost_points, ghost_points);
  for (const size_t point : ghost_zone_points) {
    projections.ghost_points[index].push_back(static_cast<uint32_t>(point));
  }
}

template <size_t Dim>
void GhostZones<Dim>::copy_dg_projections_to_device(
    const Kokkos::DefaultExecutionSpace& exec) {
  DgProjections& projections = dg_projections_;
  const std::string label{"GhostZones DG projections"};
  const auto to_device = [&exec,
                          &label]<typename T>(const std::vector<T>& values) {
    Kokkos::View<T*> result{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, label),
        values.size()};
    Kokkos::deep_copy(
        exec, result,
        Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>{
            values.data(), values.size()});
    return result;
  };

  // The ghost points of each direction at `index * max_ghost_points`
  std::vector<uint32_t> ghost_points(6 * projections.max_ghost_points, 0);
  for (size_t index = 0; index < 6; ++index) {
    std::copy(projections.ghost_points[index].begin(),
              projections.ghost_points[index].end(),
              ghost_points.begin() + static_cast<std::ptrdiff_t>(
                                         index * projections.max_ghost_points));
  }
  projections.device_face_directions = to_device(projections.face_directions);
  projections.device_data_offsets = to_device(projections.data_offsets);
  projections.device_padded_offsets = to_device(projections.padded_offsets);
  projections.device_matrix_offsets = to_device(projections.matrix_offsets);
  projections.device_matrix_rows = to_device(projections.matrix_rows);
  projections.device_matrices = to_device(projections.matrices);
  projections.device_ghost_points = to_device(ghost_points);
  // The host vectors must stay valid until the copies are done
  exec.fence("GhostZones DG projections");
}

template <size_t Dim>
size_t GhostZones<Dim>::source_offset(const size_t part,
                                      const size_t slot) const {
  const auto strides = source_strides(part);
  return slot * strides.element +
         parts_[part].first_variable * strides.component;
}

template <size_t Dim>
PatchVariables_detail::Strides GhostZones<Dim>::source_strides(
    const size_t part) const {
  const GhostVariablesPart& source = parts_[part];
  return PatchVariables_detail::strides(
      source.layout, subcell_extents_.product(), source.variables_per_element,
      number_of_elements_);
}

template <size_t Dim>
void GhostZones<Dim>::check_ghost_variables(
    const std::vector<Kokkos::View<const double*>>& ghost_variables) const {
  if (ghost_variables.size() != parts_.size()) {
    ERROR("Got " << ghost_variables.size()
                 << " batches of ghost variables, but the ghost variables are "
                    "read in "
                 << parts_.size() << " parts");
  }
#ifdef SPECTRE_DEBUG
  for (size_t part = 0; part < parts_.size(); ++part) {
    ASSERT(ghost_variables[part].extent(0) == source_strides(part).span,
           "The ghost variables of part "
               << part << " span " << ghost_variables[part].extent(0)
               << " values but expected " << source_strides(part).span);
  }
#endif  // SPECTRE_DEBUG
}

template <size_t Dim>
void GhostZones<Dim>::add_external_face(
    const Element<Dim>& element, const size_t slot,
    const size_t number_of_padded_cells, const Direction<Dim>& direction,
    const ElementId<Dim>& neighbor_id, const bool neighbor_is_dg,
    const std::vector<size_t>& ghost_zone_points, const Mesh<Dim>& dg_mesh,
    const DirectionalIdMap<Dim, std::optional<intrp::Irregular<Dim>>>&
        fd_to_neighbor_fd_interpolants) {
  const size_t number_of_ghost_points = ghost_zone_points.size();
  const size_t padded_element_offset =
      slot * number_of_variables_ * number_of_padded_cells;
  ExternalFace face{
      .slot = slot,
      .direction = direction,
      .neighbor = neighbor_id,
      .direction_from_neighbor = element.neighbors().at(direction).orientation(
          neighbor_id)(direction.opposite()),
      .neighbor_is_dg = neighbor_is_dg,
      .data_offset = external_data_size_,
      .data_size = number_of_variables_ * (neighbor_is_dg
                                               ? dg_mesh.number_of_grid_points()
                                               : number_of_ghost_points),
      .send_offset = send_data_size_,
      .send_size = number_of_variables_ * number_of_ghost_points};
  if (neighbor_is_dg) {
    if (neighbor_id.block_id() != element.id().block_id()) {
      ERROR(
          "FD patches don't support DG neighbors in other blocks yet, but "
          "element "
          << element.id() << " has the DG neighbor " << neighbor_id
          << " in direction " << direction);
    }
    if (dg_mesh.basis(0) == Spectral::Basis::ZernikeB1) {
      ERROR("FD patches don't support projecting DG data with the basis "
            << dg_mesh.basis(0) << " onto ghost zones");
    }
    // Projected in `fill_from_external`
    add_dg_projection(dg_mesh, direction, ghost_zone_points);
    dg_projections_.data_offsets.push_back(face.data_offset);
    dg_projections_.padded_offsets.push_back(padded_element_offset);
    dg_projections_.number_of_padded_cells = number_of_padded_cells;
  } else {
    std::vector<size_t> received_points(number_of_ghost_points);
    std::iota(received_points.begin(), received_points.end(), 0_st);
    from_external_.add_copy(face.data_offset, number_of_ghost_points,
                            padded_element_offset, number_of_padded_cells,
                            received_points, ghost_zone_points);
  }
  external_data_size_ += face.data_size;

  // The ghost data to send, as in `slice_data`
  std::vector<size_t> sent_points(number_of_ghost_points);
  std::iota(sent_points.begin(), sent_points.end(), 0_st);
  if (const auto interpolant = fd_to_neighbor_fd_interpolants.find(
          DirectionalId<Dim>{direction, neighbor_id});
      interpolant != fd_to_neighbor_fd_interpolants.end()) {
    if (interpolant->second.has_value()) {
      for (size_t part = 0; part < parts_.size(); ++part) {
        to_external_[part].add_matrix(
            source_offset(part, slot), source_strides(part).component,
            face.send_offset + first_variables_[part] * number_of_ghost_points,
            number_of_ghost_points, interpolant->second->matrix(), sent_points);
      }
    }
  } else {
    // The cells next to the face, in the order of the ghost zone of the
    // neighbor
    const auto source_points = cells_for_neighbor_ghost_zone(
        subcell_extents_, ghost_width_, direction,
        element.neighbors().at(direction).orientation(neighbor_id));
    for (size_t part = 0; part < parts_.size(); ++part) {
      to_external_[part].add_copy(
          source_offset(part, slot), source_strides(part).component,
          face.send_offset + first_variables_[part] * number_of_ghost_points,
          number_of_ghost_points, source_points, sent_points);
    }
  }
  send_data_size_ += face.send_size;
  external_faces_.push_back(std::move(face));
}

template <size_t Dim>
void GhostZones<Dim>::fill_from_patch(
    const Kokkos::DefaultExecutionSpace& exec,
    const ::fd::device::VolumeView& padded_vars,
    const Kokkos::View<const double*>& ghost_variables) const {
  fill_from_patch(exec, padded_vars,
                  std::vector<Kokkos::View<const double*>>{ghost_variables});
}

template <size_t Dim>
void GhostZones<Dim>::fill_from_patch(
    const Kokkos::DefaultExecutionSpace& exec,
    const ::fd::device::VolumeView& padded_vars,
    const std::vector<Kokkos::View<const double*>>& ghost_variables) const {
  ASSERT(padded_vars.extent(0) == number_of_elements_ and
             padded_vars.extent(1) == number_of_variables_ and
             ::fd::device::detail::ghost_width(padded_vars, subcell_extents_) ==
                 ghost_width_,
         "The padded view has "
             << padded_vars.extent(0) << " elements and "
             << padded_vars.extent(1) << " variables but the patch has "
             << number_of_elements_ << " elements and " << number_of_variables_
             << " variables");
  check_ghost_variables(ghost_variables);
  for (size_t part = 0; part < parts_.size(); ++part) {
    from_patch_[part].apply(
        exec, Kokkos::View<double*>(padded_vars.data(), padded_vars.span()),
        ghost_variables[part], parts_[part].number_of_variables);
  }
}

template <size_t Dim>
void GhostZones<Dim>::fill_from_external(
    const Kokkos::DefaultExecutionSpace& exec,
    const ::fd::device::VolumeView& padded_vars,
    const Kokkos::View<const double*>& external_data) const {
  ASSERT(padded_vars.extent(0) == number_of_elements_ and
             padded_vars.extent(1) == number_of_variables_ and
             ::fd::device::detail::ghost_width(padded_vars, subcell_extents_) ==
                 ghost_width_,
         "The padded view has "
             << padded_vars.extent(0) << " elements and "
             << padded_vars.extent(1) << " variables but the patch has "
             << number_of_elements_ << " elements and " << number_of_variables_
             << " variables");
  ASSERT(external_data.extent(0) == external_data_size_,
         "The external data has " << external_data.extent(0)
                                  << " values but expected "
                                  << external_data_size_);
  const Kokkos::View<double*> padded_data(padded_vars.data(),
                                          padded_vars.span());
  from_external_.apply(exec, padded_data, external_data, number_of_variables_);

  // The volume data of the DG neighbors projected onto the ghost zones, one
  // dimension at a time (as `fd::project` does on the host), with a team for
  // each variable of each face and the stages in scratch memory
  const DgProjections& projections = dg_projections_;
  const size_t number_of_faces = projections.device_data_offsets.extent(0);
  if (number_of_faces == 0) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "fd_patch::GhostZones::project_dg_neighbors"};
  const size_t n0 = projections.source_extents[0];
  const size_t n1 = projections.source_extents[1];
  const size_t n2 = projections.source_extents[2];
  const size_t source_points = n0 * n1 * n2;
  size_t max_rows_0 = 1;
  size_t max_rows_1 = 1;
  for (size_t index = 0; index < 6; ++index) {
    max_rows_0 = std::max(max_rows_0, projections.matrix_rows[3 * index]);
    max_rows_1 = std::max(max_rows_1, projections.matrix_rows[3 * index + 1]);
  }
  // The source, then the results of the first and of the second dimension
  const size_t first_stage = source_points;
  const size_t second_stage = first_stage + max_rows_0 * n1 * n2;
  const size_t scratch_points = second_stage + max_rows_0 * max_rows_1 * n2;
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using ScratchView =
      Kokkos::View<double*, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  TeamPolicy policy{exec,
                    static_cast<int>(number_of_faces * number_of_variables_),
                    Kokkos::AUTO};
  policy.set_scratch_size(
      0, Kokkos::PerTeam(ScratchView::shmem_size(scratch_points)));
  const size_t number_of_variables = number_of_variables_;
  const size_t number_of_padded_cells = projections.number_of_padded_cells;
  const size_t max_ghost_points = projections.max_ghost_points;
  const auto face_directions = projections.device_face_directions;
  const auto data_offsets = projections.device_data_offsets;
  const auto padded_offsets = projections.device_padded_offsets;
  const auto matrix_offsets = projections.device_matrix_offsets;
  const auto matrix_rows = projections.device_matrix_rows;
  const auto matrices = projections.device_matrices;
  const auto ghost_points = projections.device_ghost_points;
  Kokkos::parallel_for(
      "fd_patch::GhostZones::project_dg_neighbors", policy,
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const auto league_rank = static_cast<size_t>(team.league_rank());
        const size_t face = league_rank / number_of_variables;
        const size_t variable = league_rank % number_of_variables;
        const size_t index = face_directions(face);
        const size_t r0 = matrix_rows(3 * index);
        const size_t r1 = matrix_rows(3 * index + 1);
        const size_t r2 = matrix_rows(3 * index + 2);
        const size_t m0 = matrix_offsets(3 * index);
        const size_t m1 = matrix_offsets(3 * index + 1);
        const size_t m2 = matrix_offsets(3 * index + 2);
        const ScratchView scratch{team.team_scratch(0), scratch_points};
        const size_t source = data_offsets(face) + variable * source_points;
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, source_points),
            [&](const size_t p) { scratch(p) = external_data(source + p); });
        team.team_barrier();
        // The first dimension: (i0, j1, j2) from (j0, j1, j2)
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, r0 * n1 * n2), [&](const size_t i) {
              const size_t i0 = i % r0;
              const size_t j12 = i / r0;
              double sum = 0.0;
              for (size_t j0 = 0; j0 < n0; ++j0) {
                sum += matrices(m0 + i0 * n0 + j0) * scratch(j0 + n0 * j12);
              }
              scratch(first_stage + i) = sum;
            });
        team.team_barrier();
        // The second dimension: (i0, i1, j2) from (i0, j1, j2)
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, r0 * r1 * n2), [&](const size_t i) {
              const size_t i0 = i % r0;
              const size_t i1 = (i / r0) % r1;
              const size_t j2 = i / (r0 * r1);
              double sum = 0.0;
              for (size_t j1 = 0; j1 < n1; ++j1) {
                sum += matrices(m1 + i1 * n1 + j1) *
                       scratch(first_stage + i0 + r0 * (j1 + n1 * j2));
              }
              scratch(second_stage + i) = sum;
            });
        team.team_barrier();
        // The third dimension, into the ghost zone
        const size_t destination =
            padded_offsets(face) + variable * number_of_padded_cells;
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, r0 * r1 * r2), [&](const size_t i) {
              const size_t i01 = i % (r0 * r1);
              const size_t i2 = i / (r0 * r1);
              double sum = 0.0;
              for (size_t j2 = 0; j2 < n2; ++j2) {
                sum += matrices(m2 + i2 * n2 + j2) *
                       scratch(second_stage + i01 + r0 * r1 * j2);
              }
              padded_data(destination +
                          ghost_points(index * max_ghost_points + i)) = sum;
            });
      });
}

template <size_t Dim>
void GhostZones<Dim>::slice_for_external(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double*>& send_data,
    const Kokkos::View<const double*>& ghost_variables) const {
  slice_for_external(exec, send_data,
                     std::vector<Kokkos::View<const double*>>{ghost_variables});
}

template <size_t Dim>
void GhostZones<Dim>::slice_for_external(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double*>& send_data,
    const std::vector<Kokkos::View<const double*>>& ghost_variables) const {
  ASSERT(send_data.extent(0) == send_data_size_,
         "The send buffer has " << send_data.extent(0)
                                << " values but expected " << send_data_size_);
  check_ghost_variables(ghost_variables);
  for (size_t part = 0; part < parts_.size(); ++part) {
    to_external_[part].apply(exec, send_data, ghost_variables[part],
                             parts_[part].number_of_variables);
  }
}

template <size_t Dim>
void check_cells_coincide_across_blocks(
    const Domain<Dim>& domain, const std::vector<Element<Dim>>& elements,
    const evolution::patches::PatchTable<Dim>& patch_table, const size_t patch,
    const size_t ghost_width) {
  const Mesh<Dim> subcell_mesh =
      fd::mesh(patch_table.dg_mesh(patch),
               evolution::dg::auto_number_of_subcell_points_coefficients);
  const auto logical_coords = logical_coordinates(subcell_mesh);
  for (const Element<Dim>& element : elements) {
    const ElementMap<Dim, Frame::Grid> element_map{
        element.id(), domain.blocks()[element.id().block_id()]};
    for (const auto& [direction, neighbors] : element.neighbors()) {
      for (const ElementId<Dim>& neighbor_id : neighbors.ids()) {
        if (neighbor_id.block_id() == element.id().block_id()) {
          continue;
        }
        const auto& orientation = neighbors.orientation(neighbor_id);
        // The neighbor's mesh, also in DG patches with several meshes
        const auto& neighbor_location = patch_table.location(neighbor_id);
        const Mesh<Dim> neighbor_subcell_mesh =
            fd::mesh(patch_table.dg_mesh(neighbor_location.patch,
                                         neighbor_location.slot),
                     evolution::dg::auto_number_of_subcell_points_coefficients);
        if (neighbor_subcell_mesh != subcell_mesh) {
          ERROR(
              "FD patches need the same subcell mesh across block "
              "boundaries, but element "
              << element.id() << " has " << subcell_mesh << " and its neighbor "
              << neighbor_id << " has " << neighbor_subcell_mesh);
        }
        const ElementMap<Dim, Frame::Grid> neighbor_map{
            neighbor_id, domain.blocks()[neighbor_id.block_id()]};
        // The ghost cells of the element, and the cells of the neighbor that
        // are copied into them, in the same order
        const auto ghost_cells = element_map(fd::ghost_zone_logical_coordinates(
            subcell_mesh, ghost_width, direction));
        const auto neighbor_points = cells_for_neighbor_ghost_zone(
            subcell_mesh.extents(), ghost_width,
            orientation(direction.opposite()), orientation.inverse_map());
        tnsr::I<DataVector, Dim, Frame::ElementLogical> neighbor_logical_coords{
            neighbor_points.size()};
        for (size_t d = 0; d < Dim; ++d) {
          for (size_t i = 0; i < neighbor_points.size(); ++i) {
            neighbor_logical_coords.get(d)[i] =
                logical_coords.get(d)[neighbor_points[i]];
          }
        }
        const auto neighbor_cells = neighbor_map(neighbor_logical_coords);
        const auto offset = SetInterpolators_detail::periodic_offset(
            element.id(), neighbor_id, direction, orientation, element_map,
            neighbor_map);
        for (size_t d = 0; d < Dim; ++d) {
          const DataVector difference =
              ghost_cells.get(d) - neighbor_cells.get(d) - gsl::at(offset, d);
          const double scale = std::max(1.0, max(abs(ghost_cells.get(d))));
          if (max(abs(difference)) > 1.0e-10 * scale) {
            ERROR("The cells of the neighbor "
                  << neighbor_id << " of element " << element.id()
                  << " in direction " << direction
                  << " don't line up with its ghost cells (by up to "
                  << max(abs(difference)) << " in dimension " << d
                  << "), so the ghost data would have to be interpolated "
                     "between the blocks, which FD patches don't support "
                     "yet.");
          }
        }
      }
    }
  }
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data)                                      \
  template std::vector<size_t> cells_for_neighbor_ghost_zone(       \
      const Index<DIM(data)>& extents, size_t ghost_width,          \
      const Direction<DIM(data)>& direction,                        \
      const OrientationMap<DIM(data)>& orientation_of_neighbor);    \
  template class GhostZones<DIM(data)>;                             \
  template void check_cells_coincide_across_blocks(                 \
      const Domain<DIM(data)>& domain,                              \
      const std::vector<Element<DIM(data)>>& elements,              \
      const evolution::patches::PatchTable<DIM(data)>& patch_table, \
      size_t patch, size_t ghost_width);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace evolution::dg::subcell::fd_patch
#endif  // SPECTRE_KOKKOS
