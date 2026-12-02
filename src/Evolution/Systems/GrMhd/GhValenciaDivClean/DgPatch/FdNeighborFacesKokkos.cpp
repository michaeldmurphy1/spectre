// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/FdNeighborFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "DataStructures/ApplyMatrices.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Slice.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/Side.hpp"
#include "Evolution/DgSubcell/GhostData.hpp"
#include "Evolution/DgSubcell/Matrices.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/NeighborPackagedData.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/PrimitiveGhostData.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Tags.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Parity.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeArray.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
Kokkos::View<size_t*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                                const std::vector<size_t>& values,
                                const std::string& name) {
  const Kokkos::View<size_t*> result{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, name),
      values.size()};
  const Kokkos::View<const size_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
      host{values.data(), values.size()};
  Kokkos::deep_copy(exec, result, host);
  return result;
}
}  // namespace

FdNeighborFaces::FdNeighborFaces(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::dg::dg_patch::DgPatchElements& elements,
    const std::vector<Face>& faces, const size_t number_of_rdmp_values,
    const Reconstructor& reconstructor,
    const evolution::dg::subcell::fd::ReconstructionMethod
        reconstruction_method,
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere)
    : dg_mesh_(elements.dg_mesh()),
      elements_(elements.elements()),
      number_of_rdmp_values_(number_of_rdmp_values),
      reconstructor_(reconstructor.get_clone()),
      reconstruction_method_(reconstruction_method),
      fix_to_atmosphere_(fix_to_atmosphere),
      face_directions_(elements.face_directions()),
      faces_(faces) {
  if (faces_.empty()) {
    return;
  }
  const size_t number_of_points = dg_mesh_.number_of_grid_points();
  std::vector<std::optional<size_t>> index_of_slot(elements_.size());
  std::vector<std::vector<size_t>> slots_in_direction(face_directions_.size());
  for (size_t i = 0; i < faces_.size(); ++i) {
    const Face& face = faces_[i];
    if (face.slot >= elements_.size() or face.face >= face_directions_.size()) {
      ERROR("The face " << i << " with an FD neighbor is in slot " << face.slot
                        << " and direction " << face.face << ", but the patch "
                        << "has " << elements_.size() << " elements and "
                        << face_directions_.size() << " face directions");
    }
    if (not index_of_slot[face.slot].has_value()) {
      index_of_slot[face.slot] = host_slots_.size();
      host_slots_.push_back(face.slot);
      faces_of_slot_.emplace_back();
    }
    faces_of_slot_[*index_of_slot[face.slot]].push_back(i);
    index_in_direction_.push_back(slots_in_direction[face.face].size());
    slots_in_direction[face.face].push_back(face.slot);
  }
  slots_ = to_device(exec, host_slots_, "DG patch FD neighbor slots");
  const size_t number_of_slots = host_slots_.size();
  evolved_ = PatchVariables<subcell::evolved_tags_on_device, PinnedSpace>{
      exec, number_of_points, number_of_slots};
  primitives_ = PatchVariables<hydro::grmhd_tags<DataVector>, PinnedSpace>{
      exec, number_of_points, number_of_slots};
  gammas_ = PatchVariables<VolumeTermsOnDevice::gamma_tags, PinnedSpace>{
      exec, number_of_points, number_of_slots};
  geometry_ = PatchVariables<geometry_tags, PinnedSpace>{exec, number_of_points,
                                                         number_of_slots};
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    if (slots_in_direction[face].empty()) {
      slots_in_direction_.emplace_back();
      normals_.emplace_back();
      continue;
    }
    slots_in_direction_.push_back(to_device(exec, slots_in_direction[face],
                                            "DG patch FD neighbor faces"));
    normals_.emplace_back(
        exec,
        dg_mesh_.slice_away(face_directions_[face].dimension())
            .number_of_grid_points(),
        slots_in_direction[face].size());
  }
  // For each face direction, the projection to the subcells next to the face
  // in the normal dimension (the rows of the projection to all subcells), and
  // the subcell mesh of those cells
  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(
      dg_mesh_, evolution::dg::auto_number_of_subcell_points_coefficients);
  const size_t ghost_zone_size = reconstructor_->ghost_zone_size();
  for (const Direction<3>& direction : face_directions_) {
    const size_t dimension = direction.dimension();
    const size_t number_of_subcells = subcell_mesh.extents(dimension);
    if (ghost_zone_size > number_of_subcells) {
      ERROR("The ghost zone size " << ghost_zone_size << " exceeds the "
                                   << number_of_subcells << " subcells");
    }
    const Matrix& full = evolution::dg::subcell::fd::projection_matrix(
        dg_mesh_.slice_through(dimension), number_of_subcells,
        Spectral::Quadrature::CellCentered, Spectral::Parity::Even);
    const size_t first_row = direction.side() == Side::Lower
                                 ? 0
                                 : number_of_subcells - ghost_zone_size;
    Matrix& slab =
        slab_projections_.emplace_back(ghost_zone_size, full.columns());
    for (size_t row = 0; row < ghost_zone_size; ++row) {
      for (size_t column = 0; column < full.columns(); ++column) {
        slab(row, column) = full(first_row + row, column);
      }
    }
    Index<3> slab_extents = subcell_mesh.extents();
    slab_extents[dimension] = ghost_zone_size;
    slab_meshes_.emplace_back(slab_extents.indices(), subcell_mesh.basis(),
                              subcell_mesh.quadrature());
  }
  ghost_data_.resize(number_of_slots);
  ghost_data_by_slot_.resize(elements_.size());
  exec.fence("DG patch FD neighbor faces");
}

void FdNeighborFaces::gather(
    const Kokkos::DefaultExecutionSpace& exec,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const VolumeTermsOnDevice& volume_terms,
    const PatchVariables<geometry_tags>& geometry, const bool mesh_is_moving,
    const std::vector<PatchVariables<face_normal_tags>>& normals) {
  if (faces_.empty()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::gather"};
  using evolution::dg::dg_patch::gather_elements;
  gather_elements(exec, evolved_.view(), evolved_variables.view(), slots_);
  gather_elements(exec, primitives_.view(), primitives.view(), slots_);
  gather_elements(exec, gammas_.view(), volume_terms.gammas().view(), slots_);
  mesh_is_moving_ = mesh_is_moving;
  if (mesh_is_moving_) {
    gather_elements(exec, geometry_.view(), geometry.view(), slots_);
  }
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    if (slots_in_direction_[face].extent(0) > 0) {
      gather_elements(exec, normals_[face].view(), normals[face].view(),
                      slots_in_direction_[face]);
    }
  }
}

const std::vector<gsl::span<const double>>& FdNeighborFaces::ghost_data() {
  if (faces_.empty()) {
    return ghost_data_by_slot_;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::ghost_data"};
  Parallel::parallel_for_on_node(host_slots_.size(), [this](const size_t i) {
    Variables<hydro::grmhd_tags<DataVector>> primitives{};
    set_data_ref_to_element(make_not_null(&primitives), primitives_, i);
    Variables<subcell::evolved_tags_on_device> evolved{};
    set_data_ref_to_element(make_not_null(&evolved), evolved_, i);
    // As `prepare_neighbor_data` with the ghost data on the DG grid
    ghost_data_[i] = subcell::PrimitiveGhostVariables::apply(
        primitives, get<gr::Tags::SpacetimeMetric<DataVector, 3>>(evolved),
        get<gh::Tags::Phi<DataVector, 3>>(evolved),
        get<gh::Tags::Pi<DataVector, 3>>(evolved), number_of_rdmp_values_);
    std::fill(ghost_data_[i].end() -
                  static_cast<std::ptrdiff_t>(number_of_rdmp_values_),
              ghost_data_[i].end(), 0.0);
    ghost_data_by_slot_[host_slots_[i]] = {ghost_data_[i].data(),
                                           ghost_data_[i].size()};
  });
  return ghost_data_by_slot_;
}

void FdNeighborFaces::exterior_data(
    const gsl::not_null<std::vector<HostFaces::PackagedData>*> exterior,
    const HostFaces& host_faces,
    const BoundaryCorrectionOnDevice& boundary_correction,
    const EquationOfState& equation_of_state) {
  if (faces_.empty()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::exterior_data"};
  static_assert(
      std::is_same_v<
          HostFaces::PackagedData::tags_list,
          typename BoundaryCorrectionOnDevice::dg_package_field_tags>,
      "The reconstructed packaged data is written into the exterior data");
  static_assert(std::is_same_v<subcell::gh_tags_on_device,
                               Tags::spacetime_reconstruction_tags> and
                std::is_same_v<tmpl::front<subcell::evolved_tags_on_device>,
                               tmpl::front<subcell::gh_tags_on_device>>);
  const Index<3> subcell_extents =
      evolution::dg::subcell::fd::mesh(
          dg_mesh_, evolution::dg::auto_number_of_subcell_points_coefficients)
          .extents();
  // Each element's faces are reconstructed independently, on the PEs of the
  // node that are idle
  Parallel::parallel_for_on_node(host_slots_.size(), [&](const size_t i) {
    const size_t slot = host_slots_[i];
    const Element<3>& element = elements_[slot];
    Variables<hydro::grmhd_tags<DataVector>> primitives{};
    set_data_ref_to_element(make_not_null(&primitives), primitives_, i);
    Variables<subcell::evolved_tags_on_device> evolved{};
    set_data_ref_to_element(make_not_null(&evolved), evolved_, i);
    Variables<VolumeTermsOnDevice::gamma_tags> gammas{};
    set_data_ref_to_element(make_not_null(&gammas), gammas_, i);
    Variables<geometry_tags> geometry{};
    if (mesh_is_moving_) {
      set_data_ref_to_element(make_not_null(&geometry), geometry_, i);
    }
    const Variables<Tags::spacetime_reconstruction_tags> spacetime_vars{
        evolved.data(), Variables<Tags::spacetime_reconstruction_tags>::
                                number_of_independent_components *
                            evolved.number_of_grid_points()};
    for (const size_t index : faces_of_slot_[i]) {
      const Face& face = faces_[index];
      const Direction<3>& direction = face_directions_[face.face];
      // Only the cells next to the face, which the reconstruction reads, are
      // projected to the subcells (`NeighborPackagedData` projects the whole
      // volume): the rows of the projection in the normal dimension for these
      // cells
      const Matrix empty{};
      auto projection = make_array<3>(std::cref(empty));
      for (size_t d = 0; d < 3; ++d) {
        gsl::at(projection, d) =
            d == direction.dimension()
                ? std::cref(slab_projections_[face.face])
                : std::cref(evolution::dg::subcell::fd::projection_matrix(
                      dg_mesh_.slice_through(d), subcell_extents[d],
                      Spectral::Quadrature::CellCentered,
                      Spectral::Parity::Even));
      }
      const auto subcell_volume_spacetime_vars =
          apply_matrices(projection, spacetime_vars, dg_mesh_.extents());
      const auto subcell_volume_prims =
          apply_matrices(projection, primitives, dg_mesh_.extents());
      if (not host_faces.neighbor_is_fd(face.host_face)) {
        ERROR("The host face " << face.host_face << " of element "
                               << element.id() << " has no FD neighbor");
      }
      // The neighbor's ghost cells, without its RDMP data
      const DataVector& neighbor_data =
          host_faces.neighbor_data(face.host_face);
      if (neighbor_data.size() < number_of_rdmp_values_) {
        ERROR("Got " << neighbor_data.size()
                     << " values from the FD neighbor of element "
                     << element.id() << " in direction " << direction
                     << ", fewer than the " << number_of_rdmp_values_
                     << " RDMP values");
      }
      DirectionalIdMap<3, evolution::dg::subcell::GhostData> ghost_data{};
      const DirectionalId<3> mortar_id{
          direction, *element.neighbors().at(direction).begin()};
      ghost_data[mortar_id] = evolution::dg::subcell::GhostData{1};
      DataVector& ghost_cells =
          ghost_data.at(mortar_id).neighbor_ghost_data_for_reconstruction();
      ghost_cells.destructive_resize(neighbor_data.size() -
                                     number_of_rdmp_values_);
      std::copy(neighbor_data.begin(),
                std::next(neighbor_data.begin(),
                          static_cast<std::ptrdiff_t>(ghost_cells.size())),
                ghost_cells.begin());

      const size_t slice_index =
          direction.side() == Side::Lower
              ? 0
              : dg_mesh_.extents(direction.dimension()) - 1;
      std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>
          mesh_velocity_on_dg_face{};
      if (mesh_is_moving_) {
        mesh_velocity_on_dg_face = data_on_slice(
            get<domain::Tags::MeshVelocityTensor<3>>(geometry),
            dg_mesh_.extents(), direction.dimension(), slice_index);
      }
      Variables<face_normal_tags> normals{};
      set_data_ref_to_element(make_not_null(&normals), normals_[face.face],
                              index_in_direction_[index]);
      const DataVector packaged_data =
          subcell::neighbor_packaged_data_on_face<fd_patch::System>(
              boundary_correction, *reconstructor_, equation_of_state,
              fix_to_atmosphere_, element, ghost_data, dg_mesh_,
              slab_meshes_[face.face], reconstruction_method_,
              subcell_volume_prims, subcell_volume_spacetime_vars, direction,
              mesh_velocity_on_dg_face,
              data_on_slice(get<gh::Tags::ConstraintGamma1>(gammas),
                            dg_mesh_.extents(), direction.dimension(),
                            slice_index),
              data_on_slice(get<gh::Tags::ConstraintGamma2>(gammas),
                            dg_mesh_.extents(), direction.dimension(),
                            slice_index),
              get<evolution::dg::Tags::NormalCovector<3>>(normals));
      HostFaces::PackagedData& face_exterior = (*exterior)[face.host_face];
      if (packaged_data.size() != face_exterior.size()) {
        ERROR("Reconstructed " << packaged_data.size()
                               << " values of packaged data on the face of "
                               << element.id() << " in direction " << direction
                               << " instead of " << face_exterior.size());
      }
      std::ranges::copy(packaged_data, face_exterior.data());
    }
  });
}
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
