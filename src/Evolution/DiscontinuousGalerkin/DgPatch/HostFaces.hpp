// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarInfo.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/OutgoingBoundaryData.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/MortarInterpolator.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Utilities/Gsl.hpp"

/// \cond
template <size_t Dim>
class Domain;
class TimeStepId;
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
namespace Spectral {
enum class Quadrature : uint8_t;
}  // namespace Spectral
/// \endcond

namespace evolution::dg::dg_patch {
/*!
 * \brief The faces of the elements of a DG patch whose boundary data the
 * patch exchanges and whose boundary corrections it computes on the host, as
 * an element of the `DgElementArray` does.
 *
 * \details These are the faces that the device doesn't handle (see
 * `DgPatchElements::host_faces()`): faces with neighbors outside the patch,
 * with several or non-conforming neighbors, or with mortars that need
 * projections. The mortars of each face are set up as an element sets them up
 * (`evolution::dg::Initialization::detail::mortar_infos` and the mortar meshes
 * of `Initialization::Mortars`), from the initial meshes of the neighbors.
 * In each substep:
 * 1. `messages()` packs the packaged data on each face (computed on the
 *    device) into the boundary data for the neighbors, as
 *    `evolution::dg::Actions::detail::send_data_for_fluxes` does: projected
 *    onto the mortars, oriented, or interpolated, depending on the
 *    `InterfaceDataPolicy` of each mortar;
 * 2. `receive()` stores the neighbors' data on the mortars, as
 *    `evolution::dg::Actions::detail::receive_boundary_data` does, moving it
 *    out of the messages where it needs no projection or interpolation;
 * 3. `boundary_corrections()` computes the boundary corrections of
 *    `BoundaryCorrection` on each mortar and projects them to the face, as
 *    `ApplyBoundaryCorrections` does before lifting. Faces with one mortar
 *    can instead get the neighbor's data on the mortar (`exterior_data()`),
 *    e.g. to compute their corrections on the device: at the points of the
 *    face (`corrections_from_exterior()`, e.g. conforming neighbors, or
 *    non-conforming ones whose data is interpolated to the face), or at the
 *    points of a mortar onto which the face's data is projected
 *    (`corrections_on_mortar()`, e.g. neighbors with more points).
 *
 * With `interpolate_on_device`, the faces whose neighbor's data is
 * interpolated to the face's points by the face (the mortars whose
 * `InterfaceDataPolicy` is `NonconformingSelfInterpolates`, see
 * `interpolated_on_device()`) keep the neighbor's data as it arrived, and the
 * caller interpolates it (`neighbor_data()` and `interpolation_matrix()`),
 * e.g. on the device, instead of `exterior_data()`.
 *
 * The faces whose neighbors are all in patches of this process can exchange
 * their data with them in device memory instead of messages (see
 * `exchanged_on_device()`): faces with FD neighbors, and with
 * `interpolate_on_device` the non-conforming interfaces whose faces are all in
 * DG patches of this process (the face with several neighbors in a patch other
 * than theirs).
 *
 * Each face's data is copied once per substep, into the messages; the
 * packaged data and the neighbors' data are used in place otherwise. The
 * messages are packed, and the received data of each mortar stored, on the
 * PEs of the node that are idle (`Parallel::parallel_for_on_node`), since a
 * patch holds the faces of many elements.
 *
 * The elements of DG patches can't use FD: their TCI status is 0, as for
 * elements in or next to DG-only blocks. Their FD neighbors (elements of FD
 * patches, which never switch to DG with `AlwaysUseSubcells`) get their ghost
 * variables with their packaged data, and send their ghost cells instead of
 * packaged data, which the caller reconstructs on the interface (see
 * `neighbor_is_fd()`). FD neighbors must be the only neighbor of their face,
 * aligned and with the same mesh. External boundaries aren't supported yet (an
 * error).
 */
template <typename BoundaryCorrection, typename EvolvedTags>
class HostFaces {
 public:
  using packaged_tags = typename BoundaryCorrection::dg_package_field_tags;
  using PackagedData = Variables<packaged_tags>;
  using Corrections = Variables<EvolvedTags>;
  using Messages =
      typename evolution::patches::Tags::BoundaryDataInbox<3>::messages_type;

  HostFaces() = default;

  /*!
   * \brief The `host_faces` (slot and direction) of the `elements` (in slot
   * order) of a patch of `patch_table`, with DG `mesh`.
   *
   * \details The meshes of the neighbors are their initial meshes (with
   * `initial_extents` and `quadrature`), as an element's
   * `Initialization::Domain` sets them up (and the neighbors' elements with
   * `initial_refinement_levels`). The faces whose neighbors are in the
   * `local_patches` (the patches of this process, indexed by patch, or empty
   * for none) can exchange their data with them in device memory, so they
   * have no messages (see `exchanged_on_device()`).
   */
  HostFaces(const Domain<3>& domain,
            const evolution::patches::PatchTable<3>& patch_table,
            const std::vector<Element<3>>& elements, const Mesh<3>& mesh,
            const std::vector<std::pair<size_t, Direction<3>>>& host_faces,
            const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
            const std::vector<std::array<size_t, 3>>& initial_extents,
            Spectral::Quadrature quadrature, bool interpolate_on_device = false,
            const std::vector<bool>& local_patches = {});

  /// The number of faces
  size_t size() const { return faces_.size(); }

  /// The boundary data for the neighbors from the packaged data on each face
  /// (in the order of the faces), valid until `next_time_step_id`, with the
  /// `integration_order` of the time stepper history. FD neighbors (see
  /// `neighbor_is_fd()`) also get the `ghost_data` of the face's element
  /// (indexed by slot), as a DG element sends them its ghost variables on its
  /// DG grid followed by its RDMP data (see
  /// `evolution::dg::subcell::prepare_neighbor_data`).
  std::vector<evolution::patches::OutgoingBoundaryData<3>> messages(
      const std::vector<PackagedData>& packaged_data,
      const TimeStepId& next_time_step_id, size_t integration_order,
      const std::vector<gsl::span<const double>>& ghost_data = {}) const;

  /// Whether the `messages` hold the data of all neighbors of the faces. Since
  /// each neighbor sends its data once per substep, this only counts the
  /// messages; `receive()` checks that they are from the expected neighbors.
  bool received_all(const Messages& messages) const {
    return messages.size() >= number_of_messages_;
  }

  /// Store the neighbors' data from the `messages` on the mortars, moving the
  /// data out of the messages where possible. An error if the messages aren't
  /// exactly one from each neighbor of each face.
  void receive(Messages messages);

  /// Whether the face `f` has one mortar at the points of the face, so that
  /// its boundary corrections follow from the packaged data on the face and
  /// the neighbors' data at the face's points (see `exterior_data()`)
  bool corrections_from_exterior(const size_t f) const {
    return faces_[f].mortars.size() == 1 and
           not faces_[f].mortars.front().needs_projection;
  }

  /// Whether the face `f` has one mortar onto which its data is projected, so
  /// that its boundary corrections follow from the packaged data projected to
  /// the `mortar_mesh(f)` and the neighbor's data on the mortar (see
  /// `exterior_data()`), projected back to the face
  bool corrections_on_mortar(const size_t f) const {
    return faces_[f].mortars.size() == 1 and
           faces_[f].mortars.front().needs_projection;
  }

  /// Whether the neighbor of the face `f` is an FD element, whose ghost data
  /// (`neighbor_data()`, the neighbor's ghost cells of the interface followed
  /// by its RDMP data) the caller reconstructs on the interface, as
  /// `evolution::dg::subcell::neighbor_reconstructed_face_solution` does on
  /// the host. Such faces have `corrections_from_exterior()`, but
  /// `exterior_data()` leaves them alone.
  bool neighbor_is_fd(const size_t f) const {
    return faces_[f].mortars.size() == 1 and
           faces_[f].mortars.front().neighbor_is_fd;
  }

  /// Whether the caller exchanges the data of the face `f` with its neighbors
  /// in device memory: the face sends no messages and receives none, and has
  /// no `neighbor_data()`. These are the faces with an FD neighbor in a patch
  /// of this process (`neighbor_is_fd()`), and, if the constructor's
  /// `interpolate_on_device`, the faces of non-conforming interfaces whose
  /// faces are all in DG patches of this process: the faces with one
  /// neighbor (`interpolated_on_device()`), which send their data
  /// interpolated to the points of the neighbor's face that they cover (see
  /// `matrix_to_neighbor()`), and the faces with several neighbors in other
  /// patches (`averages_neighbors()`).
  bool exchanged_on_device(const size_t f) const {
    return faces_[f].exchanged_on_device;
  }

  /// Whether the face `f` has several non-conforming neighbors, which each
  /// interpolate their data to some of the face's points, and whose values at
  /// each point are averaged
  bool averages_neighbors(const size_t f) const {
    return faces_[f].multiple_nonconforming;
  }

  /// Whether the neighbor's data of the face `f` is interpolated to the
  /// face's points by the caller (see the `interpolate_on_device` argument
  /// of the constructor). Such faces have `corrections_from_exterior()`, but
  /// `exterior_data()` leaves them alone.
  bool interpolated_on_device(const size_t f) const {
    return faces_[f].mortars.size() == 1 and
           faces_[f].mortars.front().interpolated_on_device;
  }

  /// @{
  /// For a face `f` with `interpolated_on_device()` or `neighbor_is_fd()`: the
  /// neighbor's data of the last `receive()` as it arrived (on the neighbor's
  /// mortar, indexed by point and then component), and the matrix that
  /// interpolates each of its components to the face's points (see
  /// `dg::MortarInterpolator::neighbor_to_host_matrix`)
  const DataVector& neighbor_data(const size_t f) const {
    return faces_[f].mortars.front().neighbor_data;
  }
  const Matrix& interpolation_matrix(const size_t f) const {
    return faces_[f]
        .mortars.front()
        .info.interpolator()
        ->neighbor_to_host_matrix();
  }
  /// @}

  /// @{
  /// For a face `f` with `interpolated_on_device()`: the matrix that
  /// interpolates each component of the face's data to some points of the
  /// neighbor's face (see `dg::MortarInterpolator::host_to_neighbor_matrix`),
  /// and those points
  const Matrix& matrix_to_neighbor(const size_t f) const {
    return faces_[f]
        .mortars.front()
        .info.interpolator()
        ->host_to_neighbor_matrix();
  }
  const std::vector<size_t>& neighbor_points(const size_t f) const {
    return faces_[f]
        .mortars.front()
        .info.interpolator()
        ->interpolated_neighbor_data_offsets();
  }
  /// @}

  /// @{
  /// The mesh and size of the mortar of the face `f` with
  /// `corrections_from_exterior()` or `corrections_on_mortar()`, and the mesh
  /// of the face
  const Mesh<2>& mortar_mesh(const size_t f) const {
    return faces_[f].mortars.front().mortar_mesh;
  }
  const std::array<Spectral::SegmentSize, 2>& mortar_size(
      const size_t f) const {
    return faces_[f].mortars.front().info.mortar_size();
  }
  const Mesh<2>& face_mesh(const size_t f) const { return faces_[f].face_mesh; }
  /// @}

  /// Copy the neighbors' data of the last `receive()` on the mortars of the
  /// faces with `corrections_from_exterior()` or `corrections_on_mortar()`
  /// into their `exterior` (in the order of the faces; the others and those
  /// with `interpolated_on_device()`, `neighbor_is_fd()` or
  /// `exchanged_on_device()` are left alone).
  /// The `exterior` may refer to memory owned elsewhere if it has the sizes of
  /// the mortars.
  void exterior_data(gsl::not_null<std::vector<PackagedData>*> exterior) const;

  /// The boundary corrections of the `boundary_correction` on each face (in
  /// the order of the faces) from the packaged data on the faces and the
  /// neighbors' data of the last `receive()`, before lifting. Unless
  /// `all_faces`, the faces with `corrections_from_exterior()` or
  /// `corrections_on_mortar()` are skipped (their corrections are left
  /// alone). The `corrections` may refer to
  /// memory owned elsewhere if they have the sizes of the faces, since they
  /// are filled in place.
  void boundary_corrections(
      gsl::not_null<std::vector<Corrections>*> corrections,
      const std::vector<PackagedData>& packaged_data,
      const BoundaryCorrection& boundary_correction, bool all_faces) const;

 private:
  struct Mortar {
    // The mortar ID, the neighbor and its orientation
    DirectionalId<3> id{};
    ElementId<3> neighbor{};
    OrientationMap<3> orientation{};
    MortarInfo<3> info{};
    Mesh<2> mortar_mesh{};
    // Whether the face data is projected onto the mortar (and the corrections
    // back), see `Spectral::needs_projection`
    bool needs_projection = false;
    // Whether the neighbor is an element of the `DgElementArray`
    bool neighbor_is_dg = true;
    // Whether the neighbor is an FD element (of an FD patch), which gets our
    // ghost data and sends its own instead of its packaged data
    bool neighbor_is_fd = false;
    // Whether the neighbor's data is kept as it arrived, for the caller to
    // interpolate it (see `interpolated_on_device()`)
    bool interpolated_on_device = false;
    // The neighbor's data on the mortar from the last `receive()`, and the
    // same data as `Variables` that refer to it (set by `receive()`)
    DataVector neighbor_data{};
    PackagedData neighbor_variables{};
    // Whether `receive()` got the neighbor's data
    bool received = false;
  };
  struct Face {
    size_t slot = 0;
    ElementId<3> element_id{};
    Direction<3> direction{};
    Mesh<2> face_mesh{};
    bool multiple_nonconforming = false;
    // Whether the data is exchanged with the neighbors in device memory
    bool exchanged_on_device = false;
    // One mortar for each neighbor, or one for all neighbors with
    // `multiple_nonconforming`
    std::vector<Mortar> mortars{};
    // With `multiple_nonconforming`: the neighbors, their orientations, and
    // whether they are DG elements
    std::vector<ElementId<3>> neighbors{};
    std::vector<OrientationMap<3>> neighbor_orientations{};
    std::vector<bool> neighbors_are_dg{};
    // With `multiple_nonconforming`: whether `receive()` got each neighbor's
    // data
    std::vector<bool> neighbors_received{};
  };
  Mesh<3> mesh_{};
  std::vector<Face> faces_{};
  // The index in `faces_` of each face, by direction and element
  std::unordered_map<DirectionalId<3>, size_t> face_indices_{};
  // The number of messages of a substep: one from each neighbor of each face
  size_t number_of_messages_ = 0;
  // The messages that `messages()` sends, in order: the face and its mortar,
  // or its neighbor with `multiple_nonconforming`
  std::vector<std::pair<size_t, size_t>> outgoing_{};
};
}  // namespace evolution::dg::dg_patch
