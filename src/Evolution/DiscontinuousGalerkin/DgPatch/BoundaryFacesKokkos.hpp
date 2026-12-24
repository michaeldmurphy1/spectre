// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/BoundaryConditions/Type.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
namespace BoundaryFaces_detail {
// The index of the first component of `Tag` in the `Tags`
template <typename Tag, typename... Tags>
constexpr size_t first_component(tmpl::list<Tags...> /*meta*/) {
  static_assert((std::is_same_v<Tag, Tags> or ...), "The tag isn't listed");
  size_t result = 0;
  bool found = false;
  ((found = found or std::is_same_v<Tag, Tags>,
    result += found ? 0 : Tags::type::size()),
   ...);
  return result;
}

// Whether the `Copied` tags are contiguous in the `AllTags`, in order
template <typename... Copied, typename AllTags>
constexpr bool contiguous(tmpl::list<Copied...> /*meta*/, AllTags all_tags) {
  size_t expected =
      first_component<tmpl::front<tmpl::list<Copied...>>>(all_tags);
  bool result = true;
  ((result = result and first_component<Copied>(all_tags) == expected,
    expected += Copied::type::size()),
   ...);
  return result;
}

template <typename... Copied>
constexpr size_t number_of_components(tmpl::list<Copied...> /*meta*/) {
  return (Copied::type::size() + ...);
}

// The volume point (grid point and element in the volume batches) of the point
// `f` of the face in `dimension` (on the `upper` side) of the element in
// `slot`: with one mesh (`offsets` empty) of the `extents`, else of the
// `element_extents` of the slot, among the grid points of all elements
// starting at `offsets(slot)`, whose faces have `face_points(slot)` points.
// With several meshes, a batch of all grid points is either one element of
// them or one grid point per element (`points_as_elements`, see
// `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`).
struct VolumePoints {
  KOKKOS_FUNCTION bool several_meshes() const { return offsets.extent(0) > 0; }
  // Whether the point `f` is a point of the slot's face (not padding)
  KOKKOS_FUNCTION bool on_face(const size_t f, const size_t slot) const {
    return not several_meshes() or f < face_points(slot);
  }
  KOKKOS_FUNCTION Kokkos::pair<size_t, size_t> operator()(
      const size_t f, const size_t slot,
      const bool points_as_elements = false) const {
    if (not several_meshes()) {
      return {::dg::volume_point_on_face(extents, dimension, upper, f), slot};
    }
    const size_t point =
        offsets(slot) +
        ::dg::volume_point_on_face(element_extents(slot), dimension, upper, f);
    return points_as_elements ? Kokkos::pair<size_t, size_t>{0, point}
                              : Kokkos::pair<size_t, size_t>{point, 0};
  }

  Index<3> extents{};
  Kokkos::View<const Kokkos::Array<size_t, 3>*> element_extents{};
  Kokkos::View<const size_t*> offsets{};
  Kokkos::View<const size_t*> face_points{};
  size_t dimension = 0;
  bool upper = false;
};

// Whether any of the `Conditions` has a ghost part
template <typename... Conditions>
constexpr bool has_ghost_conditions(tmpl::list<Conditions...> /*meta*/) {
  return ((Conditions::bc_type == evolution::BoundaryConditions::Type::Ghost or
           Conditions::bc_type ==
               evolution::BoundaryConditions::Type::GhostAndTimeDerivative) or
          ...);
}

VolumePoints make_volume_points(
    const Index<3>& extents,
    const Kokkos::View<const Kokkos::Array<size_t, 3>*>& element_extents,
    const Kokkos::View<const size_t*>& offsets,
    const std::array<Kokkos::View<const size_t*>, 3>& face_points,
    const Direction<3>& direction);
}  // namespace BoundaryFaces_detail

/*!
 * \brief The faces of the elements of a DG patch on external boundaries,
 * whose boundary conditions the host applies on data that the device slices
 * onto the faces.
 *
 * \details Each substep:
 * 1. `gather()` enqueues copying the data that the boundary conditions use
 *    (`input_tags`) at the points of the faces into pinned host memory, from
 *    the volume data of the patch (e.g. the evolved variables, the results of
 *    the volume terms, the time derivatives of the volume terms, and the
 *    geometry).
 * 2. Once the device is done, `apply()` applies the boundary conditions on the
 *    host, as an element does (see `apply_boundary_condition_on_face` in
 *    `evolution::dg::Actions::detail`): for conditions with a time derivative
 *    part, the corrections of the time derivatives at the face points
 *    (`dt_corrections()`), and for conditions with a ghost part the exterior
 *    side of the boundary correction, the packaged data of the ghost state
 *    with the reversed normal (`exterior()`). The patch computes the boundary
 *    terms of the faces with ghost conditions from it (`mask()`) and lifts
 *    them, without filtering them, and adds the time derivative corrections at
 *    the face points (`add_dt_corrections()`). Conditions that demand
 *    outgoing characteristic speeds only check them.
 *
 * The faces are faces of Gauss-Lobatto points, so the data on them are the
 * volume data at those points. In patches with several meshes (see
 * `evolution::dg::dg_patch::PatchMeshes`) the volume data are batches of all
 * grid points, and the faces of each direction are padded to the most points
 * of a face: only the points of each element's face are gathered, used and
 * added.
 *
 * The evolution system provides the `Policy`:
 * - `System`: the evolution system, which has an inverse spatial metric;
 * - `boundary_conditions`: the boundary conditions that DG patches support;
 * - `input_tags`: the data on the faces that they use, which `gather()`
 *   copies (in any order; the `interior_temporaries()` compute the others);
 * - `packaged_data_tags` and `BoundaryCorrection`: the packaged data and the
 *   boundary correction of ghost conditions;
 * - `Arguments`: what `apply()` passes to the following;
 * - `template <typename InteriorTags> static void interior_temporaries(
 *   gsl::not_null<Variables<InteriorTags>*> interior, const
 *   Variables<input_tags>& inputs, const Arguments& arguments)`: sets the
 *   `InteriorTags` that the boundary conditions use but that aren't
 *   `input_tags`;
 * - `static auto package_data_arguments(const Arguments& arguments)`: the
 *   `dg_package_data_volume_tags` of the `BoundaryCorrection`, as a tuple.
 *
 * Boundary conditions whose `dg_gridless_tags` are `::Tags::Time` get the time
 * that `apply()` gets.
 */
template <typename Policy>
class BoundaryFaces {
 public:
  using PinnedSpace = Kokkos::SharedHostPinnedSpace;
  using System = typename Policy::System;
  /// The boundary conditions that DG patches support
  using boundary_conditions = typename Policy::boundary_conditions;
  using input_tags = typename Policy::input_tags;
  using packaged_data_tags = typename Policy::packaged_data_tags;
  using BoundaryCorrection = typename Policy::BoundaryCorrection;
  using Arguments = typename Policy::Arguments;
  using dt_tags =
      db::wrap_tags_in<::Tags::dt, typename System::variables_tag::tags_list>;
  using ExternalBoundaryConditions = std::vector<DirectionMap<
      3, std::unique_ptr<::domain::BoundaryConditions::BoundaryCondition>>>;

  /// Whether any of the `boundary_conditions` has a ghost part
  static constexpr bool has_ghost_conditions =
      BoundaryFaces_detail::has_ghost_conditions(boundary_conditions{});

  BoundaryFaces() = default;
  /// The `elements.boundary_faces()` with their conditions among the
  /// `external_boundary_conditions` (by block and direction). ERRORs for
  /// conditions that aren't `boundary_conditions`.
  BoundaryFaces(const Kokkos::DefaultExecutionSpace& exec,
                const DgPatchElements& elements,
                const ExternalBoundaryConditions& external_boundary_conditions);

  /// Whether there are faces on external boundaries
  bool empty() const { return conditions_.empty(); }

  /// Whether conditions with a ghost part are imposed on faces in
  /// `face_directions()[face]`
  bool has_ghost_faces(const size_t face) const {
    return has_ghost_faces_[face];
  }

  /// Enqueue copying the components of the `CopiedTags` (contiguous in the
  /// `VolumeTags` and the `input_tags`) of the volume data `volume` at the
  /// points of the faces into pinned host memory on `exec`
  template <typename CopiedTags, typename VolumeTags, typename Space>
  void gather(const Kokkos::DefaultExecutionSpace& exec,
              const PatchVariables<VolumeTags, Space>& volume) const;

  /// Apply the boundary conditions on the host to the data of the last
  /// `gather()`, after the device finished it, at the `time`. With
  /// `mesh_is_moving`, the mesh velocity is passed to them. Since they are
  /// pointwise, the points of the faces are processed in chunks on the PEs of
  /// the node that are idle (`Parallel::parallel_for_on_node`).
  void apply(const BoundaryCorrection& boundary_correction,
             const Arguments& arguments, double time, bool mesh_is_moving);

  /// Enqueue adding the corrections of the time derivatives of the last
  /// `apply()` at the points of the faces to the time derivatives `dt_vars` of
  /// the patch (indexed by grid point, component and slot) on `exec`
  void add_dt_corrections(
      const Kokkos::DefaultExecutionSpace& exec,
      const Kokkos::View<double***, Kokkos::LayoutStride>& dt_vars) const;

  /// Enqueue setting the `corrections` (indexed by face point, component and
  /// slot) of the faces on external boundaries in `face_directions()[face]`
  /// to zero on `exec`, e.g. so that the face filters, which act on all faces
  /// of their elements, see finite values there before the boundary terms
  /// are computed
  void zero_corrections(
      const Kokkos::DefaultExecutionSpace& exec,
      const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
      size_t face) const;

  /// The elements with faces on external boundaries in
  /// `face_directions()[face]` with conditions that have a ghost part, as a
  /// mask over the slots of the patch (for kernels on the faces)
  const Kokkos::View<bool*>& mask(const size_t face) const {
    return masks_[face];
  }

  /// @{
  /// The results of the last `apply()` for the faces in
  /// `face_directions()[face]`, in pinned host memory: the exterior packaged
  /// data (of ghost conditions) and the corrections of the time derivatives
  /// at the face points, of the elements at
  /// `DgPatchElements::boundary_faces_in_direction(face)`
  const ElementMajorPatchVariables<packaged_data_tags, PinnedSpace>& exterior(
      const size_t face) const {
    return exterior_[face];
  }
  const ElementMajorPatchVariables<dt_tags, PinnedSpace>& dt_corrections(
      const size_t face) const {
    return dt_corrections_[face];
  }
  /// @}

 private:
  // Applies the boundary condition `condition` to `number_of_points` points
  // of the face `k` in `face_directions_[face]`, starting at the point `first`
  template <typename Condition>
  void apply_condition(const Condition& condition,
                       const BoundaryCorrection& boundary_correction,
                       const Arguments& arguments, double time,
                       bool mesh_is_moving, size_t face, size_t k, size_t first,
                       size_t number_of_points);

  BoundaryFaces_detail::VolumePoints volume_points(size_t face) const;

  // The volume points of the faces: with one mesh its extents, with several
  // the extents and first grid point of each slot, and the points of each
  // slot's face in each dimension
  Index<3> volume_extents_{};
  Kokkos::View<const Kokkos::Array<size_t, 3>*> element_extents_{};
  Kokkos::View<const size_t*> offsets_{};
  std::array<Kokkos::View<const size_t*>, 3> face_points_of_slots_{};
  std::vector<Direction<3>> face_directions_{};
  // The points of each face in each direction (fewer than the padded points
  // of the direction in patches with several meshes)
  std::vector<std::vector<size_t>> face_points_{};
  // For each face direction, the slots on the device and the boundary
  // conditions of the faces in it (with their index in
  // `boundary_conditions`)
  std::vector<Kokkos::View<size_t*>> slots_{};
  std::vector<Kokkos::View<bool*>> masks_{};
  std::vector<bool> has_ghost_faces_{};
  std::vector<
      std::vector<const ::domain::BoundaryConditions::BoundaryCondition*>>
      conditions_in_direction_{};
  std::vector<std::vector<size_t>> condition_types_{};
  std::vector<std::vector<ElementId<3>>> element_ids_{};
  std::vector<std::unique_ptr<::domain::BoundaryConditions::BoundaryCondition>>
      conditions_{};
  std::vector<ElementMajorPatchVariables<input_tags, PinnedSpace>> inputs_{};
  std::vector<ElementMajorPatchVariables<packaged_data_tags, PinnedSpace>>
      exterior_{};
  std::vector<ElementMajorPatchVariables<dt_tags, PinnedSpace>>
      dt_corrections_{};
};

template <typename Policy>
template <typename CopiedTags, typename VolumeTags, typename Space>
void BoundaryFaces<Policy>::gather(
    const Kokkos::DefaultExecutionSpace& exec,
    const PatchVariables<VolumeTags, Space>& volume) const {
  using BoundaryFaces_detail::contiguous;
  using BoundaryFaces_detail::first_component;
  static_assert(contiguous(CopiedTags{}, VolumeTags{}) and
                    contiguous(CopiedTags{}, input_tags{}),
                "The copied tags must be contiguous in both batches");
  constexpr size_t volume_first =
      first_component<tmpl::front<CopiedTags>>(VolumeTags{});
  constexpr size_t face_first =
      first_component<tmpl::front<CopiedTags>>(input_tags{});
  constexpr size_t number_of_components =
      BoundaryFaces_detail::number_of_components(CopiedTags{});
  const auto volume_view = volume.view();
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    if (conditions_in_direction_[face].empty()) {
      continue;
    }
    const auto faces = inputs_[face].view();
    const BoundaryFaces_detail::VolumePoints points = volume_points(face);
    const auto& slots = slots_[face];
    const bool points_as_elements =
        points.several_meshes() and volume_view.extent(0) == 1;
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::BoundaryFaces::gather",
        Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
            exec, {0, 0, 0},
            {faces.extent(0), number_of_components, slots.extent(0)}),
        KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t k) {
          if (not points.on_face(f, slots(k))) {
            return;
          }
          const auto [point, element] = points(f, slots(k), points_as_elements);
          faces(f, face_first + c, k) =
              volume_view(point, volume_first + c, element);
        });
  }
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
