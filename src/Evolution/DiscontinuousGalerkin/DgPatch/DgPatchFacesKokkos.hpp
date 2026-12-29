// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceExchangeKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceProjectionsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/InterpolatedFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/LtsFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingAndFdFaces.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/NonconformingFacesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
class LtsTimeStepper;
class TimeDelta;
class TimeStepId;
template <size_t Dim>
class Domain;
namespace Filters {
template <size_t Dim, typename TagList>
class Filter;
template <typename TagList>
class SphericalShell;
}  // namespace Filters
namespace PUP {
class er;
}  // namespace PUP
namespace evolution::patches {
template <size_t Dim>
class PatchTable;
}  // namespace evolution::patches
namespace Spectral {
enum class Quadrature : uint8_t;
}  // namespace Spectral
/// \endcond

namespace evolution::dg::dg_patch {
/// The magnitude of the normal and the unit normal covector on the faces, as
/// `evolution::dg::Tags::NormalCovectorAndMagnitude` holds them on the host
using face_normal_tags = tmpl::list<evolution::dg::Tags::MagnitudeOfNormal,
                                    evolution::dg::Tags::NormalCovector<3>>;

/*!
 * \brief The faces of the elements of a DG patch and their boundary
 * corrections: the parts of a DG patch that don't depend on the system.
 *
 * \details A system's DG patch computes the volume terms and the packaged
 * data of its boundary correction on the faces (`packaged_data()` and
 * `normals()`), and applies its boundary conditions. This class does the
 * rest of the boundary corrections of the faces, as an element does on the
 * host:
 * - it exchanges the packaged data with the neighbors in other patches in
 *   device memory (`write()` and `receive()`, see `DeviceFaceExchange`),
 *   projected onto mortars where the neighbors have other meshes or several
 *   neighbors share a face (h refinement), and with the neighbors of
 *   non-conforming interfaces (`DeviceNonconformingFaces`), which it
 *   interpolates or averages;
 * - it computes the boundary corrections of all faces with neighbors with the
 *   `BoundaryTerms` of the system (`compute_corrections()`), on mortars where
 *   the data is projected, and filters them;
 * - it lifts the corrections into the time derivatives (`lift()`);
 * - it applies the spectral filters of the elements in the volume
 *   (`filter_volume()`);
 * - with local time stepping, it keeps the conservative corrections of the
 *   faces with neighbors of other equal-rate regions (see `LtsFaces`).
 *
 * The packaged data of the boundary correction has the `PackagedTags`, and
 * the corrections the `CorrectionTags` (the evolved variables, which the
 * filters act on). The elements of the patch (`DgPatchElements`) belong to
 * the system's patch, which passes them to the operations. Defined in
 * `DgPatchFacesKokkos.tpp`, which systems instantiate.
 */
template <typename PackagedTags, typename CorrectionTags>
class DgPatchFaces {
 public:
  using PackagedData = PatchVariables<PackagedTags>;
  using Corrections = PatchVariables<CorrectionTags>;
  using Normals = PatchVariables<face_normal_tags>;
  using Lts = LtsFaces<PackagedTags, CorrectionTags>;
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;
  using MagnitudeView = Kokkos::View<const double**, Kokkos::LayoutStride>;

  /// Compute the boundary corrections of faces from the packaged data on both
  /// sides, for the elements with `elements(e)` true if it isn't empty and
  /// on the first `points_of_faces(e)` points of each face if it isn't empty,
  /// as `boundary_terms_on_device` of the systems does
  using BoundaryTerms = std::function<void(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<Corrections*> corrections, const PackagedData& interior,
      const PackagedData& exterior, const Kokkos::View<const bool*>& elements,
      const Kokkos::View<const size_t*>& points_of_faces)>;
  /// The `DeviceShellFilter` of a `Filters::SphericalShell` filter of the
  /// elements in the `slots` of the mesh's segment of a patch's data, with
  /// `number_of_elements` of the `mesh` (see `make_device_shell_filter()`)
  using MakeShellFilter = std::function<DeviceShellFilter(
      const Kokkos::DefaultExecutionSpace& exec,
      const Filters::SphericalShell<CorrectionTags>& filter,
      const Mesh<3>& mesh, const std::vector<Direction<3>>& face_directions,
      std::vector<size_t> slots, size_t number_of_elements)>;
  /// Set up the system's faces with FD neighbors (see
  /// `NonconformingAndFdFaces::neighbor_is_fd()`), and return the patches
  /// that read their data in device memory, in increasing order
  using SetUpFdFaces =
      std::function<std::vector<size_t>(const NonconformingAndFdFaces&)>;

  /// Hooks of the system in `compute_corrections()`, for the faces in the
  /// direction `face`
  struct Hooks {
    /// Write the exterior data of the faces with FD neighbors into the
    /// exterior data of the direction, after that of interpolated faces
    std::function<void(size_t face, const View& exterior)> fd_exterior{};
    /// Zero the corrections of the faces on external boundaries, which get
    /// their corrections after the filters
    std::function<void(size_t face, const View& corrections)>
        zero_external_corrections{};
  };

  DgPatchFaces() = default;
  DgPatchFaces(const DgPatchFaces&) = delete;
  DgPatchFaces& operator=(const DgPatchFaces&) = delete;
  DgPatchFaces(DgPatchFaces&&) = default;
  DgPatchFaces& operator=(DgPatchFaces&&) = default;
  ~DgPatchFaces() = default;

  /*!
   * \brief Set up the faces of the `elements` of the `patch` of the
   * `patch_table`.
   *
   * \details The faces with FD and non-conforming neighbors are set up with
   * the initial meshes of the neighbors (from the `initial_extents` and the
   * `quadrature`). The `filters` are the spectral filters of the elements, in
   * slot order, as `evolution::dg::Initialization::SpectralFilters` chooses
   * them; elements with the same filter are filtered together on the device
   * (see `DeviceFilter`, and the `make_shell_filter` for the TensorYlm filters
   * of the system). The `set_up_fd_faces` (if given) sets up the system's
   * faces with FD neighbors.
   */
  DgPatchFaces(
      const Kokkos::DefaultExecutionSpace& exec, const Domain<3>& domain,
      const evolution::patches::PatchTable<3>& patch_table, size_t patch,
      const DgPatchElements& elements,
      const std::vector<std::array<size_t, 3>>& initial_refinement_levels,
      const std::vector<std::array<size_t, 3>>& initial_extents,
      Spectral::Quadrature quadrature,
      const std::vector<std::unique_ptr<Filters::Filter<3, CorrectionTags>>>&
          filters,
      const MakeShellFilter& make_shell_filter, BoundaryTerms boundary_terms,
      const SetUpFdFaces& set_up_fd_faces = {});

  /// @{
  /// The packaged data and the normals of the faces in each direction (of
  /// `DgPatchElements::face_directions()`), which the system computes
  std::vector<PackagedData>& packaged_data() { return packaged_data_; }
  const std::vector<PackagedData>& packaged_data() const {
    return packaged_data_;
  }
  std::vector<Normals>& normals() { return normals_; }
  const std::vector<Normals>& normals() const { return normals_; }
  /// @}

  /// @{
  /// The exterior data and the corrections of the faces in each direction
  /// (see `compute_corrections()`)
  const std::vector<PackagedData>& exterior_data() const {
    return exterior_data_;
  }
  std::vector<Corrections>& corrections() { return corrections_; }
  /// @}

  /// The faces with FD and non-conforming neighbors
  const NonconformingAndFdFaces& nonconforming_and_fd_faces() const {
    return nonconforming_and_fd_faces_;
  }

  /// The boundary terms of the system (e.g. for the faces on external
  /// boundaries with ghost conditions, see `BoundaryFaces`)
  const BoundaryTerms& boundary_terms() const { return boundary_terms_; }

  /*!
   * \brief Write the packaged data of the faces of a substep into the
   * outboxes of the patch for the neighbors (projected onto the mortars of
   * faces with mortars), and return the buffer of the outboxes. The system
   * may write data of its own into the buffer, and then calls
   * `enqueue_remote()`. (`step_complete` gives whether the substep completes
   * a step, and `step_number_within_slab` the number of the step within its
   * slab, as `::Tags::StepNumberWithinSlab`, for the filters.)
   */
  size_t write(const Kokkos::DefaultExecutionSpace& exec,
               const DgPatchElements& elements, bool step_complete,
               size_t step_number_within_slab);
  /// Enqueue copying the data of the outboxes for remote patches (see
  /// `evolution::patches::RemoteOutboxes`), after `write()`
  void enqueue_remote(const Kokkos::DefaultExecutionSpace& exec);
  /// Call after the patch waited for the device, which it does once per
  /// substep after `enqueue_remote()`
  void device_waited();

  /// @{
  /// The patches that read the data of faces with this patch's elements from
  /// device memory, in increasing order, and the buffer that the last
  /// `write()` wrote
  const std::vector<size_t>& device_neighbor_patches() const {
    return device_neighbor_patches_;
  }
  size_t device_data_buffer() const { return device_data_buffer_; }
  /// @}

  /// @{
  /// Whether the `device_messages` hold the notices of all patches that
  /// exchange data with the patch in device memory, and store them
  bool received_all(
      const evolution::patches::Tags::DeviceDataInbox::messages_type&
          device_messages) const;
  void receive(
      evolution::patches::Tags::DeviceDataInbox::messages_type device_messages);
  /// The notices of the last `receive()`
  const evolution::patches::Tags::DeviceDataInbox::messages_type&
  device_notices() const {
    return device_notices_;
  }
  /// @}

  /// The data of the outboxes of the last `write()` for the remote patches
  /// that read them (see `evolution::patches::RemoteOutboxes`)
  std::vector<std::pair<size_t, evolution::patches::RemoteData>> remote_data() {
    return remote_outboxes_.data();
  }

  /*!
   * \brief Compute the boundary corrections of the faces with neighbors from
   * the packaged data of the last `write()` and the neighbors' data, and
   * filter them, as `ApplyBoundaryCorrections` does before lifting them.
   *
   * \details The corrections of the faces with neighbors of other equal-rate
   * regions are zero (they get theirs after the update, see `LtsFaces`), and
   * so are those that the `hooks` zero (the faces on external boundaries).
   */
  void compute_corrections(const Kokkos::DefaultExecutionSpace& exec,
                           const DgPatchElements& elements, const Hooks& hooks);

  /// Lift the corrections of the faces in the direction `face` into the
  /// `variables` (the time derivatives)
  void lift(const Kokkos::DefaultExecutionSpace& exec,
            const DgPatchElements& elements, size_t face,
            const View& variables) const;

  /// With local time stepping, record the packaged data of the faces with
  /// neighbors of other equal-rate regions at the substep `time_step_id`
  /// with the `integration_order` of its step (see `LtsFaces::record()`)
  void record_lts(const Kokkos::DefaultExecutionSpace& exec,
                  const TimeStepId& time_step_id, size_t integration_order);

  /// @{
  /// Local time stepping (see `LtsFaces`): whether the patch has faces with
  /// neighbors of other equal-rate regions, the neighbor patches with other
  /// equal-rate regions in the process, the substep of the outboxes that the
  /// last `write()` wrote, and the data of that substep for the remote ones
  bool has_lts_faces() const { return not lts_faces_.empty(); }
  std::vector<size_t> lts_neighbor_patches() const {
    return lts_faces_.device_neighbor_patches();
  }
  size_t lts_buffer() const { return lts_faces_.buffer(); }
  std::vector<std::pair<size_t, evolution::patches::RemoteData>>
  lts_remote_data() {
    return lts_faces_.remote_data();
  }
  /// @}

  /// Read the data of the neighbor patches with other equal-rate regions (see
  /// `LtsFaces::receive()`)
  bool receive_lts(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
      gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
          remote_inbox,
      const LtsTimeStepper& time_stepper, const TimeStepId& time_step_id,
      const TimeStepId& next_time_step_id);

  /// With local time stepping, add the corrections of the faces with
  /// neighbors of other equal-rate regions after the update of the
  /// `variables` (unless the self start discards the step) and clean the
  /// histories, as `evolution::dg::Actions::ApplyLtsBoundaryCorrections`
  /// does
  void add_lts_corrections(const Kokkos::DefaultExecutionSpace& exec,
                           const DgPatchElements& elements,
                           const View& variables,
                           const LtsTimeStepper& time_stepper,
                           const TimeStepId& time_step_id,
                           const TimeStepId& next_time_step_id,
                           const TimeDelta& time_step);

  /// With local time stepping, add the corrections of the faces with
  /// neighbors of other equal-rate regions to the dense output `variables` at
  /// `time` (see `LtsFaces::add_dense_output()`)
  void add_lts_dense_output(const Kokkos::DefaultExecutionSpace& exec,
                            const DgPatchElements& elements,
                            const View& variables,
                            const LtsTimeStepper& time_stepper, double time);

  /// Apply the spectral filters in the volume to the `variables` after the
  /// update of a substep, as `dg::Actions::SpectralFilter` does
  void filter_volume(const Kokkos::DefaultExecutionSpace& exec,
                     const DgPatchElements& elements, const View& variables,
                     bool step_complete, size_t step_number_within_slab);

  /// Serializes only the histories of the faces with neighbors of other
  /// equal-rate regions (see `LtsFaces::pup()`), which the faces of a patch
  /// rebuilt after a restart take over with `restore()`
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) { lts_faces_.pup(p); }
  void restore(DgPatchFaces checkpointed) {
    lts_faces_.restore(std::move(checkpointed.lts_faces_));
  }

 private:
  // Filter the boundary corrections of the faces in the direction `face`, as
  // `ApplyBoundaryCorrections` does before lifting them (in substeps where
  // the filters act on the faces). With an `lts_group` (see
  // `LtsFaces::groups()`), only those faces are needed, so the TensorYlm
  // filters act only on them.
  void filter_corrections(const Kokkos::DefaultExecutionSpace& exec,
                          const DgPatchElements& elements, size_t face,
                          const View& corrections,
                          std::optional<size_t> lts_group = std::nullopt);
  // Lift the boundary corrections of the faces in the direction `face`, with
  // the magnitude of the normal, into the `variables` (time derivatives or,
  // with local time stepping, variables)
  void lift_corrections(const Kokkos::DefaultExecutionSpace& exec,
                        const DgPatchElements& elements, size_t face,
                        const View& variables, const ConstView& corrections,
                        const MagnitudeView& magnitude_of_normal) const;
  // The Jacobians for the TensorYlm filters of a moving mesh (else none), of
  // the elements of the mesh `mesh_index`
  static std::optional<DeviceShellFilter::Geometry> shell_filter_geometry(
      const DgPatchElements& elements, size_t mesh_index);
  // The batches of the data of the exchanged faces on their mortars: the
  // packaged data of the faces in each direction, followed by that on the
  // mortars of the `mortar_faces_` and of the `mortar_batches_` (see
  // `DeviceFaceExchange`)
  std::vector<ConstView> exchange_batches() const;

  BoundaryTerms boundary_terms_{};
  // The faces with FD and non-conforming neighbors
  NonconformingAndFdFaces nonconforming_and_fd_faces_{};
  // Those whose neighbor's data they interpolate to their points, and that
  // interpolation
  std::vector<size_t> interpolating_faces_{};
  DeviceInterpolatedFaces interpolated_faces_{};
  // The faces of non-conforming interfaces whose data is exchanged with
  // other patches in device memory
  DeviceNonconformingFaces nonconforming_faces_{};
  // The exchange of faces with other patches in device memory, the buffer of
  // the last `write()` and the notices of the last `receive()`
  DeviceFaceExchange face_exchange_{};
  size_t device_data_buffer_ = 0;
  evolution::patches::Tags::DeviceDataInbox::messages_type device_notices_{};
  std::vector<size_t> device_neighbor_patches_{};
  // With local time stepping, the faces with neighbors of other equal-rate
  // regions, and for each face direction the slots of their elements, whose
  // corrections aren't part of the time derivative
  Lts lts_faces_{};
  std::vector<Kokkos::View<size_t*>> lts_slots_{};
  // For each group of `lts_faces_` (see `LtsFaces::groups()`), the slots of
  // its elements among those of each of the `shell_filters_` (in their mesh's
  // segment)
  std::vector<std::vector<Kokkos::View<size_t*>>> lts_shell_filter_slots_{};
  // The data of the outboxes for remote patches
  evolution::patches::RemoteOutboxes remote_outboxes_{};
  // Whether the current substep completes a step, from `write()`
  bool step_complete_ = false;
  size_t step_number_within_slab_ = 0;

  // The spectral filters of groups of elements: TensorYlm filters
  // (SphericalShell) and the others
  std::vector<DeviceFilter> filters_{};
  // The mesh (see `PatchMeshes`) of the elements of each of the `filters_`,
  // which act on that mesh's segment of the data
  std::vector<size_t> filter_meshes_{};
  // With several meshes, each filter on all its meshes at once
  std::vector<DeviceFiltersOfSeveralMeshes> several_meshes_filters_{};
  // The TensorYlm filters, each of the elements of one mesh (whose segment of
  // the data it acts on, as the `filters_`)
  std::vector<DeviceShellFilter> shell_filters_{};
  std::vector<size_t> shell_filter_meshes_{};

  // For each face direction: the packaged data, the normals, the exterior
  // packaged data and the boundary corrections
  std::vector<PackagedData> packaged_data_{};
  std::vector<Normals> normals_{};
  std::vector<PackagedData> exterior_data_{};
  std::vector<Corrections> corrections_{};
  // With several meshes, for each face direction the lifting factor of each
  // element's mesh (see `dg::lift_flux_factor`)
  std::vector<Kokkos::View<double*>> lift_factors_{};
  // For each face direction, the faces whose boundary terms are computed at
  // the points of the faces: those with neighbors at the same points, with
  // FD or non-conforming neighbors, and the exchanged faces whose data isn't
  // projected
  std::vector<Kokkos::View<bool*>> boundary_terms_at_face_points_{};
  // Exchanged faces in one direction with the same mortar onto which their
  // data is projected (see `DgPatchElements::exchanged_faces()`), whose
  // boundary corrections are computed on the mortar: their indices there and
  // slots, the meshes, the projections, the neighbors' data on the mortars,
  // and the data and corrections on the faces and mortars. The packaged data
  // on the mortars is that of the last `write()`. The corrections of a mortar
  // that covers part of its face (h refinement) add up with those of the
  // other mortars of the face (`adds_corrections`).
  using MortarSize = std::array<Spectral::SegmentSize, 2>;
  struct MortarFaces {
    size_t face = 0;
    Mesh<2> face_mesh{};
    Mesh<2> mortar_mesh{};
    MortarSize mortar_size{};
    bool adds_corrections = false;
    std::vector<size_t> faces{};
    std::vector<size_t> host_slots{};
    Kokkos::View<size_t*> slots{};
    DeviceMatrixStages to_mortar{};
    DeviceMatrixStages from_mortar{};
    PackagedData exterior{};
    PackagedData packaged_on_face{};
    PackagedData packaged_on_mortar{};
    Corrections corrections{};
    Corrections corrections_on_face{};
  };
  std::vector<MortarFaces> mortar_faces_{};
  // With several meshes, instead of the `mortar_faces_`: the exchanged faces
  // of a direction whose data is projected onto their mortars, in one batch
  // padded to the most points of a mortar (see `PatchMeshes`): their indices
  // among the exchanged faces and slots, the projections onto the mortars and
  // back in each dimension (`projections`), or where they aren't tensor
  // products the points of each face and of its mortar and the dense
  // projections (column-major, each face's at its offsets), and the data and
  // corrections on the mortars
  struct MortarBatch {
    size_t face = 0;
    std::vector<size_t> faces{};
    Kokkos::View<size_t*> slots{};
    std::optional<DeviceFaceProjections> projections{};
    Kokkos::View<size_t*> face_points{};
    Kokkos::View<size_t*> mortar_points{};
    Kokkos::View<size_t*> to_mortar_offsets{};
    Kokkos::View<size_t*> from_mortar_offsets{};
    Kokkos::View<double*> to_mortar{};
    Kokkos::View<double*> from_mortar{};
    size_t max_face_points = 0;
    size_t max_mortar_points = 0;
    PackagedData packaged_on_mortar{};
    PackagedData exterior{};
    Corrections corrections{};
  };
  std::vector<MortarBatch> mortar_batches_{};
  // The slots of the faces with several mortars in each direction
  std::vector<Kokkos::View<size_t*>> multi_mortar_slots_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
