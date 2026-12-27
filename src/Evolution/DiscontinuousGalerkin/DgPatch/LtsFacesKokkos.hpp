// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FaceExchangeKokkos.hpp"
#include "Evolution/Patches/InboxTags.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Evolution/Patches/RemoteOutboxesKokkos.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/BoundarySlotHistory.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

/// \cond
class LtsTimeStepper;
class TimeDelta;
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/*!
 * \brief The faces of a DG patch whose neighbors are in patches of other
 * equal-rate regions (local time stepping), and their boundary corrections.
 *
 * \details With local time stepping, the elements of a patch are in one
 * equal-rate region (see `evolution::patches::PatchTable::region()`), whose
 * elements step together, at a step that may change at runtime (see
 * `::Tags::FixedLtsRatio`). The faces between patches of different regions
 * get the conservative boundary corrections of local time stepping, as
 * the mortars of elements on the host with `LtsMode::Conservative` do: their
 * corrections aren't part of the time derivative, and after each update of
 * the variables (and in dense output) the patch adds
 * \f$\sum_k c_k C(L_k, R_k)\f$, where the couplings \f$C\f$ are the lifted
 * boundary corrections of the patch's packaged data \f$L\f$ of a substep and
 * the neighbor's \f$R\f$ of one of its substeps, and the coefficients \f$c\f$
 * come from the time stepper (`LtsTimeStepper::add_boundary_delta` and
 * `LtsTimeStepper::boundary_dense_output`, through
 * `TimeSteppers::BoundarySlotHistory`).
 *
 * For each neighbor patch with another region, the patch keeps the history of
 * the packaged data of the faces with it on both sides (and the magnitudes of
 * the normals of its faces) in device memory, in compact batches of only
 * those faces in each direction. The neighbors exchange the data through a
 * `evolution::dg::dg_patch::DeviceFaceExchange` with outboxes that hold
 * `number_of_buffers` substeps (see `receive()`), which gathers it into the
 * compact batches. As `TimeSteppers::BoundaryHistory` does on the host, the
 * patch keeps the coupling of each pair of the data in device memory once
 * computed, so that each substep computes only the couplings of new data,
 * and sums the weighted couplings in one kernel per direction.
 *
 * Neighbors in other processes (remote, see
 * `evolution::patches::set_remote_patches()`) send the data of their faces of
 * each substep in a message instead (`evolution::patches::RemoteOutboxes` of
 * the outboxes for local time stepping), which the patch keeps until it reads
 * it.
 *
 * Faces whose neighbor has another mesh or whose face has several neighbors
 * (h refinement) have their data on mortars: as `ApplyBoundaryCorrections`
 * does on the host, the patch keeps the data of their substeps on the mortars,
 * computes the boundary corrections of a pair there and projects them back
 * onto the face before filtering and lifting them, so that the corrections of
 * the several mortars of a face add up. The patch projects its data onto these
 * mortars itself (when it writes the outboxes), and leaves the faces out of
 * the projections of its other faces.
 *
 * The patch's elements may not have FD or non-conforming neighbors in patches
 * of other regions (an ERROR), which equal-rate regions never do (see
 * `evolution::dg::subcell::SubcellEqualRateRegion` and
 * `evolution::dg::NonconformingEqualRateRegions`).
 *
 * The class doesn't depend on the system: the packaged data of its boundary
 * correction has the `PackagedTags`, the corrections the `CorrectionTags`
 * (those of the evolved variables), and the `BoundaryTerms` compute the
 * corrections from the packaged data on both sides of faces. It is defined in
 * `LtsFacesKokkos.tpp`, which systems instantiate.
 */
template <typename PackagedTags, typename CorrectionTags>
class LtsFaces {
 public:
  using PackagedData = PatchVariables<PackagedTags>;
  using Corrections = PatchVariables<CorrectionTags>;
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;
  using MagnitudeView = Kokkos::View<const double**, Kokkos::LayoutStride>;
  /// Filter the boundary corrections on the faces in the direction `face`;
  /// only those of the group `group` (see `groups()`) are needed
  using Filter =
      std::function<void(size_t face, const View& corrections, size_t group)>;
  /// Lift the boundary corrections on the faces in the direction `face`,
  /// with the magnitude of the normal, into the updated variables
  using Lift = std::function<void(size_t face, const ConstView& corrections,
                                  const MagnitudeView& magnitude_of_normal)>;
  /// Compute the boundary corrections of faces from the packaged data on both
  /// sides, on the first `points_of_faces(j)` points of each face `j` if it
  /// isn't empty (faces of patches with several meshes are padded), as
  /// `boundary_terms_on_device` of the systems does
  using BoundaryTerms = std::function<void(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<Corrections*> corrections, const PackagedData& interior,
      const PackagedData& exterior,
      const Kokkos::View<const size_t*>& points_of_faces)>;

  LtsFaces() = default;

  /// The faces of the `patch` of the `patch_table` among the
  /// `elements.exchanged_faces()` whose neighbors are in patches of other
  /// equal-rate regions. `face_points` are the points of the faces in each
  /// direction (padded with several meshes, when `points_of_faces[face]` are
  /// the points of each element's face, else it is empty). The
  /// `boundary_terms` are those of the system. ERRORs for faces that aren't
  /// supported (see the class description).
  LtsFaces(const Kokkos::DefaultExecutionSpace& exec, size_t patch,
           const evolution::patches::PatchTable<3>& patch_table,
           const evolution::dg::dg_patch::DgPatchElements& elements,
           const std::vector<size_t>& face_points,
           std::vector<Kokkos::View<const size_t*>> points_of_faces,
           size_t number_of_buffers, BoundaryTerms boundary_terms);

  /// The largest factor by which the steps of neighbor patches may differ
  /// (an ERROR otherwise, see `number_of_buffers()`): 8, or the environment
  /// variable `SPECTRE_LTS_MAX_STEP_QUOTIENT` (larger factors take more
  /// memory for the outboxes)
  static size_t max_step_quotient();

  /// The number of substeps of the outboxes for local time stepping (an
  /// upper bound of how many substeps a patch can write before a neighbor
  /// with another step size reads them), the same for all patches of the
  /// `patch_table`
  static size_t number_of_buffers(
      const evolution::patches::PatchTable<3>& patch_table);

  /// Whether the patch has faces with neighbors of other equal-rate regions
  bool empty() const { return neighbors_.empty(); }

  /// Whether each of the `DgPatchElements::exchanged_faces()` is one of the
  /// faces with neighbors of other equal-rate regions
  const std::vector<bool>& exchanged() const { return exchanged_; }

  /// The slots of the elements whose faces in each direction have one
  /// neighbor (one mortar), in another equal-rate region: their corrections
  /// aren't part of the time derivative. (Faces with several mortars may
  /// have neighbors in the region too.)
  const std::vector<std::vector<size_t>>& slots() const { return slots_; }

  /// The slots of the elements whose faces in each direction have their data
  /// on their points (not on mortars) and a neighbor in another equal-rate
  /// region, whose data the patch doesn't gather
  const std::vector<std::vector<size_t>>& unprojected_slots() const {
    return unprojected_slots_;
  }

  /// The neighbor patches with other equal-rate regions, in increasing order
  std::vector<size_t> neighbor_patches() const;

  /// The groups of the faces with neighbors of other equal-rate regions: for
  /// each neighbor patch and direction, the direction (index in the face
  /// directions) and the slots of the elements whose faces in that direction
  /// have neighbors in that patch
  std::vector<std::pair<size_t, std::vector<size_t>>> groups() const;

  /// Write the packaged data of the faces into the next substep of the
  /// outboxes, from the packaged data of the faces in each direction (the
  /// first `batches`), projected onto the mortars of the faces with mortars.
  /// The patch notifies the neighbors with `buffer()` after waiting for the
  /// device.
  void write(const Kokkos::DefaultExecutionSpace& exec,
             const std::vector<ConstView>& batches);
  /// The substep of the outboxes that the last `write()` wrote
  size_t buffer() const { return buffer_; }

  /// The data of the last `write()` for the remote neighbors with other step
  /// ratios (see `evolution::patches::RemoteOutboxes::data()`), after the
  /// patch waited for the device
  std::vector<std::pair<size_t, evolution::patches::RemoteData>> remote_data() {
    return remote_outboxes_.data();
  }

  /// The neighbors with other equal-rate regions that read the data in device
  /// memory (those in the process), in increasing order
  std::vector<size_t> device_neighbor_patches() const;

  /// Call after the patch waited for the device: the copies of the data of
  /// remote neighbors that `receive()` enqueued before have completed
  void device_waited();

  /*!
   * \brief Read the data of the neighbors that the time stepper needs before
   * the patch takes the substep to `next_time_step_id`, as an element does
   * for its mortars (`LtsTimeStepper::neighbor_data_required`), from the
   * notices in the `inbox` (or the data of remote neighbors in the
   * `remote_inbox`), which are removed. Returns whether all of it was there.
   *
   * \details A neighbor's data of a substep is valid until its next substep,
   * whose `TimeStepId` comes with the data. The data is gathered
   * from the neighbor's outboxes on `exec`, so the neighbor must not write
   * the substep of its outbox again before the patch's next wait for the
   * device: it can't, since it would need the patch's later data first, as
   * long as the outboxes hold `number_of_buffers()` substeps.
   */
  bool receive(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
      gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
          remote_inbox,
      const LtsTimeStepper& time_stepper, const TimeStepId& time_step_id,
      const TimeStepId& next_time_step_id);

  /// Record the patch's packaged data of the faces and the magnitudes of
  /// their normals (in the batches of each direction) at the substep
  /// `time_step_id` with the `integration_order` of its step
  void record(const Kokkos::DefaultExecutionSpace& exec,
              const TimeStepId& time_step_id, size_t integration_order,
              const std::vector<PackagedData>& packaged_data,
              const std::vector<MagnitudeView>& magnitudes_of_normals);

  /// Add the boundary corrections of local time stepping for the step of
  /// size `time_step` after the update of the variables, filtered with the
  /// `filter` and lifted with the `lift`, as
  /// `evolution::dg::Actions::ApplyLtsBoundaryCorrections` does
  void add_boundary_delta(const Kokkos::DefaultExecutionSpace& exec,
                          const LtsTimeStepper& time_stepper,
                          const TimeDelta& time_step, const Filter& filter,
                          const Lift& lift);

  /// Add the boundary corrections of local time stepping to the dense output
  /// at `time`, lifted with the `lift` (unfiltered, as on the host)
  void add_dense_output(const Kokkos::DefaultExecutionSpace& exec,
                        const LtsTimeStepper& time_stepper, double time,
                        const Lift& lift);

  /// Remove the entries of the histories that the time stepper no longer
  /// needs, after the update and dense output of a substep
  void clean(const LtsTimeStepper& time_stepper);

  /// Serializes the histories of the faces (their bookkeeping, the data of
  /// their entries, the couplings computed so far and the neighbors' next
  /// substeps), which a patch rebuilt after a restart takes over with
  /// `restore()`. The exchange and the scratch data are rebuilt instead.
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  /// Take over the histories of the faces of the deserialized `checkpointed`
  /// faces of the same patch (see `pup()`). ERRORs if they aren't those of
  /// the same faces.
  void restore(LtsFaces checkpointed);

 private:
  // The couplings of the pairs of data of a neighbor in one direction, each
  // the boundary corrections of the pair's faces, filtered or not (see
  // `coupling()`), times the magnitude of the normal of the local data:
  // indexed by face point, component, face and entry
  using CouplingStorage = Kokkos::View<double****, Kokkos::LayoutLeft,
                                       Kokkos::DefaultExecutionSpace>;

  // The projections of the data of a group of faces with mortars (of one
  // mesh, onto mortars of one mesh and size) onto their mortars and back, and
  // scratch data: the patch's packaged data on the faces and on the mortars
  // (written into the outboxes), and the corrections of a coupling on the
  // faces
  struct Projection {
    DeviceMatrixStages to_mortar{};
    DeviceMatrixStages from_mortar{};
    PackagedData local_on_faces{};
    PackagedData local_on_mortars{};
    Corrections corrections_on_faces{};
  };

  // A neighbor patch with another equal-rate region
  struct Neighbor {
    size_t patch = 0;
    // The groups of faces with the neighbor: the direction (index of the face
    // directions) of each, the slots of their elements (the faces of the
    // compact batches) and, with several meshes, their numbers of points.
    // The faces of a group have their data either on their points (padded
    // with several meshes) or on mortars (see `Projection`), with
    // `data_points` points, and `face_points` points.
    std::vector<size_t> faces{};
    std::vector<std::vector<size_t>> host_slots{};
    std::vector<Kokkos::View<size_t*>> slots{};
    std::vector<size_t> face_points{};
    std::vector<size_t> data_points{};
    std::vector<std::optional<Projection>> projections{};
    // The group (see `groups()`) of the first of the `faces`
    size_t first_group = 0;
    std::vector<Kokkos::View<size_t*>> points{};
    TimeSteppers::BoundarySlotHistory history{};
    // The data of the slots of the history, for each of the `faces`
    std::vector<std::vector<PackagedData>> local{};
    std::vector<std::vector<Kokkos::View<double**>>> local_magnitudes{};
    std::vector<std::vector<PackagedData>> remote{};
    // The couplings: for each of the `faces` their storage, and the entry of
    // each pair of slots (local, remote), with the free entries
    std::vector<CouplingStorage> couplings{};
    std::map<std::pair<size_t, size_t>, size_t> coupling_entries{};
    std::vector<size_t> free_entries{};
    size_t number_of_entries = 0;
    // Scratch data for each of the `faces`: the corrections of a coupling
    // and the weighted sum of the couplings
    std::vector<Corrections> corrections{};
    std::vector<Corrections> sums{};
    // The `TimeStepId` of the neighbor's next data (that of its next
    // substep after the last data read), as `Tags::MortarNextTemporalId`
    std::optional<TimeStepId> next_remote_id{};
    // For a remote neighbor, the copy of its outboxes in device memory that
    // the data of a message is copied to and read from (see
    // `set_remote_device_outbox()`), and the host data of the messages whose
    // copies may not have completed yet (until the patch's next wait for the
    // device)
    bool is_remote = false;
    Kokkos::View<double*> remote_copy{};
    std::vector<std::vector<double>> host_data_in_flight{};

    // Serializes the neighbor and the histories of its faces (see
    // `LtsFaces::pup()`)
    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);
  };

  // The entry of the coupling of the local data in `local_slot` with the
  // remote data in `remote_slot`, computed (with the `filter` if given) if it
  // isn't there yet. As on the host, a coupling first computed for dense
  // output stays unfiltered.
  size_t coupling(const Kokkos::DefaultExecutionSpace& exec,
                  gsl::not_null<Neighbor*> neighbor, size_t local_slot,
                  size_t remote_slot, const Filter* filter);
  // Read the next data of a neighbor in the process (from its notice in the
  // `inbox`) or of a remote neighbor (from its message in the
  // `remote_inbox`) into a new remote entry, whose compact batches start at
  // `first_batch` of the exchange. Returns false if it isn't there yet.
  bool receive_local(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<Neighbor*> neighbor,
      gsl::not_null<evolution::patches::Tags::LtsDataInbox::type*> inbox,
      size_t first_batch);
  bool receive_remote(
      const Kokkos::DefaultExecutionSpace& exec,
      gsl::not_null<Neighbor*> neighbor,
      gsl::not_null<evolution::patches::Tags::LtsRemoteDataInbox::type*>
          remote_inbox,
      size_t first_batch);
  // A new remote entry of the substep `time_step_id`, whose next substep is
  // `next_time_step_id`, returning its slot (whose storage it allocates if
  // needed)
  size_t insert_remote(const Kokkos::DefaultExecutionSpace& exec,
                       gsl::not_null<Neighbor*> neighbor,
                       const TimeStepId& time_step_id,
                       const TimeStepId& next_time_step_id,
                       size_t integration_order) const;
  // Forget the couplings of the data that a new entry replaces in its slot
  static void forget_couplings(gsl::not_null<Neighbor*> neighbor,
                               std::optional<size_t> local_slot,
                               std::optional<size_t> remote_slot);
  void add_terms(const Kokkos::DefaultExecutionSpace& exec,
                 gsl::not_null<Neighbor*> neighbor,
                 const std::vector<TimeSteppers::BoundarySlotTerm>& terms,
                 const Filter* filter, const Lift& lift);

  size_t patch_ = 0;
  BoundaryTerms boundary_terms_{};
  std::vector<bool> exchanged_{};
  std::vector<std::vector<size_t>> slots_{};
  std::vector<std::vector<size_t>> unprojected_slots_{};
  std::vector<size_t> face_points_{};
  std::vector<Neighbor> neighbors_{};
  evolution::dg::dg_patch::DeviceFaceExchange exchange_{};
  evolution::patches::RemoteOutboxes remote_outboxes_{};
  size_t buffer_ = 0;
  // The step of the patch at the last `receive()`, and whether it was in the
  // self start
  double step_ = 0.0;
  bool self_starting_ = false;
  // Scratch data of the faces in each direction (all elements, zero but for
  // the faces with neighbors of other regions): the corrections of a coupling
  // for the filters, the sums for the lift, and a magnitude of the normal of
  // one
  std::vector<Corrections> filtered_{};
  std::vector<Corrections> sums_{};
  std::vector<Kokkos::View<double**>> ones_{};
};
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
