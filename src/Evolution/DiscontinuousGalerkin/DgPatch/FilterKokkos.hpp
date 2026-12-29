// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PatchMeshesKokkos.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace Filters {
template <size_t Dim, typename TagList>
class Filter;
}  // namespace Filters
/// \endcond

namespace evolution::dg::dg_patch {
namespace FilterKokkos_detail {
// A linear operator that acts on each component separately, applied to the
// values of up to `number_of_components` components at the grid points
struct Operator {
  size_t number_of_components = 0;
  std::function<std::vector<DataVector>(const std::vector<DataVector>&)>
      apply{};
};

// What a dimension of the points that a filter acts on is: a line (Legendre,
// Chebyshev or Fourier), the radius or the angle of a disk (ZernikeB2), or
// absent (extent 1, the normal dimension of a face)
enum class DimensionKind { Line, DiskRadius, DiskAngle, Absent };

// The kinds of the dimensions of the `mesh`, or of the face of the mesh in
// the `direction` (with the normal dimension absent)
std::array<DimensionKind, 3> dimension_kinds(
    const Mesh<3>& mesh, const std::optional<Direction<3>>& direction);

// The stages of `DeviceMatrixStages` that apply the `filter` to the points
// with the `extents`, of the `kinds`. The filter must be a product of
// operators in the lines and the disk, each of which keeps constants, which
// `check_stages` verifies. The matrices are extracted by applying the filter
// to a delta function in one dimension (times a Fourier mode in a disk's
// angle) and constants in the others.
std::vector<DeviceMatrixStages::Stage> filter_stages(
    const Operator& filter, const Index<3>& extents,
    const std::array<DimensionKind, 3>& kinds);

// The `stages` applied on the host to the `data` with the `extents`
DataVector apply_stages(const std::vector<DeviceMatrixStages::Stage>& stages,
                        const Index<3>& extents, const DataVector& data);

// Pseudo-random values in [-1, 1] at the points of `number_of_points`, from
// the `seed`
DataVector random_values(size_t number_of_points, size_t seed);

// ERRORs if the `stages` (on the `extents`) don't give the filter's
// `expected` values on the `data`, naming the `filter_name` and `where`
void check_stages(const std::vector<DeviceMatrixStages::Stage>& stages,
                  const Index<3>& extents, const DataVector& data,
                  const DataVector& expected, const std::string& filter_name,
                  const std::string& where);
}  // namespace FilterKokkos_detail

/*!
 * \brief A spectral filter (`Filters::Filter`) of some elements of a DG patch
 * on the device, in the volume and on the faces.
 *
 * \details The filter is applied as the host applies it to an element: in the
 * volume to the evolved variables after the update of a substep (as
 * `dg::Actions::SpectralFilter`), and on the faces to the boundary
 * corrections before lifting (as `ApplyBoundaryCorrections`), in the substeps
 * that the filter chooses. DG patches use global time stepping with one step
 * per slab, so the step number within the slab is 0.
 *
 * The filter is a sequence of stages of 1D matrices (`DeviceMatrixStages`),
 * extracted from the host filter on construction (see `make_device_filter`)
 * and checked against it on pseudo-random data, so the device applies the same
 * linear operator as the host, to roundoff. This supports filters that act on
 * each component separately and are products of operators in each line
 * (Legendre, Chebyshev, Fourier) and in the disk (ZernikeB2) of the mesh, e.g.
 * `Filters::Hypercube`, `Filters::HollowCylinder` and
 * `Filters::FilledCylinder`. Filters that need Jacobians are an error;
 * `DeviceShellFilter` applies the TensorYlm filters of spherical shells (e.g.
 * `Filters::SphericalShell`).
 */
class DeviceFilter {
 public:
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;

  /// When the filter acts, as `Filters::Filter` says: on every substep, or
  /// at the end of the steps whose number within their slab is a multiple of
  /// the period (see `step_period`)
  struct Schedule {
    bool volume_on_substep = false;
    std::optional<size_t> volume_step_period{};
    bool boundary_on_substep = false;
    std::optional<size_t> boundary_step_period{};

    /// Whether the filter acts in the volume (on the faces) in a substep,
    /// which completes a step or not, of the step `step_number` within its
    /// slab (as `::Tags::StepNumberWithinSlab`)
    bool volume(const bool step_complete, const size_t step_number) const {
      return volume_on_substep or
             (step_complete and volume_step_period.has_value() and
              step_number % *volume_step_period == 0);
    }
    bool boundary(const bool step_complete, const size_t step_number) const {
      return boundary_on_substep or
             (step_complete and boundary_step_period.has_value() and
              step_number % *boundary_step_period == 0);
    }
  };

  /// The schedule of the `filter` (a `Filters::Filter`)
  template <typename Filter>
  static Schedule schedule_of(const Filter& filter) {
    return {.volume_on_substep = filter.apply_volume_filter_on_substep(),
            .volume_step_period = step_period(
                [&filter](const size_t step) {
                  return filter.apply_volume_filter_on_this_step(step);
                },
                filter.name()),
            .boundary_on_substep = filter.apply_boundary_filter_on_substep(),
            .boundary_step_period = step_period(
                [&filter](const size_t step) {
                  return filter.apply_boundary_filter_on_this_step(step);
                },
                filter.name())};
  }

  /// The period of the steps on which `on_this_step(step_number)` is true,
  /// for filters that act on the steps whose number within their slab is a
  /// multiple of a period (all of them so far), or `std::nullopt` if it is
  /// never true. ERRORs if it isn't periodic over the first steps.
  template <typename OnThisStep>
  static std::optional<size_t> step_period(const OnThisStep& on_this_step,
                                           const std::string& name) {
    constexpr size_t checked_steps = 1024;
    std::optional<size_t> period{};
    if (on_this_step(0)) {
      period = checked_steps;
      for (size_t step = 1; step < checked_steps; ++step) {
        if (on_this_step(step)) {
          period = step;
          break;
        }
      }
    }
    for (size_t step = 0; step < checked_steps; ++step) {
      if (on_this_step(step) != (period.has_value() and step % *period == 0)) {
        ERROR(
            "DG patches only support filters that act on the steps whose "
            "number within their slab is a multiple of a period, but the "
            "filter "
            << name << " acts on step " << step << " "
            << (on_this_step(step) ? "and" : "but not") << " on step 0.");
      }
    }
    return period;
  }

  DeviceFilter() = default;
  /// The filter with the `volume` stages (none if it doesn't filter the
  /// volume) on the `mesh` and the `face` stages for each of the
  /// `face_directions` (none if it doesn't filter the faces), acting on the
  /// elements in the `slots` of a patch of `number_of_elements`
  DeviceFilter(
      const Mesh<3>& mesh, const std::vector<Direction<3>>& face_directions,
      const std::optional<std::vector<DeviceMatrixStages::Stage>>&
          volume_stages,
      const std::optional<std::vector<std::vector<DeviceMatrixStages::Stage>>>&
          face_stages,
      Schedule schedule, std::vector<size_t> slots, size_t number_of_elements);

  /// The slots of the elements that the filter acts on
  const std::vector<size_t>& slots() const { return slots_; }

  /// @{
  /// When the filter acts, and its stages in the volume and on each face (as
  /// the constructor got them)
  const Schedule& schedule() const { return schedule_; }
  const std::optional<std::vector<DeviceMatrixStages::Stage>>& volume_stages()
      const {
    return volume_stages_;
  }
  const std::optional<std::vector<std::vector<DeviceMatrixStages::Stage>>>&
  face_stages() const {
    return face_stages_;
  }
  /// @}

  /// Whether the filter acts in the volume (on the faces) in a substep, which
  /// completes a step or not, of the step `step_number` within its slab
  bool filters_volume(bool step_complete, size_t step_number) const;
  bool filters_faces(bool step_complete, size_t step_number) const;

  /// Filter the `variables` (indexed by point, component and slot) of the
  /// filter's elements in place, enqueued on `exec`
  void apply_in_volume(const Kokkos::DefaultExecutionSpace& exec,
                       const View& variables);

  /// Filter the `corrections` (indexed by point, component and slot) on the
  /// face `face` (an index into the `face_directions`) of the filter's
  /// elements in place, enqueued on `exec`
  void apply_on_face(const Kokkos::DefaultExecutionSpace& exec, size_t face,
                     const View& corrections);

 private:
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             DeviceMatrixStages& stages, const View& data);

  Schedule schedule_{};
  std::optional<std::vector<DeviceMatrixStages::Stage>> volume_stages_{};
  std::optional<std::vector<std::vector<DeviceMatrixStages::Stage>>>
      face_stages_{};
  std::optional<DeviceMatrixStages> volume_{};
  std::vector<DeviceMatrixStages> faces_{};
  std::vector<size_t> slots_{};
  // The slots on the device, empty if the filter acts on all elements
  Kokkos::View<size_t*> device_slots_{};
  // The data of the filter's elements and the filtered data, reused while
  // their sizes don't grow
  std::array<Kokkos::View<double*>, 2> buffers_{};
};

/*!
 * \brief The same filter on the elements of several meshes of a DG patch (a
 * prototype of patches with several meshes, see `PatchMeshes`), with one
 * launch in the volume and one on each face.
 *
 * \details `filters[k]` is the filter (see `DeviceFilter`) of the elements of
 * the mesh `mesh_indices[k]` of the patch with the `meshes`, with their slots
 * relative to the mesh's first slot, all with the same schedule. The volume
 * data are batches of all grid points, and the faces' data is padded (see
 * `PatchMeshes`). Each team of threads filters a component of an element in
 * scratch memory with its mesh's stages, as `DeviceMatrixStages` does, so the
 * results are the same.
 */
class DeviceFiltersOfSeveralMeshes {
 public:
  using View = DeviceFilter::View;

  DeviceFiltersOfSeveralMeshes() = default;
  DeviceFiltersOfSeveralMeshes(const Kokkos::DefaultExecutionSpace& exec,
                               const PatchMeshes& meshes,
                               const std::vector<Direction<3>>& face_directions,
                               const std::vector<const DeviceFilter*>& filters,
                               const std::vector<size_t>& mesh_indices);

  /// As those of `DeviceFilter`
  bool filters_volume(bool step_complete, size_t step_number) const;
  bool filters_faces(bool step_complete, size_t step_number) const;

  /// Filter the batches of all grid points of the `variables`, enqueued on
  /// `exec`
  void apply_in_volume(const Kokkos::DefaultExecutionSpace& exec,
                       const View& variables) const;

  /// Filter the (padded) `corrections` on the face `face` (an index into the
  /// `face_directions`), enqueued on `exec`
  void apply_on_face(const Kokkos::DefaultExecutionSpace& exec, size_t face,
                     const View& corrections) const;

 private:
  // The stages of each filter in the volume or on a face, with their
  // matrices in `data`, and the largest buffer
  struct Operator {
    Kokkos::View<const PartialDerivativesKokkos_detail::MeshStages*> stages{};
    Kokkos::View<const double*> data{};
    uint32_t buffer_points = 0;
  };
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             const Operator& filter_operator, const View& data,
             bool volume) const;

  DeviceFilter::Schedule schedule_{};
  // The slots of the filtered elements, the filter of each and the first grid
  // point of each slot
  Kokkos::View<const size_t*> slots_{};
  Kokkos::View<const uint32_t*> filter_of_element_{};
  Kokkos::View<const size_t*> offsets_{};
  std::optional<Operator> volume_{};
  std::vector<Operator> faces_{};
};

/*!
 * \brief The `filter` on the device (see `DeviceFilter`) of the elements in the
 * `slots` of a DG patch with `number_of_elements` and the `mesh`, whose faces
 * are in the `face_directions` (see `DgPatchElements::face_directions()`).
 *
 * \details Only the parts that the filter applies (volume or faces, in any
 * substep or step) are extracted. ERRORs if the filter isn't supported on the
 * device or if its stages don't reproduce the host filter.
 */
template <typename TagList>
DeviceFilter make_device_filter(
    const Filters::Filter<3, TagList>& filter, const Mesh<3>& mesh,
    const std::vector<Direction<3>>& face_directions, std::vector<size_t> slots,
    size_t number_of_elements);
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
