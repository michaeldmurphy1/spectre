// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS

/*!
 * \brief Apply a 1D matrix in each dimension to many components of a batch of
 * elements in device memory, as `apply_matrices` does on the host.
 *
 * \details The data is indexed by grid point, component and element, as the
 * storage of a `BatchedVariables`, with the first dimension varying fastest
 * within the grid points of a component. An empty matrix stands for the
 * identity in that dimension, which is skipped. The dimensions are applied one
 * at a time (cost \f$\sim N^{d+1}\f$ per component rather than \f$N^{2d}\f$),
 * each in one kernel over all components and elements, so applying all three
 * matrices enqueues three kernels.
 *
 * The matrices are copied to the device once on construction. The
 * intermediate results of the dimensions are kept in buffers that are
 * allocated in the first `apply` and reused while the number of components
 * and elements doesn't grow, so repeated calls don't allocate.
 */
class DeviceApplyMatrices {
 public:
  using View = Kokkos::View<double***, Kokkos::LayoutStride>;
  using ConstView = Kokkos::View<const double***, Kokkos::LayoutStride>;

  DeviceApplyMatrices() = default;
  /// `matrices[d]` maps the `source_extents[d]` points in dimension `d` to
  /// `matrices[d].rows()` points. If `source_components` isn't empty, `apply`
  /// reads only these components of the source, and writes them to the
  /// components `0, 1, ...` of the destination, e.g. to project the
  /// components of a row of a tensor.
  DeviceApplyMatrices(const std::array<Matrix, 3>& matrices,
                      const Index<3>& source_extents,
                      const std::vector<size_t>& source_components = {});

  /// The extents of the result
  const Index<3>& destination_extents() const { return destination_extents_; }

  /// Apply the matrices to `source` and write the result to `destination`,
  /// enqueued on `exec`. Both have the same number of elements and (unless
  /// `source_components` were given) components, and `source` has the points
  /// of `source_extents` and `destination` those of `destination_extents()`.
  /// `destination` must not overlap `source`.
  void apply(const Kokkos::DefaultExecutionSpace& exec, const View& destination,
             const ConstView& source);

 private:
  // Indexed by (matrix, row, column), with one matrix
  std::array<Kokkos::View<double***, Kokkos::LayoutRight>, 3> matrices_{};
  std::array<bool, 3> is_identity_{};
  Index<3> source_extents_{};
  Index<3> destination_extents_{};
  // Empty to read all components
  Kokkos::View<size_t*> source_components_{};
  std::array<Kokkos::View<double***, Kokkos::LayoutLeft>, 2> buffers_{};
};

namespace ApplyMatricesKokkos_detail {
// A stage of a `DeviceMatrixStages` as the kernel that applies all stages at
// once reads it: the extents before and after the stage, and the offsets of
// its matrices (indexed by matrix, row, column) and scale in the arrays of
// all stages
struct FusedStage {
  Kokkos::Array<uint32_t, 3> source_extents{};
  Kokkos::Array<uint32_t, 3> destination_extents{};
  uint32_t dimension = 0;
  uint32_t mode_dimension = 0;
  uint32_t scale_dimension = 0;
  uint32_t rows = 0;
  uint32_t columns = 0;
  bool one_matrix = true;
  bool scaled = false;
  size_t matrices = 0;
  size_t scale = 0;
};
}  // namespace ApplyMatricesKokkos_detail

/*!
 * \brief A linear operator on the grid points of a 3D mesh, applied to many
 * components of a batch of elements in device memory as a sequence of stages,
 * each of which applies a 1D matrix in one dimension.
 *
 * \details This generalizes `DeviceApplyMatrices` to operators that aren't
 * tensor products of 1D matrices but are products of operators that act in one
 * dimension at a time, e.g. spectral operators that transform to a modal
 * representation in one dimension, act in another dimension depending on the
 * mode, and transform back. In a stage (see `Stage`), the matrix may depend on
 * the index of the grid point in another dimension (the mode dimension), and
 * the result may be scaled by a factor that depends on the index in some
 * dimension.
 *
 * The data is laid out as for `DeviceApplyMatrices`. With several stages, one
 * kernel applies all of them: a team of threads applies them to one
 * component of one element at the points along the dimensions that the
 * stages act in (for each point in the other dimensions), with the
 * intermediate results in scratch memory, if they fit in 48 KB. Otherwise,
 * each stage is one kernel over all components and elements, with the
 * intermediate results in two buffers that are allocated in the first `apply`
 * and reused while the number of components and elements doesn't grow. Both
 * give the same results, bit for bit.
 */
class DeviceMatrixStages {
 public:
  using View = DeviceApplyMatrices::View;
  using ConstView = DeviceApplyMatrices::ConstView;

  /*!
   * One stage of the operator:
   * \f$v_{\ldots i \ldots} = s_{j} \sum_k M^{(m)}_{ik} u_{\ldots k \ldots}\f$,
   * where \f$i\f$ and \f$k\f$ index the points in the `dimension`, \f$m\f$ is
   * the index of the point in the `mode_dimension` (if there are several
   * `matrices`), and \f$j\f$ the index of the point in the `scale_dimension`
   * (if there is a `scale`).
   */
  struct Stage {
    /// The dimension in which the matrices act
    size_t dimension = 0;
    /// One matrix, or one matrix per point in the `mode_dimension`, all with
    /// the same size. The number of columns is the number of points in the
    /// `dimension` before the stage, and the number of rows after it.
    std::vector<Matrix> matrices{};
    /// The dimension whose index chooses the matrix, if there are several
    std::optional<size_t> mode_dimension{};
    /// Empty, or a factor per point in the `scale_dimension` (after the stage)
    std::vector<double> scale{};
    size_t scale_dimension = 0;
  };

  DeviceMatrixStages() = default;
  /// The operator that applies the `stages` in order to data with the
  /// `source_extents`. The matrices are copied to the device.
  DeviceMatrixStages(const std::vector<Stage>& stages,
                     const Index<3>& source_extents);

  /// The extents of the source and of the result
  const Index<3>& source_extents() const { return source_extents_; }
  const Index<3>& destination_extents() const { return destination_extents_; }

  /// Apply the operator to `source` and write the result to `destination`,
  /// enqueued on `exec`. Both have the same number of components and
  /// elements, and must not overlap.
  void apply(const Kokkos::DefaultExecutionSpace& exec, const View& destination,
             const ConstView& source);

 private:
  struct DeviceStage {
    size_t dimension = 0;
    Kokkos::View<double***, Kokkos::LayoutRight> matrices{};
    size_t mode_dimension = 0;
    Kokkos::View<double*> scale{};
    size_t scale_dimension = 0;
  };
  std::vector<DeviceStage> stages_{};
  Index<3> source_extents_{};
  Index<3> destination_extents_{};
  // For the kernel that applies all stages: the stages, the dimensions they
  // act in, and the largest number of points in those dimensions
  Kokkos::View<ApplyMatricesKokkos_detail::FusedStage*> fused_stages_{};
  Kokkos::View<double*> fused_matrices_{};
  Kokkos::View<double*> fused_scales_{};
  std::array<bool, 3> acted_on_{};
  size_t max_subgrid_points_ = 0;
  std::array<Kokkos::View<double***, Kokkos::LayoutLeft>, 2> buffers_{};
};
#endif  // SPECTRE_KOKKOS
