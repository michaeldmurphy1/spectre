// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ConstraintDampingTags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
#include "DataStructures/PatchVariablesKokkos.hpp"

namespace gh {
/*!
 * \brief The time derivative of the generalized harmonic system
 * (`gh::TimeDerivative`) with the harmonic gauge (\f$H_a = 0\f$) for a batch
 * of elements on the device.
 *
 * \details The kernels are written with tensor expressions in
 * `gh::time_derivative_kernels`, with the batches read and written at the grid
 * point of each thread (see `tenex::at_point`). The same source runs on the
 * host with `DataVector`s, which is unit tested against `gh::TimeDerivative`,
 * as is this class. With a mesh velocity, it also adds the advection term
 * \f$v^i \partial_i u\f$, which the evolution loop adds after
 * `gh::TimeDerivative` on the host (see `apply()`).
 *
 * A single kernel per grid point would hold hundreds of temporaries and spill
 * to local memory. Instead the time derivative is split into three kernels,
 * which communicate through a cache in device memory that is allocated once:
 * 1. the lapse, shift and inverse spatial metric, \f$\partial_t g_{ab}\f$,
 *    and from the Christoffel symbols of the first kind with the last index
 *    raised, \f$\Gamma_{ab}{}^c\f$, only what \f$\partial_t \Pi_{ab}\f$
 *    needs: their trace, the gauge constraint \f$C_a = \Gamma_{ab}{}^b\f$
 *    (for the harmonic gauge), and the contraction
 *    \f$\Gamma_{ac}{}^d \Gamma_{bd}{}^c\f$ (`ChristoffelContraction`, 10
 *    components instead of the 64 of \f$\Gamma_{ab}{}^c\f$);
 * 2. \f$\partial_t \Pi_{ab}\f$, with one thread per grid point that computes
 *    all ten components;
 * 3. \f$\partial_t \Phi_{iab}\f$.
 *
 * To keep few values in registers, the kernels read the cached values once
 * but recompute the cheap contractions of \f$\Pi\f$ and \f$\Phi\f$ with the
 * inverse metrics where they are used instead of storing them, and the
 * components of \f$\partial_t \Pi_{ab}\f$ with time indices are evaluated
 * separately (see `gh::time_derivative_kernels`). The kernels are compiled
 * separately for moving and static meshes, so that the static case doesn't
 * reserve registers for the mesh velocity. The tensor indices are compile-time
 * constants, so the compiler keeps the values in registers. The grid points of
 * a component are contiguous in memory (see `PatchVariables`), so neighboring
 * threads read neighboring values. The results differ from `gh::TimeDerivative`
 * by roundoff, because the terms are summed in a different order (e.g. the
 * contraction of the Christoffel symbols is summed on its own).
 *
 * \par Performance
 * Measured on a GH200 (Release with SPECTRE_DEBUG, about 2.5 million grid
 * points in elements of 125 to 4913 points, harmonic gauge, static mesh,
 * December 2026), these kernels took 1.05-1.065 times as long as
 * hand-written kernels of the same structure (with explicit loops over the
 * components, 1.84 ns per grid point), of
 * which ~2.5% are the bounds checks of `tenex::at_point`. At 4913 points per
 * element the metric kernel took 1.1 ms, the \f$\partial_t \Pi_{ab}\f$
 * kernel 2.2 ms and the \f$\partial_t \Phi_{iab}\f$ kernel 1.8 ms. The metric
 * and \f$\partial_t \Pi_{ab}\f$ kernels are capped at 168 registers per
 * thread (3 blocks of 128 threads per multiprocessor instead of 2), which
 * costs a few spills but raises the occupancy: the cap of the metric kernel
 * saves ~4.5% of the total time, and the one of \f$\partial_t \Pi_{ab}\f$
 * made the hand-written kernel ~12% faster. Storing the contractions of
 * \f$\Pi\f$ and \f$\Phi\f$ in registers spilled more and was slower, and so
 * was splitting the components of \f$\partial_t \Pi_{ab}\f$ among threads or
 * kernels, because the threads read the same inputs again (four kernels by
 * row \f$a\f$ moved 10.5 GB instead of 7.3 GB, ten kernels by component
 * 18.6 GB).
 * Ways to speed up \f$\partial_t \Pi_{ab}\f$ further:
 * - remove the spills while still reading each input once, e.g. by staging
 *   the values that all components use (\f$n^a\Pi_{ab}\f$, \f$g^{ab}\f$,
 *   \f$C_a\f$, ...) in shared memory for threads that each compute some
 *   components at the same grid points;
 * - split the terms (not the components) among kernels, so that each kernel
 *   reads different inputs, e.g. the terms with \f$\partial_i\Phi_{jab}\f$
 *   and \f$\partial_i\Pi_{ab}\f$ and the remaining ones.
 */
class TimeDerivativeOnDevice {
 public:
  static constexpr size_t dim = 3;
  template <typename Tag>
  using Batch = typename ::Tags::PatchView<Tag>::type;

  using spacetime_metric_tag = gr::Tags::SpacetimeMetric<DataVector, dim>;
  using pi_tag = Tags::Pi<DataVector, dim>;
  using phi_tag = Tags::Phi<DataVector, dim>;
  template <typename Tag>
  using deriv = ::Tags::deriv<Tag, tmpl::size_t<dim>, Frame::Inertial>;

  /// The mesh velocity, as a tensor
  struct MeshVelocity : db::SimpleTag {
    using type = tnsr::I<DataVector, dim, Frame::Inertial>;
  };

  TimeDerivativeOnDevice() = default;

  /// The contraction \f$\Gamma_{ac}{}^d \Gamma_{bd}{}^c\f$ of the Christoffel
  /// symbols of the first kind with the last index raised
  struct ChristoffelContraction : db::SimpleTag {
    using type = tnsr::aa<DataVector, dim, Frame::Inertial>;
  };

  /// The intermediate results in device memory
  using cache_tags =
      tmpl::list<gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, dim>,
                 gr::Tags::InverseSpatialMetric<DataVector, dim>,
                 ChristoffelContraction,
                 Tags::GaugeConstraint<DataVector, dim, Frame::Inertial>>;

  /*!
   * \brief Enqueue computing the time derivatives of the batch on `exec`.
   *
   * \details All arguments are batches with the same number of grid points and
   * elements. Without a `mesh_velocity` the mesh doesn't move. With a
   * `mesh_velocity` \f$v^i\f$, the time derivatives include the advection
   * term \f$v^i \partial_i u\f$ that the host adds after
   * `gh::TimeDerivative` (in the evolution loop), so that the moving mesh
   * needs no extra pass over the derivatives.
   */
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             const Batch<::Tags::dt<spacetime_metric_tag>>& dt_spacetime_metric,
             const Batch<::Tags::dt<pi_tag>>& dt_pi,
             const Batch<::Tags::dt<phi_tag>>& dt_phi,
             const Batch<deriv<spacetime_metric_tag>>& d_spacetime_metric,
             const Batch<deriv<pi_tag>>& d_pi,
             const Batch<deriv<phi_tag>>& d_phi,
             const Batch<spacetime_metric_tag>& spacetime_metric,
             const Batch<pi_tag>& pi, const Batch<phi_tag>& phi,
             const Batch<Tags::ConstraintGamma0>& gamma0,
             const Batch<Tags::ConstraintGamma1>& gamma1,
             const Batch<Tags::ConstraintGamma2>& gamma2,
             const std::optional<Batch<MeshVelocity>>& mesh_velocity);

  /// The intermediate results of the last `apply()`, e.g. for tests
  const PatchVariables<cache_tags>& cache() const { return cache_; }

 private:
  PatchVariables<cache_tags> cache_{};
};
}  // namespace gh
#endif  // SPECTRE_KOKKOS
