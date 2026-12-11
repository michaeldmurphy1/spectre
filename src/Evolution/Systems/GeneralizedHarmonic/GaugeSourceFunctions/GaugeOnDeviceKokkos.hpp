// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <optional>

#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"

#ifdef SPECTRE_KOKKOS
/// \cond
namespace gh::gauges {
class GaugeCondition;
}  // namespace gh::gauges
/// \endcond

namespace gh::gauges {
/*!
 * \brief The damped harmonic gauge (see `DampedHarmonic`) at a grid point, for
 * device kernels.
 *
 * \details Holds the options of a `DampedHarmonic` gauge condition and
 * evaluates the gauge source function \f$H_a\f$ and its spacetime derivative
 * \f$\partial_a H_b\f$ from the evolved variables at a grid point with the
 * same code as the host (`DampedHarmonicGauge_detail::damped_harmonic_impl`,
 * see `damped_harmonic()`). The inputs are computed as `gh::TimeDerivative`
 * computes them for the gauge: the 3+1 quantities from the spacetime metric,
 * and \f$\partial_t g_{ab}\f$ without the constraint terms.
 *
 * The operator is defined in `GaugeOnDeviceKokkos.tpp`, which device code that
 * calls it includes, so that it is inlined into the kernel.
 */
struct DampedHarmonicOnDevice {
  double spatial_decay_width;
  std::array<double, 3> amplitudes;
  std::array<int, 3> exponents;

  KOKKOS_FUNCTION void operator()(
      gsl::not_null<tnsr::a<double, 3, Frame::Inertial>*> gauge_h,
      gsl::not_null<tnsr::ab<double, 3, Frame::Inertial>*> d4_gauge_h,
      const tnsr::aa<double, 3, Frame::Inertial>& spacetime_metric,
      const tnsr::aa<double, 3, Frame::Inertial>& pi,
      const tnsr::iaa<double, 3, Frame::Inertial>& phi,
      const tnsr::I<double, 3, Frame::Inertial>& inertial_coords) const;
};

/*!
 * \brief The gauge condition for device code: `std::nullopt` for the harmonic
 * gauge (\f$H_a = 0\f$), or the `DampedHarmonicOnDevice` of a
 * `DampedHarmonic` gauge condition.
 *
 * \details ERRORs for other gauge conditions (e.g. `AnalyticChristoffel`,
 * which evaluates an analytic solution and takes spatial derivatives).
 */
std::optional<DampedHarmonicOnDevice> gauge_on_device(
    const GaugeCondition& gauge_condition);
}  // namespace gh::gauges
#endif  // SPECTRE_KOKKOS
