// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/GaugeOnDeviceKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <optional>

#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/DampedHarmonic.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Gauges.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/GaugeSourceFunctions/Harmonic.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/PrettyType.hpp"

namespace gh::gauges {
std::optional<DampedHarmonicOnDevice> gauge_on_device(
    const GaugeCondition& gauge_condition) {
  if (dynamic_cast<const Harmonic*>(&gauge_condition) != nullptr) {
    return std::nullopt;
  }
  if (const auto* const damped_harmonic =
          dynamic_cast<const DampedHarmonic*>(&gauge_condition);
      damped_harmonic != nullptr) {
    return DampedHarmonicOnDevice{damped_harmonic->spatial_decay_width(),
                                  damped_harmonic->amplitudes(),
                                  damped_harmonic->exponents()};
  }
  ERROR(
      "Device code only supports the Harmonic and DampedHarmonic gauges, but "
      "got "
      << pretty_type::get_runtime_type_name(gauge_condition));
}
}  // namespace gh::gauges
#endif  // SPECTRE_KOKKOS
