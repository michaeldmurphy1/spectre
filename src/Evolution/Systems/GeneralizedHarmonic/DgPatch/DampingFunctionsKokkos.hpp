// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "PointwiseFunctions/ConstraintDamping/DampingFunction.hpp"
#include "PointwiseFunctions/ConstraintDamping/GaussianSum.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/DeviceParametersKokkos.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

#ifdef SPECTRE_KOKKOS
namespace gh::dg_patch {
/*!
 * \brief The constraint damping functions \f$\gamma_0\f$, \f$\gamma_1\f$ and
 * \f$\gamma_2\f$ of a patch, as sums of Gaussians on the device.
 *
 * \details The functions must be sums of Gaussians (see
 * `ConstraintDamping::DampingFunction::as_gaussian_sum()`, an ERROR
 * otherwise), whose parameters `update()` evaluates at the time of each
 * substep.
 */
class DampingFunctions {
 public:
  using Functions = std::array<
      std::unique_ptr<ConstraintDamping::DampingFunction<3, Frame::Grid>>, 3>;

  DampingFunctions() = default;
  DampingFunctions(const DampingFunctions&) = delete;
  DampingFunctions& operator=(const DampingFunctions&) = delete;
  DampingFunctions(DampingFunctions&&) = default;
  DampingFunctions& operator=(DampingFunctions&&) = default;
  ~DampingFunctions() = default;

  /// Copies of the `functions`, which are checked to be sums of Gaussians at
  /// the `time` (`label` names the device memory of their parameters)
  DampingFunctions(
      const std::array<
          const ConstraintDamping::DampingFunction<3, Frame::Grid>*, 3>&
          functions,
      const double time, const domain::FunctionsOfTimeMap& functions_of_time,
      std::string label)
      : gaussian_sums_(std::move(label)) {
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(functions_, i) = gsl::at(functions, i)->get_clone();
      (void)gsl::at(functions_, i)->as_gaussian_sum(time, functions_of_time);
    }
  }

  /// Enqueue setting the parameters of the sums of Gaussians on the device to
  /// those at the `time` on `exec`
  void update(const Kokkos::DefaultExecutionSpace& exec, const double time,
              const domain::FunctionsOfTimeMap& functions_of_time) {
    std::array<ConstraintDamping::GaussianSum<3>, 3> gaussian_sums{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(gaussian_sums, i) =
          gsl::at(functions_, i)->as_gaussian_sum(time, functions_of_time);
    }
    gaussian_sums_.set(exec, gaussian_sums);
  }

  /// The functions on the host
  const Functions& functions() const { return functions_; }

  /// The sums of Gaussians on the device (see `update()`)
  auto device_array() const { return gaussian_sums_.device_array(); }

 private:
  Functions functions_{};
  DeviceParameters<std::array<ConstraintDamping::GaussianSum<3>, 3>>
      gaussian_sums_{};
};
}  // namespace gh::dg_patch
#endif  // SPECTRE_KOKKOS
