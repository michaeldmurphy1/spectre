// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/FixConservativesOnDeviceKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FixConservativesOnDeviceKokkos.tpp"

#include <cstddef>
#include <string>
#include <type_traits>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeferredPointwiseStatusKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/PointwiseStatus.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FixConservatives.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Evolution/VariableFixing/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/MagneticFieldTreatment.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Kokkos/ScratchViewKokkos.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"

namespace grmhd::ValenciaDivClean {
namespace FixConservativesOnDevice_detail {
// Whether to assume a non-zero magnetic field on each element, as
// `FixConservatives::assume_non_zero_magnetic_field` decides for an element
Kokkos::View<const bool*> assume_non_zero_magnetic_field_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const typename ::Tags::PatchView<Tags::TildeB<>>::type& tilde_b,
    const FixConservatives& fix_conservatives,
    Kokkos::View<bool*>* const scratch,
    const Kokkos::View<const size_t*>& element_offsets) {
  const size_t number_of_grid_points = get<0>(tilde_b).extent(0);
  const size_t number_of_elements = get<0>(tilde_b).extent(1);
  const Kokkos::View<bool*> result = scratch_view(
      exec, scratch, "AssumeNonZeroMagneticField", number_of_elements);
  if (fix_conservatives.magnetic_field_treatment() !=
      hydro::MagneticFieldTreatment::CheckIfZero) {
    Kokkos::deep_copy(exec, result,
                      fix_conservatives.magnetic_field_treatment() ==
                          hydro::MagneticFieldTreatment::AssumeNonZero);
    return result;
  }
  const auto tilde_b_x = get<0>(tilde_b);
  const auto tilde_b_y = get<1>(tilde_b);
  const auto tilde_b_z = get<2>(tilde_b);
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  if (element_offsets.extent(0) > 0) {
    ASSERT(number_of_grid_points == 1,
           "With element offsets the batch must hold one grid point per "
           "element, not "
               << number_of_grid_points);
    Kokkos::parallel_for(
        "AssumeNonZeroMagneticField",
        TeamPolicy(exec, static_cast<int>(element_offsets.extent(0) - 1),
                   Kokkos::AUTO),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const auto k = static_cast<size_t>(team.league_rank());
          const size_t first = element_offsets(k);
          const size_t end = element_offsets(k + 1);
          double max_abs_tilde_b = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, first, end),
              [&](const size_t p, double& local_max) {
                local_max = Kokkos::max(
                    local_max,
                    Kokkos::max(Kokkos::abs(tilde_b_x(0, p)),
                                Kokkos::max(Kokkos::abs(tilde_b_y(0, p)),
                                            Kokkos::abs(tilde_b_z(0, p)))));
              },
              Kokkos::Max<double>(max_abs_tilde_b));
          const bool non_zero = max_abs_tilde_b > 0.0;
          Kokkos::parallel_for(Kokkos::TeamThreadRange(team, first, end),
                               [&](const size_t p) { result(p) = non_zero; });
        });
    return result;
  }
  Kokkos::parallel_for(
      "AssumeNonZeroMagneticField",
      TeamPolicy(exec, static_cast<int>(number_of_elements), Kokkos::AUTO),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const auto e = static_cast<size_t>(team.league_rank());
        double max_abs_tilde_b = 0.0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, number_of_grid_points),
            [&](const size_t i, double& local_max) {
              local_max = Kokkos::max(
                  local_max,
                  Kokkos::max(Kokkos::abs(tilde_b_x(i, e)),
                              Kokkos::max(Kokkos::abs(tilde_b_y(i, e)),
                                          Kokkos::abs(tilde_b_z(i, e)))));
            },
            Kokkos::Max<double>(max_abs_tilde_b));
        Kokkos::single(Kokkos::PerTeam(team),
                       [&]() { result(e) = max_abs_tilde_b > 0.0; });
      });
  return result;
}
}  // namespace FixConservativesOnDevice_detail

namespace {
// ERRORs with the variables before fixing at the failed grid point, which
// `point(tmpl::type_<Tag>{})` returns. `is_first` is whether it is the first
// failure, else any.
template <typename Point>
[[noreturn]] void error_fixing_conservatives(
    const PointwiseStatusSummary& status, const size_t number_of_grid_points,
    const std::string& element_description, const bool is_first,
    const Point& point) {
  ERROR(
      "Failed to fix conserved variables on the device because the root "
      "finder failed to find the lorentz factor at "
      << status.number_of_failures << " of " << number_of_grid_points
      << " grid points. At " << (is_first ? "the first one" : "one of them")
      << ", grid point " << status.first_failed_grid_point << " of "
      << element_description
      << ":\n  tilde_d = " << point(tmpl::type_<Tags::TildeD>{})
      << "\n  tilde_ye = " << point(tmpl::type_<Tags::TildeYe>{})
      << "\n  tilde_tau = " << point(tmpl::type_<Tags::TildeTau>{})
      << "\n  tilde_s =\n"
      << point(tmpl::type_<Tags::TildeS<>>{}) << "\n  tilde_b =\n"
      << point(tmpl::type_<Tags::TildeB<>>{}) << "\n  spatial_metric =\n"
      << point(tmpl::type_<gr::Tags::SpatialMetric<DataVector, 3>>{})
      << "\n  inv_spatial_metric =\n"
      << point(tmpl::type_<gr::Tags::InverseSpatialMetric<DataVector, 3>>{})
      << "\n  sqrt_det_spatial_metric = "
      << point(tmpl::type_<gr::Tags::SqrtDetSpatialMetric<DataVector>>{})
      << "\nRun on the host for the details of the root find.");
}
}  // namespace

void error_fixing_conservatives_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const PointwiseStatusSummary& status,
    const PatchVariables<FixConservativesOnDeviceTags>& conservatives,
    const typename ::Tags::PatchView<
        gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&
        inv_spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&
        sqrt_det_spatial_metric,
    const std::string& element_description) {
  ASSERT(status.number_of_failures > 0,
         "There is no failure to report: fix_conservatives_on_device "
         "succeeded at all grid points.");
  const size_t i = status.first_failed_grid_point;
  const size_t e = status.first_failed_element;
  error_fixing_conservatives(
      status,
      conservatives.number_of_grid_points() *
          conservatives.number_of_elements(),
      element_description, true, [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        const auto& batch_tensor = [&]() -> const auto& {
          if constexpr (std::is_same_v<
                            Tag, gr::Tags::SpatialMetric<DataVector, 3>>) {
            return spatial_metric;
          } else if constexpr (std::is_same_v<Tag,
                                              gr::Tags::InverseSpatialMetric<
                                                  DataVector, 3>>) {
            return inv_spatial_metric;
          } else if constexpr (std::is_same_v<Tag,
                                              gr::Tags::SqrtDetSpatialMetric<
                                                  DataVector>>) {
            return sqrt_det_spatial_metric;
          } else {
            return get<::Tags::PatchView<Tag>>(conservatives);
          }
        }();
        return extract_point_to_host(exec, batch_tensor, i, e);
      });
}

void error_fixing_conservatives_on_device(
    const DeferredPointwiseStatus<fix_conservatives_snapshot_tags>& status,
    const size_t number_of_grid_points,
    const std::string& element_description) {
  ASSERT(status.failed(),
         "There is no failure to report: fix_conservatives_on_device "
         "succeeded at all grid points.");
  const auto snapshot = status.snapshot();
  error_fixing_conservatives(
      status.summary(), number_of_grid_points, element_description, false,
      [&snapshot]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        return get<::Tags::AtIndex<Tag>>(snapshot);
      });
}
template PointwiseStatusSummary fix_conservatives_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    gsl::not_null<PatchVariables<FixConservativesOnDeviceTags>*> conservatives,
    const typename ::Tags::PatchView<
        gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&
        inv_spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&
        sqrt_det_spatial_metric,
    const FixConservatives& fix_conservatives,
    Kokkos::View<bool*>* per_element_scratch,
    const Kokkos::View<const size_t*>& element_offsets);
template void fix_conservatives_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    gsl::not_null<PatchVariables<FixConservativesOnDeviceTags>*> conservatives,
    gsl::not_null<DeferredPointwiseStatus<fix_conservatives_snapshot_tags>*>
        status,
    const typename ::Tags::PatchView<
        gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&
        inv_spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&
        sqrt_det_spatial_metric,
    const FixConservatives& fix_conservatives,
    Kokkos::View<bool*>* per_element_scratch,
    const Kokkos::View<const size_t*>& element_offsets);
}  // namespace grmhd::ValenciaDivClean
#endif  // SPECTRE_KOKKOS
