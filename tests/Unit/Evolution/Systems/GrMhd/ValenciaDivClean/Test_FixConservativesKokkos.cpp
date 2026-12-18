// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cmath>
#include <cstddef>
#include <random>
#include <type_traits>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeferredPointwiseStatusKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/PointwiseStatus.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FixConservatives.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/FixConservativesOnDeviceKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/MagneticFieldTreatment.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace Tags = grmhd::ValenciaDivClean::Tags;
using conservative_tags = grmhd::ValenciaDivClean::FixConservativesOnDeviceTags;
using metric_tags = tmpl::list<gr::Tags::SpatialMetric<DataVector, 3>,
                               gr::Tags::InverseSpatialMetric<DataVector, 3>,
                               gr::Tags::SqrtDetSpatialMetric<DataVector>>;

// The variables of a batch of elements on the device
struct DeviceBatch {
  PatchVariables<conservative_tags> conservatives;
  PatchVariables<metric_tags> metric;
};

DeviceBatch to_device(const std::vector<Variables<conservative_tags>>& cons,
                      const std::vector<Variables<metric_tags>>& metric) {
  const size_t num_points = cons.front().number_of_grid_points();
  ElementMajorPatchVariables<conservative_tags, Kokkos::HostSpace> host_cons{
      num_points, cons.size()};
  ElementMajorPatchVariables<metric_tags, Kokkos::HostSpace> host_metric{
      num_points, cons.size()};
  for (size_t e = 0; e < cons.size(); ++e) {
    Variables<conservative_tags> element_cons{};
    set_data_ref_to_element(make_not_null(&element_cons), host_cons, e);
    element_cons = cons[e];
    Variables<metric_tags> element_metric{};
    set_data_ref_to_element(make_not_null(&element_metric), host_metric, e);
    element_metric = metric[e];
  }
  DeviceBatch result{{num_points, cons.size()}, {num_points, cons.size()}};
  const Kokkos::DefaultExecutionSpace exec{};
  deep_copy(exec, make_not_null(&result.conservatives), host_cons);
  deep_copy(exec, make_not_null(&result.metric), host_metric);
  exec.fence();
  return result;
}

Variables<conservative_tags> element_to_host(
    const PatchVariables<conservative_tags>& conservatives, const size_t e) {
  ElementMajorPatchVariables<conservative_tags, Kokkos::HostSpace> host_cons{
      conservatives.number_of_grid_points(), conservatives.number_of_elements()};
  const Kokkos::DefaultExecutionSpace exec{};
  deep_copy(exec, make_not_null(&host_cons), conservatives);
  exec.fence();
  Variables<conservative_tags> element_cons{};
  set_data_ref_to_element(make_not_null(&element_cons), host_cons, e);
  return element_cons;
}

PointwiseStatusSummary fix_on_device(
    const gsl::not_null<DeviceBatch*> batch,
    const grmhd::ValenciaDivClean::FixConservatives& variable_fixer,
    const Kokkos::View<const size_t*>& element_offsets = {}) {
  return grmhd::ValenciaDivClean::fix_conservatives_on_device(
      Kokkos::DefaultExecutionSpace{}, make_not_null(&batch->conservatives),
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(
          batch->metric),
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
          batch->metric),
      get<::Tags::PatchView<gr::Tags::SqrtDetSpatialMetric<DataVector>>>(
          batch->metric),
      variable_fixer, nullptr, element_offsets);
}

// Random states, many of which need fixing, including the momentum density
Variables<conservative_tags> random_conservatives(
    const gsl::not_null<std::mt19937*> generator, const size_t num_points,
    const bool zero_magnetic_field) {
  std::uniform_real_distribution<> dist_d(1.e-12, 1.0);
  std::uniform_real_distribution<> dist_unit(0.0, 1.0);
  std::uniform_real_distribution<> dist_vector(-2.0, 2.0);
  Variables<conservative_tags> cons{num_points};
  get<Tags::TildeD>(cons) = make_with_random_values<Scalar<DataVector>>(
      generator, make_not_null(&dist_d), DataVector(num_points));
  get<Tags::TildeYe>(cons) = make_with_random_values<Scalar<DataVector>>(
      generator, make_not_null(&dist_unit), DataVector(num_points));
  get(get<Tags::TildeYe>(cons)) *= 0.5 * get(get<Tags::TildeD>(cons));
  get<Tags::TildeTau>(cons) = make_with_random_values<Scalar<DataVector>>(
      generator, make_not_null(&dist_unit), DataVector(num_points));
  get(get<Tags::TildeTau>(cons)) = 2.0 * get(get<Tags::TildeTau>(cons)) - 0.2;
  get<Tags::TildeS<>>(cons) =
      make_with_random_values<tnsr::i<DataVector, 3, Frame::Inertial>>(
          generator, make_not_null(&dist_vector), DataVector(num_points));
  get<Tags::TildeB<>>(cons) =
      make_with_random_values<tnsr::I<DataVector, 3, Frame::Inertial>>(
          generator, make_not_null(&dist_vector), DataVector(num_points));
  if (zero_magnetic_field) {
    for (auto& component : get<Tags::TildeB<>>(cons)) {
      component = 0.0;
    }
  }
  get(get<Tags::TildePhi>(cons)) = 0.0;
  return cons;
}

Variables<metric_tags> random_metric(
    const gsl::not_null<std::mt19937*> generator, const size_t num_points) {
  std::uniform_real_distribution<> dist_metric(0.8, 1.2);
  Variables<metric_tags> metric{num_points, 0.0};
  get(get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(metric)) = 1.0;
  for (size_t d = 0; d < 3; ++d) {
    get<gr::Tags::SpatialMetric<DataVector, 3>>(metric).get(d, d) =
        make_with_random_values<DataVector>(
            generator, make_not_null(&dist_metric), DataVector(num_points));
    get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(metric).get(d, d) =
        1.0 / get<gr::Tags::SpatialMetric<DataVector, 3>>(metric).get(d, d);
    get(get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(metric)) *=
        sqrt(get<gr::Tags::SpatialMetric<DataVector, 3>>(metric).get(d, d));
  }
  return metric;
}

// The batched version fixes the variables of each element like the
// `DataVector` version. The magnetic field of the middle element is zero, so
// whether to assume a non-zero magnetic field must be decided for each element.
void test_random_batch(
    const gsl::not_null<std::mt19937*> generator,
    const hydro::MagneticFieldTreatment magnetic_field_treatment) {
  CAPTURE(magnetic_field_treatment);
  const grmhd::ValenciaDivClean::FixConservatives variable_fixer{
      1.e-12, 1.0e-11, 1.0e-10, 1.0e-9, 1.e-4,
      1.e-3,  1.0e-1,  1.e-2,   true,   magnetic_field_treatment};
  const size_t num_points = 100;
  const size_t num_elements = 3;
  std::vector<Variables<conservative_tags>> cons{};
  std::vector<Variables<metric_tags>> metric{};
  for (size_t e = 0; e < num_elements; ++e) {
    cons.push_back(random_conservatives(generator, num_points, e == 1));
    metric.push_back(random_metric(generator, num_points));
  }
  auto batch = to_device(cons, metric);
  const PointwiseStatusSummary status =
      fix_on_device(make_not_null(&batch), variable_fixer);
  CHECK(status.number_of_failures == 0);

  bool host_needed_fixing = false;
  for (size_t e = 0; e < num_elements; ++e) {
    CAPTURE(e);
    auto expected = cons[e];
    host_needed_fixing |= variable_fixer(
        make_not_null(&get<Tags::TildeD>(expected)),
        make_not_null(&get<Tags::TildeYe>(expected)),
        make_not_null(&get<Tags::TildeTau>(expected)),
        make_not_null(&get<Tags::TildeS<>>(expected)),
        get<Tags::TildeB<>>(expected),
        get<gr::Tags::SpatialMetric<DataVector, 3>>(metric[e]),
        get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(metric[e]),
        get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(metric[e]));
    const auto fixed = element_to_host(batch.conservatives, e);
    // The device code may be compiled differently (e.g. with fused
    // multiply-adds)
    const Approx custom_approx = Approx::custom().epsilon(1.e-12).scale(1.0);
    CHECK_ITERABLE_CUSTOM_APPROX(get<Tags::TildeD>(fixed),
                                 get<Tags::TildeD>(expected), custom_approx);
    CHECK_ITERABLE_CUSTOM_APPROX(get<Tags::TildeYe>(fixed),
                                 get<Tags::TildeYe>(expected), custom_approx);
    CHECK_ITERABLE_CUSTOM_APPROX(get<Tags::TildeTau>(fixed),
                                 get<Tags::TildeTau>(expected), custom_approx);
    // The momentum density depends on the root of a polynomial that is only
    // found to a tolerance of 1e-14. The `DataVector` version finds roots for
    // SIMD batches of points, where some steps are chosen for the whole batch,
    // so the roots can differ within the tolerance. This difference is
    // amplified when the Lorentz factor is close to its lower bound.
    const Approx root_finder_approx =
        Approx::custom().epsilon(1.e-10).scale(1.0);
    CHECK_ITERABLE_CUSTOM_APPROX(get<Tags::TildeS<>>(fixed),
                                 get<Tags::TildeS<>>(expected),
                                 root_finder_approx);
    // The other variables are unchanged
    CHECK(get<Tags::TildeB<>>(fixed) == get<Tags::TildeB<>>(cons[e]));
    CHECK(get<Tags::TildePhi>(fixed) == get<Tags::TildePhi>(cons[e]));
  }
  CHECK(status.any_flag == host_needed_fixing);
}

// The variables of all elements one after the other, as of one element
template <typename TagsList>
Variables<TagsList> join(const std::vector<Variables<TagsList>>& parts) {
  size_t number_of_points = 0;
  for (const auto& part : parts) {
    number_of_points += part.number_of_grid_points();
  }
  Variables<TagsList> result{number_of_points};
  size_t offset = 0;
  for (const auto& part : parts) {
    tmpl::for_each<TagsList>([&](auto tag_v) {
      using Tag = tmpl::type_from<decltype(tag_v)>;
      for (size_t i = 0; i < get<Tag>(result).size(); ++i) {
        for (size_t p = 0; p < part.number_of_grid_points(); ++p) {
          get<Tag>(result)[i][offset + p] = get<Tag>(part)[i][p];
        }
      }
    });
    offset += part.number_of_grid_points();
  }
  return result;
}

// The grid points `offset` to `offset + number_of_points` of `variables`
template <typename TagsList>
Variables<TagsList> points_of(const Variables<TagsList>& variables,
                              const size_t offset,
                              const size_t number_of_points) {
  Variables<TagsList> result{number_of_points};
  tmpl::for_each<TagsList>([&](auto tag_v) {
    using Tag = tmpl::type_from<decltype(tag_v)>;
    for (size_t i = 0; i < get<Tag>(result).size(); ++i) {
      for (size_t p = 0; p < number_of_points; ++p) {
        get<Tag>(result)[i][p] = get<Tag>(variables)[i][offset + p];
      }
    }
  });
  return result;
}

// A batch of all grid points (one batch element) as one grid point per batch
// element, the same memory, as `fix_conservatives_on_device` takes batches
// with element offsets
template <typename TagsList>
PatchVariables<TagsList> points_as_elements(
    const PatchVariables<TagsList>& variables) {
  const auto& view = variables.view();
  using View = std::decay_t<decltype(view)>;
  return PatchVariables<TagsList>{View{
      view.data(), Kokkos::LayoutStride(1, 1, view.extent(1), view.stride(1),
                                        view.extent(0), 1)}};
}

// Elements with different numbers of grid points, stored as one grid point per
// batch element with element offsets (as DG patches with several meshes do),
// are fixed like each element on the host, and bitwise like each element as a
// batch of its own. The magnetic field of the middle element is zero, so
// whether to assume a non-zero magnetic field must be decided for each element
// (deciding it for all elements changes the results at roundoff).
void test_element_offsets(const gsl::not_null<std::mt19937*> generator) {
  const grmhd::ValenciaDivClean::FixConservatives variable_fixer{
      1.e-12,  1.0e-11,
      1.0e-10, 1.0e-9,
      1.e-4,   1.e-3,
      1.0e-1,  1.e-2,
      true,    hydro::MagneticFieldTreatment::CheckIfZero};
  std::vector<Variables<conservative_tags>> cons{};
  std::vector<Variables<metric_tags>> metric{};
  std::vector<size_t> offsets{0};
  for (size_t e = 0; e < 3; ++e) {
    const size_t num_points = 30 + 17 * e;
    cons.push_back(random_conservatives(generator, num_points, e == 1));
    metric.push_back(random_metric(generator, num_points));
    offsets.push_back(offsets.back() + num_points);
  }
  auto batch = to_device({join(cons)}, {join(metric)});
  DeviceBatch points{.conservatives = points_as_elements(batch.conservatives),
                     .metric = points_as_elements(batch.metric)};
  const Kokkos::DefaultExecutionSpace exec{};
  const Kokkos::View<size_t*> device_offsets{"offsets", offsets.size()};
  Kokkos::deep_copy(
      exec, device_offsets,
      Kokkos::View<const size_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>{
          offsets.data(), offsets.size()});
  const PointwiseStatusSummary status =
      fix_on_device(make_not_null(&points), variable_fixer, device_offsets);
  CHECK(status.number_of_failures == 0);
  const auto fixed = element_to_host(batch.conservatives, 0);
  for (size_t e = 0; e < cons.size(); ++e) {
    CAPTURE(e);
    auto expected = cons[e];
    variable_fixer(
        make_not_null(&get<Tags::TildeD>(expected)),
        make_not_null(&get<Tags::TildeYe>(expected)),
        make_not_null(&get<Tags::TildeTau>(expected)),
        make_not_null(&get<Tags::TildeS<>>(expected)),
        get<Tags::TildeB<>>(expected),
        get<gr::Tags::SpatialMetric<DataVector, 3>>(metric[e]),
        get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(metric[e]),
        get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(metric[e]));
    const auto element_fixed =
        points_of(fixed, offsets[e], offsets[e + 1] - offsets[e]);
    auto element_batch = to_device({cons[e]}, {metric[e]});
    fix_on_device(make_not_null(&element_batch), variable_fixer);
    CHECK(element_fixed == element_to_host(element_batch.conservatives, 0));
    // As in `test_random_batch`
    const Approx custom_approx = Approx::custom().epsilon(1.e-12).scale(1.0);
    CHECK_ITERABLE_CUSTOM_APPROX(get<Tags::TildeD>(element_fixed),
                                 get<Tags::TildeD>(expected), custom_approx);
    CHECK_ITERABLE_CUSTOM_APPROX(get<Tags::TildeTau>(element_fixed),
                                 get<Tags::TildeTau>(expected), custom_approx);
    const Approx root_finder_approx =
        Approx::custom().epsilon(1.e-10).scale(1.0);
    CHECK_ITERABLE_CUSTOM_APPROX(get<Tags::TildeS<>>(element_fixed),
                                 get<Tags::TildeS<>>(expected),
                                 root_finder_approx);
  }
}

// A spatial metric that isn't positive definite makes the magnetic field
// squared negative. Then the lower bound for the root find of the Lorentz
// factor is larger than the upper bound, so the root find fails. The failure is
// reported for the second element, whose variables stay unfixed, and the error
// shows the variables at its first grid point.
void test_root_find_failure() {
  const grmhd::ValenciaDivClean::FixConservatives variable_fixer{
      1.e-12,  1.0e-11,
      1.0e-10, 1.0e-9,
      0.0,     0.0,
      1.e-12,  0.0,
      true,    hydro::MagneticFieldTreatment::AssumeNonZero};
  const size_t num_points = 3;
  Variables<conservative_tags> cons{num_points, 0.0};
  get(get<Tags::TildeD>(cons)) = 1.0;
  get(get<Tags::TildeYe>(cons)) = 0.1;
  get(get<Tags::TildeTau>(cons)) = 1.0;
  get<1>(get<Tags::TildeS<>>(cons)) = 10.0;
  get<0>(get<Tags::TildeB<>>(cons)) = 1.0;
  Variables<metric_tags> metric{num_points, 0.0};
  get(get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(metric)) = 1.0;
  for (size_t d = 0; d < 3; ++d) {
    get<gr::Tags::SpatialMetric<DataVector, 3>>(metric).get(d, d) = 1.0;
    get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(metric).get(d, d) = 1.0;
  }
  auto bad_metric = metric;
  get<0, 0>(get<gr::Tags::SpatialMetric<DataVector, 3>>(bad_metric)) = -1.0;

  auto batch = to_device({cons, cons}, {metric, bad_metric});
  // The magnetic field squared is negative, so the square root of the product
  // of the squares of the magnetic field and the momentum density is NaN
  const ScopedFpeState disable_fpes(false);
  const PointwiseStatusSummary status =
      fix_on_device(make_not_null(&batch), variable_fixer);
  CHECK(status.number_of_failures == num_points);
  CHECK(status.first_failed_element == 1);
  CHECK(status.first_failed_grid_point == 0);
  CHECK(element_to_host(batch.conservatives, 1) == cons);
  CHECK_THROWS_WITH(
      grmhd::ValenciaDivClean::error_fixing_conservatives_on_device(
          Kokkos::DefaultExecutionSpace{}, status, batch.conservatives,
          get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(
              batch.metric),
          get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
              batch.metric),
          get<::Tags::PatchView<gr::Tags::SqrtDetSpatialMetric<DataVector>>>(
              batch.metric),
          "the element [B0,(L0I0)]"),
      Catch::Matchers::ContainsSubstring(
          "Failed to fix conserved variables on the device because the root "
          "finder failed to find the lorentz factor at 3 of 6 grid points. At "
          "the first one, grid point 0 of the element [B0,(L0I0)]:") and
          Catch::Matchers::ContainsSubstring("tilde_tau = T()=1.0"));

  // With a deferred status, the failures are recorded on the device, with the
  // variables before fixing at one of the failed grid points
  const Kokkos::DefaultExecutionSpace exec{};
  auto deferred_batch = to_device({cons, cons}, {metric, bad_metric});
  DeferredPointwiseStatus<
      grmhd::ValenciaDivClean::fix_conservatives_snapshot_tags>
      deferred_status{exec};
  deferred_status.reset(exec);
  grmhd::ValenciaDivClean::fix_conservatives_on_device(
      exec, make_not_null(&deferred_batch.conservatives),
      make_not_null(&deferred_status),
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(
          deferred_batch.metric),
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
          deferred_batch.metric),
      get<::Tags::PatchView<gr::Tags::SqrtDetSpatialMetric<DataVector>>>(
          deferred_batch.metric),
      variable_fixer);
  deferred_status.copy_to_host(exec);
  exec.fence();
  REQUIRE(deferred_status.failed());
  const PointwiseStatusSummary deferred_summary = deferred_status.summary();
  CHECK(deferred_summary.number_of_failures == num_points);
  CHECK(deferred_summary.first_failed_element == 1);
  CHECK(deferred_summary.first_failed_grid_point < num_points);
  CHECK(element_to_host(deferred_batch.conservatives, 1) == cons);
  const auto snapshot = deferred_status.snapshot();
  CHECK(get(get<::Tags::AtIndex<Tags::TildeTau>>(snapshot)) == 1.0);
  CHECK(get<0, 0>(get<::Tags::AtIndex<gr::Tags::SpatialMetric<DataVector, 3>>>(
            snapshot)) == -1.0);
  CHECK_THROWS_WITH(
      grmhd::ValenciaDivClean::error_fixing_conservatives_on_device(
          deferred_status, 2 * num_points, "the element [B0,(L0I1)]"),
      Catch::Matchers::ContainsSubstring(
          "Failed to fix conserved variables on the device because the root "
          "finder failed to find the lorentz factor at 3 of 6 grid points. At "
          "one of them, grid point ") and
          Catch::Matchers::ContainsSubstring(" of the element [B0,(L0I1)]:") and
          Catch::Matchers::ContainsSubstring("tilde_tau = T()=1.0"));
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.Evolution.GrMhd.ValenciaDivClean.FixConservatives.Kokkos",
    "[VariableFixing][Unit][Kokkos]") {
  MAKE_GENERATOR(generator);
  for (const auto magnetic_field_treatment :
       {hydro::MagneticFieldTreatment::AssumeZero,
        hydro::MagneticFieldTreatment::CheckIfZero,
        hydro::MagneticFieldTreatment::AssumeNonZero}) {
    test_random_batch(make_not_null(&generator), magnetic_field_treatment);
  }
  test_element_offsets(make_not_null(&generator));
  test_root_find_failure();
}
