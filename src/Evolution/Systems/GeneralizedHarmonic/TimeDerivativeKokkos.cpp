// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <cstddef>
#include <optional>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Expressions/AtPointKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKernels.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace gh {
namespace {
constexpr size_t dim = TimeDerivativeOnDevice::dim;
namespace kernels = time_derivative_kernels;

template <typename Tag>
using Batch = TimeDerivativeOnDevice::Batch<Tag>;

// The arguments of the kernels
struct Arguments {
  using Class = TimeDerivativeOnDevice;
  Batch<::Tags::dt<Class::spacetime_metric_tag>> dt_spacetime_metric;
  Batch<::Tags::dt<Class::pi_tag>> dt_pi;
  Batch<::Tags::dt<Class::phi_tag>> dt_phi;
  Batch<Class::deriv<Class::spacetime_metric_tag>> d_spacetime_metric;
  Batch<Class::deriv<Class::pi_tag>> d_pi;
  Batch<Class::deriv<Class::phi_tag>> d_phi;
  Batch<Class::spacetime_metric_tag> spacetime_metric;
  Batch<Class::pi_tag> pi;
  Batch<Class::phi_tag> phi;
  Batch<Tags::ConstraintGamma0> gamma0;
  Batch<Tags::ConstraintGamma1> gamma1;
  Batch<Tags::ConstraintGamma2> gamma2;
  Batch<Class::MeshVelocity> mesh_velocity;
  // The cache
  Batch<gr::Tags::Lapse<DataVector>> lapse;
  Batch<gr::Tags::Shift<DataVector, dim>> shift;
  Batch<gr::Tags::InverseSpatialMetric<DataVector, dim>> inverse_spatial_metric;
  Batch<Class::ChristoffelContraction> christoffel_contraction;
  Batch<Tags::GaugeConstraint<DataVector, dim, Frame::Inertial>>
      gauge_constraint;
  size_t number_of_points;
};

// Each thread computes a grid point `k` of the batches, which are indexed by
// grid point and element
struct Point {
  KOKKOS_FORCEINLINE_FUNCTION Point(const size_t k,
                                    const size_t number_of_points)
      : point(k % number_of_points), element(k / number_of_points) {}

  // The batch at the grid point, as a leaf of tensor expressions
  template <typename BatchTensor>
  KOKKOS_FORCEINLINE_FUNCTION tenex::AtPoint<BatchTensor> operator()(
      const BatchTensor& batch) const {
    return tenex::at_point(batch, point, element);
  }

  size_t point;
  size_t element;
};

// The mesh velocity at the grid point, or `Unused` if the mesh doesn't move
template <bool HasMeshVelocity>
KOKKOS_FORCEINLINE_FUNCTION auto mesh_velocity(const Arguments& args,
                                               const Point& at) {
  if constexpr (HasMeshVelocity) {
    return at(args.mesh_velocity);
  } else {
    return kernels::Unused{};
  }
}

// Each kernel has its own name, so that profilers tell them apart
template <bool HasMeshVelocity>
struct MetricKernel {
  Arguments args;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const Point at{k, args.number_of_points};
    kernels::Temporaries<double> temps{1};
    kernels::metric_kernel<double>(
        make_not_null(&temps), at(args.dt_spacetime_metric), at(args.lapse),
        at(args.shift), at(args.inverse_spatial_metric),
        at(args.christoffel_contraction), at(args.gauge_constraint),
        at(args.spacetime_metric), at(args.pi), at(args.phi),
        at(args.d_spacetime_metric), at(args.gamma1),
        mesh_velocity<HasMeshVelocity>(args, at));
  }
};

template <bool HasMeshVelocity>
struct DtPiKernel {
  Arguments args;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const Point at{k, args.number_of_points};
    kernels::Temporaries<double> temps{1};
    kernels::dt_pi_kernel<double>(
        make_not_null(&temps), at(args.dt_pi), at(args.spacetime_metric),
        at(args.pi), at(args.phi), at(args.d_spacetime_metric), at(args.d_pi),
        at(args.d_phi), at(args.gamma0), at(args.gamma1), at(args.gamma2),
        at(args.lapse), at(args.shift), at(args.inverse_spatial_metric),
        at(args.christoffel_contraction), at(args.gauge_constraint),
        mesh_velocity<HasMeshVelocity>(args, at));
  }
};

template <bool HasMeshVelocity>
struct DtPhiKernel {
  Arguments args;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const Point at{k, args.number_of_points};
    kernels::Temporaries<double> temps{1};
    kernels::dt_phi_kernel<double>(
        make_not_null(&temps), at(args.dt_phi), at(args.pi), at(args.phi),
        at(args.d_spacetime_metric), at(args.d_pi), at(args.d_phi),
        at(args.gamma2), at(args.lapse), at(args.shift),
        at(args.inverse_spatial_metric),
        mesh_velocity<HasMeshVelocity>(args, at));
  }
};

template <bool HasMeshVelocity>
void launch_kernels(const Kokkos::DefaultExecutionSpace& exec,
                    const Arguments& args, const size_t total) {
  // At most 168 registers per thread (3 blocks of 128 threads per
  // multiprocessor instead of 2), at the cost of a few spills, make the metric
  // and dt_pi kernels faster on a GH200 (see `TimeDerivativeOnDevice`)
  using Capped = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                     Kokkos::LaunchBounds<128, 3>>;
  Kokkos::parallel_for("gh::TimeDerivativeOnDevice::metric",
                       Capped(exec, 0, total),
                       MetricKernel<HasMeshVelocity>{.args = args});
  Kokkos::parallel_for("gh::TimeDerivativeOnDevice::dt_pi",
                       Capped(exec, 0, total),
                       DtPiKernel<HasMeshVelocity>{.args = args});
  Kokkos::parallel_for("gh::TimeDerivativeOnDevice::dt_phi",
                       Kokkos::RangePolicy<>(exec, 0, total),
                       DtPhiKernel<HasMeshVelocity>{.args = args});
}
}  // namespace

void TimeDerivativeOnDevice::apply(
    const Kokkos::DefaultExecutionSpace& exec,
    const Batch<::Tags::dt<spacetime_metric_tag>>& dt_spacetime_metric,
    const Batch<::Tags::dt<pi_tag>>& dt_pi,
    const Batch<::Tags::dt<phi_tag>>& dt_phi,
    const Batch<deriv<spacetime_metric_tag>>& d_spacetime_metric,
    const Batch<deriv<pi_tag>>& d_pi, const Batch<deriv<phi_tag>>& d_phi,
    const Batch<spacetime_metric_tag>& spacetime_metric,
    const Batch<pi_tag>& pi, const Batch<phi_tag>& phi,
    const Batch<Tags::ConstraintGamma0>& gamma0,
    const Batch<Tags::ConstraintGamma1>& gamma1,
    const Batch<Tags::ConstraintGamma2>& gamma2,
    const std::optional<Batch<MeshVelocity>>& mesh_velocity) {
  const Kokkos::Profiling::ScopedRegion region{
      "gh::TimeDerivativeOnDevice::apply"};
  const size_t number_of_points = get<0, 0>(spacetime_metric).extent(0);
  const size_t number_of_elements = get<0, 0>(spacetime_metric).extent(1);
  if (cache_.number_of_grid_points() != number_of_points or
      cache_.number_of_elements() != number_of_elements) {
    cache_ =
        PatchVariables<cache_tags>{exec, number_of_points, number_of_elements};
  }
  const Arguments args{
      .dt_spacetime_metric = dt_spacetime_metric,
      .dt_pi = dt_pi,
      .dt_phi = dt_phi,
      .d_spacetime_metric = d_spacetime_metric,
      .d_pi = d_pi,
      .d_phi = d_phi,
      .spacetime_metric = spacetime_metric,
      .pi = pi,
      .phi = phi,
      .gamma0 = gamma0,
      .gamma1 = gamma1,
      .gamma2 = gamma2,
      .mesh_velocity = mesh_velocity.value_or(Batch<MeshVelocity>{}),
      .lapse = get<::Tags::PatchView<gr::Tags::Lapse<DataVector>>>(cache_),
      .shift = get<::Tags::PatchView<gr::Tags::Shift<DataVector, dim>>>(cache_),
      .inverse_spatial_metric = get<
          ::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, dim>>>(
          cache_),
      .christoffel_contraction =
          get<::Tags::PatchView<ChristoffelContraction>>(cache_),
      .gauge_constraint = get<::Tags::PatchView<
          Tags::GaugeConstraint<DataVector, dim, Frame::Inertial>>>(cache_),
      .number_of_points = number_of_points};
  const size_t total = number_of_points * number_of_elements;
  if (mesh_velocity.has_value()) {
    launch_kernels<true>(exec, args, total);
  } else {
    launch_kernels<false>(exec, args, total);
  }
}
}  // namespace gh
#endif  // SPECTRE_KOKKOS
