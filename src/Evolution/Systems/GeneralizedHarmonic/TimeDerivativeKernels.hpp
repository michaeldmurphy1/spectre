// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <type_traits>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/TempBuffer.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ForceInline.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/TMPL.hpp"
#include "Utilities/TypeTraits/IsDeviceCapable.hpp"

/*!
 * \brief The GH time derivative (as `gh::TimeDerivative`) in the kernels of
 * `gh::TimeDerivativeOnDevice`, written with tensor expressions and templated
 * on the data type
 *
 * \details The same source runs with `double`s at a grid point (one GPU thread
 * per grid point, with the arguments and results being tensor expression
 * leaves at the point, see `tenex::at_point`) and with `DataVector`s (with
 * tensors as arguments and results). The kernels, called in this order,
 * communicate through a cache (the lapse, shift, inverse spatial metric, gauge
 * constraint and Christoffel contraction):
 * 1. `metric_kernel()`;
 * 2. `gauge_kernel()`, for gauges other than the harmonic gauge;
 * 3. `dt_pi_kernel()`;
 * 4. `dt_phi_kernel()`.
 *
 * The data type decides what is stored (see `store_intermediates`). With
 * `DataVector`s, intermediate results are stored in the temporaries and
 * reused, also by the later kernels, because recomputing them costs more than
 * the pass over memory to store them. With `double`s, each kernel has its own
 * temporaries, the cached values are read once per kernel, and the cheap
 * contractions of \f$\Pi\f$ and \f$\Phi\f$ with the inverse metrics are
 * recomputed where they are used, which keeps fewer values in registers (see
 * `gh::TimeDerivativeOnDevice` for the measurements).
 *
 * With a mesh velocity \f$v^i\f$, the time derivatives include the constraint
 * damping terms with the mesh velocity, as `gh::TimeDerivative`, and the
 * advection term \f$v^i \partial_i u\f$, which the evolution loop adds after
 * `gh::TimeDerivative`. Arguments that aren't used (the mesh velocity of a
 * static mesh and the gauge terms of the harmonic gauge) are `Unused`.
 */
namespace gh::time_derivative_kernels {
constexpr size_t dim = 3;

/// Whether the kernels store intermediate results (`DataVector`s) or
/// recompute them where they are used (`double`s at a grid point)
template <typename DataType>
constexpr bool store_intermediates = not std::is_fundamental_v<DataType>;

/// An argument that isn't used, e.g. the mesh velocity of a static mesh
struct Unused {};

/// A result that the kernels compute in their temporaries, so there is nothing
/// to store, e.g. the cache with `DataVector`s
struct InTemporaries {};

/// The temporaries of the kernels
namespace Tags {
/// \cond
#define GH_TIME_DERIVATIVE_KERNELS_TAG(NAME, TYPE) \
  template <typename DataType>                     \
  struct NAME : db::SimpleTag {                    \
    using type = tnsr::TYPE<DataType, dim>;        \
  };
GH_TIME_DERIVATIVE_KERNELS_TAG(SpatialMetric, ii)
GH_TIME_DERIVATIVE_KERNELS_TAG(InverseSpatialMetric, II)
GH_TIME_DERIVATIVE_KERNELS_TAG(Shift, I)
GH_TIME_DERIVATIVE_KERNELS_TAG(MeshVelocity, I)
GH_TIME_DERIVATIVE_KERNELS_TAG(InverseSpacetimeMetric, AA)
GH_TIME_DERIVATIVE_KERNELS_TAG(D4SpacetimeMetric, abb)
GH_TIME_DERIVATIVE_KERNELS_TAG(ChristoffelFirstKind, abb)
GH_TIME_DERIVATIVE_KERNELS_TAG(ChristoffelThirdIndexUp, abC)
GH_TIME_DERIVATIVE_KERNELS_TAG(ChristoffelContraction, aa)
GH_TIME_DERIVATIVE_KERNELS_TAG(GaugeConstraint, a)
GH_TIME_DERIVATIVE_KERNELS_TAG(GaugeHUp, A)
GH_TIME_DERIVATIVE_KERNELS_TAG(Normal, A)
GH_TIME_DERIVATIVE_KERNELS_TAG(PiOneNormal, a)
GH_TIME_DERIVATIVE_KERNELS_TAG(PiSecondIndexUp, aB)
GH_TIME_DERIVATIVE_KERNELS_TAG(PhiFirstIndexUp, Iaa)
GH_TIME_DERIVATIVE_KERNELS_TAG(PhiThirdIndexUp, iaB)
GH_TIME_DERIVATIVE_KERNELS_TAG(PhiOneNormal, ia)
GH_TIME_DERIVATIVE_KERNELS_TAG(HalfPhiTwoNormals, i)
#undef GH_TIME_DERIVATIVE_KERNELS_TAG
#define GH_TIME_DERIVATIVE_KERNELS_SCALAR_TAG(NAME) \
  template <typename DataType>                      \
  struct NAME : db::SimpleTag {                     \
    using type = Scalar<DataType>;                  \
  };
GH_TIME_DERIVATIVE_KERNELS_SCALAR_TAG(Lapse)
GH_TIME_DERIVATIVE_KERNELS_SCALAR_TAG(OneOverLapse)
GH_TIME_DERIVATIVE_KERNELS_SCALAR_TAG(OneOverDetSpatialMetric)
GH_TIME_DERIVATIVE_KERNELS_SCALAR_TAG(HalfPiTwoNormals)
GH_TIME_DERIVATIVE_KERNELS_SCALAR_TAG(NormalDotGaugeConstraint)
#undef GH_TIME_DERIVATIVE_KERNELS_SCALAR_TAG
/// \endcond
}  // namespace Tags

/// The temporaries of all kernels. With `DataVector`s they live for all
/// kernels (and the lapse, shift, inverse spatial metric, Christoffel
/// contraction and gauge constraint are the cache between the kernels); with
/// `double`s each kernel has its own.
template <typename DataType>
using temporary_tags = tmpl::list<
    Tags::SpatialMetric<DataType>, Tags::OneOverDetSpatialMetric<DataType>,
    Tags::InverseSpatialMetric<DataType>, Tags::Shift<DataType>,
    Tags::Lapse<DataType>, Tags::OneOverLapse<DataType>,
    Tags::MeshVelocity<DataType>, Tags::InverseSpacetimeMetric<DataType>,
    Tags::D4SpacetimeMetric<DataType>, Tags::ChristoffelFirstKind<DataType>,
    Tags::ChristoffelThirdIndexUp<DataType>,
    Tags::ChristoffelContraction<DataType>, Tags::GaugeConstraint<DataType>,
    Tags::GaugeHUp<DataType>, Tags::Normal<DataType>,
    Tags::PiOneNormal<DataType>, Tags::HalfPiTwoNormals<DataType>,
    Tags::NormalDotGaugeConstraint<DataType>, Tags::PiSecondIndexUp<DataType>,
    Tags::PhiFirstIndexUp<DataType>, Tags::PhiThirdIndexUp<DataType>,
    Tags::PhiOneNormal<DataType>, Tags::HalfPhiTwoNormals<DataType>>;

/// The temporaries of the kernels
template <typename DataType>
using Temporaries = TempBuffer<temporary_tags<DataType>>;

namespace TimeDerivativeKernels_detail {
// Evaluates `expression` into `target`, unless the target is `InTemporaries`
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <auto&... Indices, typename Target, typename Expression>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void store(const Target& target,
                                                 const Expression& expression) {
  ASSERT_DEVICE_CAPABLE(Target);
  if constexpr (not std::is_same_v<Target, InTemporaries>) {
    tenex::evaluate<Indices...>(target, expression);
  }
}

// The `argument` (a tensor with `DataVector`s), or with `double`s its
// components read into `storage` once, so that the expressions don't read
// them from memory where they use them
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, auto&... Indices, typename Storage,
          typename Argument>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION const auto& read_once(
    const gsl::not_null<Storage*> storage, const Argument& argument) {
  ASSERT_DEVICE_CAPABLE(DataType, Argument);
  if constexpr (store_intermediates<DataType>) {
    return argument;
  } else {
    tenex::evaluate<Indices...>(storage, argument(Indices...));
    return *storage;
  }
}

// An intermediate result `builder(indices...)`: stored in `storage` and read
// from there if `Store`, else recomputed where it is used. Returns a callable
// that takes the generic indices to use, e.g. `pi_2_up(ti::b, ti::D)`. The
// summed indices of the `builder` must not appear where the result is used.
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <bool Store, auto&... Indices, typename Storage, typename Builder>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION auto intermediate(
    const gsl::not_null<Storage*> storage, const Builder& builder) {
  ASSERT_DEVICE_CAPABLE(Storage);
  if constexpr (Store) {
    tenex::evaluate<Indices...>(storage, builder(Indices...));
    return [storage](auto... indices) { return (*storage)(indices...); };
  } else {
    return builder;
  }
}

// The inverse of the spatial metric, as `determinant_and_inverse`
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void compute_inverse_spatial_metric(
    const gsl::not_null<tnsr::II<DataType, dim>*> inverse,
    const gsl::not_null<Scalar<DataType>*> one_over_det,
    const tnsr::ii<DataType, dim>& metric) {
  ASSERT_DEVICE_CAPABLE(DataType);
  const auto& t00 = get<0, 0>(metric);
  const auto& t01 = get<0, 1>(metric);
  const auto& t02 = get<0, 2>(metric);
  const auto& t11 = get<1, 1>(metric);
  const auto& t12 = get<1, 2>(metric);
  const auto& t22 = get<2, 2>(metric);
  get(*one_over_det) =
      1.0 / (t00 * (t11 * t22 - t12 * t12) + t01 * (t12 * t02 - t01 * t22) +
             t02 * (t01 * t12 - t11 * t02));
  const auto& factor = get(*one_over_det);
  get<0, 0>(*inverse) = (t11 * t22 - t12 * t12) * factor;
  get<0, 1>(*inverse) = (t12 * t02 - t22 * t01) * factor;
  get<0, 2>(*inverse) = (t01 * t12 - t02 * t11) * factor;
  get<1, 1>(*inverse) = (t22 * t00 - t02 * t02) * factor;
  get<1, 2>(*inverse) = (t02 * t01 - t00 * t12) * factor;
  get<2, 2>(*inverse) = (t00 * t11 - t01 * t01) * factor;
}

// As `gr::inverse_spacetime_metric`
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename Shift, typename InverseSpatialMetric>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void compute_inverse_spacetime_metric(
    const gsl::not_null<tnsr::AA<DataType, dim>*> result,
    const Scalar<DataType>& one_over_lapse, const Shift& shift,
    const InverseSpatialMetric& inverse_spatial_metric) {
  ASSERT_DEVICE_CAPABLE(DataType, Shift, InverseSpatialMetric);
  tenex::evaluate<ti::T, ti::T>(result, -one_over_lapse() * one_over_lapse());
  tenex::evaluate<ti::T, ti::I>(
      result, shift(ti::I) * one_over_lapse() * one_over_lapse());
  tenex::evaluate<ti::I, ti::J>(
      result,
      inverse_spatial_metric(ti::I, ti::J) -
          shift(ti::I) * shift(ti::J) * one_over_lapse() * one_over_lapse());
}

// As `gr::spacetime_normal_vector`
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename Shift>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void compute_normal_vector(
    const gsl::not_null<tnsr::A<DataType, dim>*> result,
    const Scalar<DataType>& one_over_lapse, const Shift& shift) {
  ASSERT_DEVICE_CAPABLE(DataType, Shift);
  tenex::evaluate<ti::T>(result, one_over_lapse());
  tenex::evaluate<ti::I>(result, -shift(ti::I) * one_over_lapse());
}

// The spacetime derivative of the spacetime metric, with the time derivative
// without the constraint terms
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename Lapse, typename Shift, typename Pi,
          typename Phi>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void compute_d4_spacetime_metric(
    const gsl::not_null<tnsr::abb<DataType, dim>*> result, const Lapse& lapse,
    const Shift& shift, const Pi& pi, const Phi& phi) {
  ASSERT_DEVICE_CAPABLE(DataType, Lapse, Shift, Pi, Phi);
  tenex::evaluate<ti::t, ti::a, ti::b>(
      result,
      -lapse() * pi(ti::a, ti::b) + shift(ti::I) * phi(ti::i, ti::a, ti::b));
  tenex::evaluate<ti::i, ti::a, ti::b>(result, phi(ti::i, ti::a, ti::b));
}

// g^{IL} Phi_{lab}
template <typename InverseSpatialMetric, typename Phi>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION auto phi_first_index_up_builder(
    const InverseSpatialMetric& inverse_spatial_metric, const Phi& phi) {
  return [&inverse_spatial_metric, &phi](auto up_i, auto a, auto b) {
    return inverse_spatial_metric(up_i, ti::L) * phi(ti::l, a, b);
  };
}

SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename DtPi, typename SpacetimeMetric,
          typename Pi, typename Phi, typename DSpacetimeMetric, typename DPi,
          typename DPhi, typename Gamma0, typename Gamma1, typename Gamma2,
          typename Lapse, typename Shift, typename InverseSpatialMetric,
          typename Contraction, typename GaugeConstraint, typename MeshVelocity,
          typename GaugeDtPiTerm>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void dt_pi_impl(
    const gsl::not_null<Temporaries<DataType>*> temps, const DtPi& dt_pi,
    const SpacetimeMetric& spacetime_metric, const Pi& pi, const Phi& phi,
    const DSpacetimeMetric& d_spacetime_metric, const DPi& d_pi,
    const DPhi& d_phi, const Gamma0& gamma0, const Gamma1& gamma1,
    const Gamma2& gamma2, const Lapse& lapse, const Shift& shift,
    const InverseSpatialMetric& inverse_spatial_metric,
    const Contraction& christoffel_contraction,
    const GaugeConstraint& gauge_constraint,
    [[maybe_unused]] const MeshVelocity& mesh_velocity,
    [[maybe_unused]] const GaugeDtPiTerm& gauge_dt_pi_term) {
  ASSERT_DEVICE_CAPABLE(DataType, DtPi, SpacetimeMetric, Pi, Phi, Lapse,
                        MeshVelocity, GaugeDtPiTerm);
  constexpr bool store = store_intermediates<DataType>;
  constexpr bool has_mesh_velocity = not std::is_same_v<MeshVelocity, Unused>;
  constexpr bool has_gauge = not std::is_same_v<GaugeDtPiTerm, Unused>;
  auto& one_over_lapse = get<Tags::OneOverLapse<DataType>>(*temps);
  auto& inverse_spacetime_metric =
      get<Tags::InverseSpacetimeMetric<DataType>>(*temps);
  if constexpr (not store) {
    // With `DataVector`s the metric kernel computed them
    tenex::evaluate(make_not_null(&one_over_lapse), 1.0 / lapse());
    compute_inverse_spacetime_metric(make_not_null(&inverse_spacetime_metric),
                                     one_over_lapse, shift,
                                     inverse_spatial_metric);
  }
  auto& normal = get<Tags::Normal<DataType>>(*temps);
  compute_normal_vector(make_not_null(&normal), one_over_lapse, shift);
  auto& pi_one_normal = get<Tags::PiOneNormal<DataType>>(*temps);
  tenex::evaluate<ti::a>(make_not_null(&pi_one_normal),
                         normal(ti::B) * pi(ti::b, ti::a));
  auto& half_pi_two_normals = get<Tags::HalfPiTwoNormals<DataType>>(*temps);
  tenex::evaluate(make_not_null(&half_pi_two_normals),
                  0.5 * normal(ti::A) * pi_one_normal(ti::a));
  auto& normal_dot_gauge_constraint =
      get<Tags::NormalDotGaugeConstraint<DataType>>(*temps);
  tenex::evaluate(make_not_null(&normal_dot_gauge_constraint),
                  gamma0() * normal(ti::A) * gauge_constraint(ti::a));

  const auto& inv4 = inverse_spacetime_metric;
  // Pi_{b h} g^{C H}
  const auto pi_2_up = intermediate<store, ti::b, ti::C>(
      make_not_null(&get<Tags::PiSecondIndexUp<DataType>>(*temps)),
      [&](auto b, auto up_c) { return inv4(up_c, ti::H) * pi(b, ti::h); });
  // g^{IL} Phi_{lab}
  const auto phi_1_up = intermediate<store, ti::I, ti::a, ti::b>(
      make_not_null(&get<Tags::PhiFirstIndexUp<DataType>>(*temps)),
      phi_first_index_up_builder(inverse_spatial_metric, phi));
  // g^{C G} Phi_{i b g}
  const auto phi_3_up = intermediate<store, ti::i, ti::b, ti::C>(
      make_not_null(&get<Tags::PhiThirdIndexUp<DataType>>(*temps)),
      [&](auto i, auto b, auto up_c) {
        return inv4(up_c, ti::G) * phi(i, b, ti::g);
      });

  // All terms of the bracket that is multiplied by the lapse, except the ones
  // proportional to the normal one-form n_a = (-lapse, 0, 0, 0), for the
  // result indices `a` and `b`
  const auto bracket = [&](auto a, auto b) {
    const auto terms =
        -normal_dot_gauge_constraint() * spacetime_metric(a, b) -
        half_pi_two_normals() * pi(a, b) -
        2.0 * pi(a, ti::d) * pi_2_up(b, ti::D) +
        2.0 * phi_1_up(ti::N, a, ti::d) * phi_3_up(ti::n, b, ti::D) -
        2.0 * christoffel_contraction(a, b) -
        pi_one_normal(ti::j) * phi_1_up(ti::J, a, b) -
        inverse_spatial_metric(ti::I, ti::J) * d_phi(ti::i, ti::j, a, b);
    if constexpr (has_gauge) {
      return terms + gauge_dt_pi_term(a, b);
    } else {
      return terms;
    }
  };
  // The constraint damping and advection terms, in which the mesh velocity
  // enters as the shift does
  const auto constraint_and_advection = [&](auto a, auto b) {
    if constexpr (has_mesh_velocity) {
      return gamma1() * gamma2() * (shift(ti::I) + mesh_velocity(ti::I)) *
                 (d_spacetime_metric(ti::i, a, b) - phi(ti::i, a, b)) +
             (shift(ti::I) + mesh_velocity(ti::I)) * d_pi(ti::i, a, b);
    } else {
      return gamma1() * gamma2() * shift(ti::I) *
                 (d_spacetime_metric(ti::i, a, b) - phi(ti::i, a, b)) +
             shift(ti::I) * d_pi(ti::i, a, b);
    }
  };
  // The terms gamma0 (n_a C_b + n_b C_a) of the bracket are only in the
  // components with a time index
  tenex::evaluate<ti::t, ti::t>(
      dt_pi, (-2.0 * gamma0() * lapse() * gauge_constraint(ti::t) +
              bracket(ti::t, ti::t)) *
                     lapse() +
                 constraint_and_advection(ti::t, ti::t));
  tenex::evaluate<ti::t, ti::k>(
      dt_pi,
      (-gamma0() * lapse() * gauge_constraint(ti::k) + bracket(ti::t, ti::k)) *
              lapse() +
          constraint_and_advection(ti::t, ti::k));
  tenex::evaluate<ti::k, ti::m>(
      dt_pi,
      bracket(ti::k, ti::m) * lapse() + constraint_and_advection(ti::k, ti::m));
}

SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename DtPhi, typename Pi, typename Phi,
          typename DSpacetimeMetric, typename DPi, typename DPhi,
          typename Gamma2, typename Lapse, typename Shift,
          typename InverseSpatialMetric, typename MeshVelocity>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void dt_phi_impl(
    const gsl::not_null<Temporaries<DataType>*> temps, const DtPhi& dt_phi,
    const Pi& pi, const Phi& phi, const DSpacetimeMetric& d_spacetime_metric,
    const DPi& d_pi, const DPhi& d_phi, const Gamma2& gamma2,
    const Lapse& lapse, const Shift& shift,
    const InverseSpatialMetric& inverse_spatial_metric,
    [[maybe_unused]] const MeshVelocity& mesh_velocity) {
  ASSERT_DEVICE_CAPABLE(DataType, DtPhi, Pi, Phi, Lapse, MeshVelocity);
  constexpr bool store = store_intermediates<DataType>;
  constexpr bool has_mesh_velocity = not std::is_same_v<MeshVelocity, Unused>;
  auto& normal = get<Tags::Normal<DataType>>(*temps);
  if constexpr (not store) {
    // With `DataVector`s the dt_pi kernel computed it
    auto& one_over_lapse = get<Tags::OneOverLapse<DataType>>(*temps);
    tenex::evaluate(make_not_null(&one_over_lapse), 1.0 / lapse());
    compute_normal_vector(make_not_null(&normal), one_over_lapse, shift);
  }
  auto& phi_one_normal = get<Tags::PhiOneNormal<DataType>>(*temps);
  tenex::evaluate<ti::i, ti::b>(make_not_null(&phi_one_normal),
                                normal(ti::A) * phi(ti::i, ti::a, ti::b));
  auto& half_phi_two_normals = get<Tags::HalfPhiTwoNormals<DataType>>(*temps);
  tenex::evaluate<ti::i>(make_not_null(&half_phi_two_normals),
                         0.5 * normal(ti::B) * phi_one_normal(ti::i, ti::b));
  const auto phi_1_up = [&]() {
    if constexpr (store) {
      // The dt_pi kernel stored it
      return [&temps](auto... indices) {
        return get<Tags::PhiFirstIndexUp<DataType>>(*temps)(indices...);
      };
    } else {
      // Recomputed for each component: storing it reads Phi fewer times but
      // takes more registers, which was slower
      return phi_first_index_up_builder(inverse_spatial_metric, phi);
    }
  }();
  const auto source =
      (pi(ti::a, ti::b) * half_phi_two_normals(ti::i) -
       d_pi(ti::i, ti::a, ti::b) +
       gamma2() * (d_spacetime_metric(ti::i, ti::a, ti::b) -
                   phi(ti::i, ti::a, ti::b)) +
       phi_one_normal(ti::i, ti::j) * phi_1_up(ti::J, ti::a, ti::b)) *
      lapse();
  if constexpr (has_mesh_velocity) {
    tenex::evaluate<ti::i, ti::a, ti::b>(
        dt_phi, source + (shift(ti::M) + mesh_velocity(ti::M)) *
                             d_phi(ti::m, ti::i, ti::a, ti::b));
  } else {
    tenex::evaluate<ti::i, ti::a, ti::b>(
        dt_phi, source + shift(ti::M) * d_phi(ti::m, ti::i, ti::a, ti::b));
  }
}
}  // namespace TimeDerivativeKernels_detail

/*!
 * \brief Kernel 1: the lapse, shift and inverse spatial metric (the cache),
 * \f$\partial_t g_{ab}\f$, the trace \f$\Gamma_{ab}{}^b\f$ of the Christoffel
 * symbols (the gauge constraint without the gauge source function) and the
 * contraction \f$\Gamma_{ac}{}^d \Gamma_{bd}{}^c\f$ of the Christoffel
 * symbols.
 *
 * \details The targets are tensor expression leaves at a grid point,
 * `gsl::not_null` tensors or `InTemporaries`, and the `mesh_velocity` is a
 * leaf, a tensor or `Unused`.
 */
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename DtSpacetimeMetric, typename LapseTarget,
          typename ShiftTarget, typename InverseSpatialMetricTarget,
          typename ContractionTarget, typename GaugeConstraintTarget,
          typename SpacetimeMetric, typename Pi, typename Phi,
          typename DSpacetimeMetric, typename Gamma1, typename MeshVelocity>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void metric_kernel(
    const gsl::not_null<Temporaries<DataType>*> temps,
    const DtSpacetimeMetric& dt_spacetime_metric,
    const LapseTarget& lapse_target, const ShiftTarget& shift_target,
    const InverseSpatialMetricTarget& inverse_spatial_metric_target,
    const ContractionTarget& christoffel_contraction_target,
    const GaugeConstraintTarget& gauge_constraint_target,
    const SpacetimeMetric& spacetime_metric, const Pi& pi, const Phi& phi,
    const DSpacetimeMetric& d_spacetime_metric, const Gamma1& gamma1,
    [[maybe_unused]] const MeshVelocity& mesh_velocity_argument) {
  ASSERT_DEVICE_CAPABLE(DataType, DtSpacetimeMetric, LapseTarget,
                        SpacetimeMetric, Pi, MeshVelocity);
  namespace detail = TimeDerivativeKernels_detail;
  auto& spatial_metric = get<Tags::SpatialMetric<DataType>>(*temps);
  auto& inverse_spatial_metric =
      get<Tags::InverseSpatialMetric<DataType>>(*temps);
  auto& shift = get<Tags::Shift<DataType>>(*temps);
  auto& lapse = get<Tags::Lapse<DataType>>(*temps);
  tenex::evaluate<ti::i, ti::j>(make_not_null(&spatial_metric),
                                spacetime_metric(ti::i, ti::j));
  detail::compute_inverse_spatial_metric(
      make_not_null(&inverse_spatial_metric),
      make_not_null(&get<Tags::OneOverDetSpatialMetric<DataType>>(*temps)),
      spatial_metric);
  tenex::evaluate<ti::I>(
      make_not_null(&shift),
      inverse_spatial_metric(ti::I, ti::J) * spacetime_metric(ti::j, ti::t));
  tenex::evaluate(make_not_null(&lapse),
                  sqrt(-spacetime_metric(ti::t, ti::t) +
                       shift(ti::I) * spacetime_metric(ti::i, ti::t)));
  detail::store(lapse_target, lapse());
  detail::store<ti::I>(shift_target, shift(ti::I));
  detail::store<ti::I, ti::J>(inverse_spatial_metric_target,
                              inverse_spatial_metric(ti::I, ti::J));

  auto& d4_metric = get<Tags::D4SpacetimeMetric<DataType>>(*temps);
  detail::compute_d4_spacetime_metric(make_not_null(&d4_metric), lapse, shift,
                                      pi, phi);
  if constexpr (std::is_same_v<MeshVelocity, Unused>) {
    tenex::evaluate<ti::a, ti::b>(
        dt_spacetime_metric, d4_metric(ti::t, ti::a, ti::b) +
                                 (1.0 + gamma1()) * shift(ti::I) *
                                     (d_spacetime_metric(ti::i, ti::a, ti::b) -
                                      phi(ti::i, ti::a, ti::b)));
  } else {
    const auto& mesh_velocity = detail::read_once<DataType, ti::I>(
        make_not_null(&get<Tags::MeshVelocity<DataType>>(*temps)),
        mesh_velocity_argument);
    tenex::evaluate<ti::a, ti::b>(
        dt_spacetime_metric,
        d4_metric(ti::t, ti::a, ti::b) +
            ((1.0 + gamma1()) * shift(ti::I) +
             gamma1() * mesh_velocity(ti::I)) *
                (d_spacetime_metric(ti::i, ti::a, ti::b) -
                 phi(ti::i, ti::a, ti::b)) +
            mesh_velocity(ti::I) * d_spacetime_metric(ti::i, ti::a, ti::b));
  }

  auto& inverse_spacetime_metric =
      get<Tags::InverseSpacetimeMetric<DataType>>(*temps);
  auto& one_over_lapse = get<Tags::OneOverLapse<DataType>>(*temps);
  tenex::evaluate(make_not_null(&one_over_lapse), 1.0 / lapse());
  detail::compute_inverse_spacetime_metric(
      make_not_null(&inverse_spacetime_metric), one_over_lapse, shift,
      inverse_spatial_metric);
  auto& christoffel = get<Tags::ChristoffelFirstKind<DataType>>(*temps);
  tenex::evaluate<ti::c, ti::a, ti::b>(
      make_not_null(&christoffel),
      0.5 * (d4_metric(ti::a, ti::b, ti::c) + d4_metric(ti::b, ti::a, ti::c) -
             d4_metric(ti::c, ti::a, ti::b)));
  auto& christoffel_3_up = get<Tags::ChristoffelThirdIndexUp<DataType>>(*temps);
  tenex::evaluate<ti::a, ti::b, ti::C>(
      make_not_null(&christoffel_3_up),
      christoffel(ti::a, ti::b, ti::d) *
          inverse_spacetime_metric(ti::C, ti::D));
  detail::store<ti::a>(gauge_constraint_target,
                       christoffel_3_up(ti::a, ti::b, ti::B));
  detail::store<ti::a, ti::b>(christoffel_contraction_target,
                              christoffel_3_up(ti::a, ti::c, ti::D) *
                                  christoffel_3_up(ti::b, ti::d, ti::C));
}

/*!
 * \brief Kernel 2 (for gauges other than the harmonic gauge): adds the gauge
 * source function \f$H_a\f$ to the `gauge_constraint` and computes the gauge
 * terms of \f$\partial_t \Pi_{ab}\f$ before the factor of the lapse,
 * \f$2 H^d \Gamma_{dab} - \partial_a H_b - \partial_b H_a\f$, as
 * `gh::TimeDerivative`
 *
 * \details The `gauge_constraint` and `gauge_dt_pi_term` are leaves at a grid
 * point (`double`s) or `gsl::not_null` tensors (`DataVector`s).
 * `d4_gauge_h(a, b)` is \f$\partial_a H_b\f$.
 */
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename GaugeConstraint, typename GaugeDtPiTerm,
          typename Pi, typename Phi, typename Lapse, typename Shift,
          typename InverseSpatialMetric>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void gauge_kernel(
    const gsl::not_null<Temporaries<DataType>*> temps,
    const GaugeConstraint& gauge_constraint,
    const GaugeDtPiTerm& gauge_dt_pi_term,
    const tnsr::a<DataType, dim>& gauge_h,
    const tnsr::ab<DataType, dim>& d4_gauge_h, const Pi& pi, const Phi& phi,
    const Lapse& lapse_argument, const Shift& shift_argument,
    const InverseSpatialMetric& inverse_spatial_metric_argument) {
  ASSERT_DEVICE_CAPABLE(DataType, GaugeConstraint, GaugeDtPiTerm, Pi, Phi,
                        Lapse, Shift, InverseSpatialMetric);
  namespace detail = TimeDerivativeKernels_detail;
  if constexpr (store_intermediates<DataType>) {
    tenex::update<ti::a>(gauge_constraint,
                         (*gauge_constraint)(ti::a) + gauge_h(ti::a));
  } else {
    // Each component is only read for computing itself
    tenex::evaluate<ti::a>(gauge_constraint,
                           gauge_constraint(ti::a) + gauge_h(ti::a));
  }
  auto& inverse_spacetime_metric =
      get<Tags::InverseSpacetimeMetric<DataType>>(*temps);
  auto& d4_metric = get<Tags::D4SpacetimeMetric<DataType>>(*temps);
  if constexpr (not store_intermediates<DataType>) {
    // With `DataVector`s the metric kernel computed them
    const auto& lapse = detail::read_once<DataType>(
        make_not_null(&get<Tags::Lapse<DataType>>(*temps)), lapse_argument);
    const auto& shift = detail::read_once<DataType, ti::I>(
        make_not_null(&get<Tags::Shift<DataType>>(*temps)), shift_argument);
    const auto& inverse_spatial_metric =
        detail::read_once<DataType, ti::I, ti::J>(
            make_not_null(&get<Tags::InverseSpatialMetric<DataType>>(*temps)),
            inverse_spatial_metric_argument);
    auto& one_over_lapse = get<Tags::OneOverLapse<DataType>>(*temps);
    tenex::evaluate(make_not_null(&one_over_lapse), 1.0 / lapse());
    detail::compute_inverse_spacetime_metric(
        make_not_null(&inverse_spacetime_metric), one_over_lapse, shift,
        inverse_spatial_metric);
    detail::compute_d4_spacetime_metric(make_not_null(&d4_metric), lapse, shift,
                                        pi, phi);
  }
  auto& gauge_h_up = get<Tags::GaugeHUp<DataType>>(*temps);
  tenex::evaluate<ti::A>(
      make_not_null(&gauge_h_up),
      inverse_spacetime_metric(ti::A, ti::B) * gauge_h(ti::b));
  // 2 H^d Gamma_{dab}, with
  // Gamma_{dab} = (d_a g_{bd} + d_b g_{ad} - d_d g_{ab}) / 2
  tenex::evaluate<ti::a, ti::b>(
      gauge_dt_pi_term,
      gauge_h_up(ti::D) *
              (d4_metric(ti::a, ti::b, ti::d) + d4_metric(ti::b, ti::a, ti::d) -
               d4_metric(ti::d, ti::a, ti::b)) -
          d4_gauge_h(ti::a, ti::b) - d4_gauge_h(ti::b, ti::a));
}

/*!
 * \brief Kernel 3: \f$\partial_t \Pi_{ab}\f$
 *
 * \details The components with time indices are evaluated separately, so that
 * the terms with the normal one-form \f$n_a = (-\alpha, 0, 0, 0)\f$ only
 * appear where they don't vanish. The `gauge_dt_pi_term` (see
 * `gauge_kernel()`) and the `mesh_velocity` are leaves, tensors or `Unused`.
 */
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename DtPi, typename SpacetimeMetric,
          typename Pi, typename Phi, typename DSpacetimeMetric, typename DPi,
          typename DPhi, typename Gamma0, typename Gamma1, typename Gamma2,
          typename Lapse, typename Shift, typename InverseSpatialMetric,
          typename Contraction, typename GaugeConstraint, typename MeshVelocity,
          typename GaugeDtPiTerm>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void dt_pi_kernel(
    const gsl::not_null<Temporaries<DataType>*> temps, const DtPi& dt_pi,
    const SpacetimeMetric& spacetime_metric, const Pi& pi, const Phi& phi,
    const DSpacetimeMetric& d_spacetime_metric, const DPi& d_pi,
    const DPhi& d_phi, const Gamma0& gamma0, const Gamma1& gamma1,
    const Gamma2& gamma2, const Lapse& lapse, const Shift& shift,
    const InverseSpatialMetric& inverse_spatial_metric,
    const Contraction& christoffel_contraction,
    const GaugeConstraint& gauge_constraint, const MeshVelocity& mesh_velocity,
    const GaugeDtPiTerm& gauge_dt_pi_term) {
  ASSERT_DEVICE_CAPABLE(DataType, DtPi, Lapse, Shift, InverseSpatialMetric,
                        Contraction, GaugeConstraint, MeshVelocity);
  namespace detail = TimeDerivativeKernels_detail;
  const auto& lapse_value = detail::read_once<DataType>(
      make_not_null(&get<Tags::Lapse<DataType>>(*temps)), lapse);
  const auto& shift_value = detail::read_once<DataType, ti::I>(
      make_not_null(&get<Tags::Shift<DataType>>(*temps)), shift);
  const auto& inverse_spatial_metric_value =
      detail::read_once<DataType, ti::I, ti::J>(
          make_not_null(&get<Tags::InverseSpatialMetric<DataType>>(*temps)),
          inverse_spatial_metric);
  const auto& contraction_value = detail::read_once<DataType, ti::a, ti::b>(
      make_not_null(&get<Tags::ChristoffelContraction<DataType>>(*temps)),
      christoffel_contraction);
  const auto& gauge_constraint_value = detail::read_once<DataType, ti::a>(
      make_not_null(&get<Tags::GaugeConstraint<DataType>>(*temps)),
      gauge_constraint);
  const auto call = [&](const auto& mesh_velocity_value) {
    detail::dt_pi_impl<DataType>(
        temps, dt_pi, spacetime_metric, pi, phi, d_spacetime_metric, d_pi,
        d_phi, gamma0, gamma1, gamma2, lapse_value, shift_value,
        inverse_spatial_metric_value, contraction_value, gauge_constraint_value,
        mesh_velocity_value, gauge_dt_pi_term);
  };
  if constexpr (std::is_same_v<MeshVelocity, Unused>) {
    call(mesh_velocity);
  } else {
    call(detail::read_once<DataType, ti::I>(
        make_not_null(&get<Tags::MeshVelocity<DataType>>(*temps)),
        mesh_velocity));
  }
}

/*!
 * \brief Kernel 4: \f$\partial_t \Phi_{iab}\f$
 *
 * \details The `mesh_velocity` is a leaf, a tensor or `Unused`.
 */
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename DtPhi, typename Pi, typename Phi,
          typename DSpacetimeMetric, typename DPi, typename DPhi,
          typename Gamma2, typename Lapse, typename Shift,
          typename InverseSpatialMetric, typename MeshVelocity>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void dt_phi_kernel(
    const gsl::not_null<Temporaries<DataType>*> temps, const DtPhi& dt_phi,
    const Pi& pi, const Phi& phi, const DSpacetimeMetric& d_spacetime_metric,
    const DPi& d_pi, const DPhi& d_phi, const Gamma2& gamma2,
    const Lapse& lapse, const Shift& shift,
    const InverseSpatialMetric& inverse_spatial_metric,
    const MeshVelocity& mesh_velocity) {
  ASSERT_DEVICE_CAPABLE(DataType, DtPhi, Lapse, Shift, InverseSpatialMetric,
                        MeshVelocity);
  namespace detail = TimeDerivativeKernels_detail;
  const auto& lapse_value = detail::read_once<DataType>(
      make_not_null(&get<Tags::Lapse<DataType>>(*temps)), lapse);
  const auto& shift_value = detail::read_once<DataType, ti::I>(
      make_not_null(&get<Tags::Shift<DataType>>(*temps)), shift);
  const auto& inverse_spatial_metric_value =
      detail::read_once<DataType, ti::I, ti::J>(
          make_not_null(&get<Tags::InverseSpatialMetric<DataType>>(*temps)),
          inverse_spatial_metric);
  const auto call = [&](const auto& mesh_velocity_value) {
    detail::dt_phi_impl<DataType>(temps, dt_phi, pi, phi, d_spacetime_metric,
                                  d_pi, d_phi, gamma2, lapse_value, shift_value,
                                  inverse_spatial_metric_value,
                                  mesh_velocity_value);
  };
  if constexpr (std::is_same_v<MeshVelocity, Unused>) {
    call(mesh_velocity);
  } else {
    call(detail::read_once<DataType, ti::I>(
        make_not_null(&get<Tags::MeshVelocity<DataType>>(*temps)),
        mesh_velocity));
  }
}
}  // namespace gh::time_derivative_kernels
