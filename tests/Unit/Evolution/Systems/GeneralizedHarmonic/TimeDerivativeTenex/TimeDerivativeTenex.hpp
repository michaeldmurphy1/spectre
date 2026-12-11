// Distributed under the MIT License.
// See LICENSE.txt for details.

/// \file
/// The GH time derivative (harmonic gauge, static mesh) in the three kernels of
/// `gh::TimeDerivativeOnDevice`, written with tensor expressions and templated
/// on the data type, so that the same source runs on the host with
/// `DataVector`s and on the device with `double`s (one grid point per thread).
///
/// A test-only prototype (see Test_TimeDerivativeTenexKokkos.cpp), to compare
/// with the hand-written kernels of `gh::TimeDerivativeOnDevice`.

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

namespace gh_tenex {
constexpr size_t dim = 3;

/*!
 * \brief Whether the kernels store intermediate results or recompute them
 * where they are used
 *
 * \details With `DataVector`s (the host), storing an intermediate result costs
 * a pass over memory and saves recomputing it for every component that uses
 * it, and the kernels reuse intermediates of earlier kernels. With `double`s
 * (one grid point per GPU thread), stored intermediates take registers (or
 * spill), so the kernels recompute cheap contractions where they are used and
 * read the inputs where they are used.
 */
template <typename DataType>
constexpr bool store_intermediates = not std::is_fundamental_v<DataType>;

namespace Tags {
#define GH_TENEX_TAG(NAME, TYPE)            \
  template <typename DataType>              \
  struct NAME : db::SimpleTag {             \
    using type = tnsr::TYPE<DataType, dim>; \
  };
GH_TENEX_TAG(SpatialMetric, ii)
GH_TENEX_TAG(InverseSpatialMetric, II)
GH_TENEX_TAG(Shift, I)
GH_TENEX_TAG(InverseSpacetimeMetric, AA)
GH_TENEX_TAG(D4SpacetimeMetric, abb)
GH_TENEX_TAG(ChristoffelFirstKind, abb)
GH_TENEX_TAG(ChristoffelThirdIndexUp, abC)
GH_TENEX_TAG(ChristoffelContraction, aa)
GH_TENEX_TAG(GaugeConstraint, a)
GH_TENEX_TAG(Normal, A)
GH_TENEX_TAG(NormalOneForm, a)
GH_TENEX_TAG(PiOneNormal, a)
GH_TENEX_TAG(PiSecondIndexUp, aB)
GH_TENEX_TAG(PhiFirstIndexUp, Iaa)
GH_TENEX_TAG(PhiThirdIndexUp, iaB)
GH_TENEX_TAG(PhiOneNormal, ia)
GH_TENEX_TAG(HalfPhiTwoNormals, i)
#undef GH_TENEX_TAG
#define GH_TENEX_SCALAR_TAG(NAME)  \
  template <typename DataType>     \
  struct NAME : db::SimpleTag {    \
    using type = Scalar<DataType>; \
  };
GH_TENEX_SCALAR_TAG(Lapse)
GH_TENEX_SCALAR_TAG(OneOverLapse)
GH_TENEX_SCALAR_TAG(OneOverDetSpatialMetric)
GH_TENEX_SCALAR_TAG(HalfPiTwoNormals)
GH_TENEX_SCALAR_TAG(NormalDotGaugeConstraint)
#undef GH_TENEX_SCALAR_TAG
}  // namespace Tags

/// The temporaries of all kernels. On the host they live for all three
/// kernels of a block of points (and the lapse, shift, inverse spatial
/// metric, Christoffel contraction and gauge constraint are the cache between
/// the kernels); on the device each kernel has its own.
template <typename DataType>
using temporary_tags = tmpl::list<
    Tags::SpatialMetric<DataType>, Tags::OneOverDetSpatialMetric<DataType>,
    Tags::InverseSpatialMetric<DataType>, Tags::Shift<DataType>,
    Tags::Lapse<DataType>, Tags::OneOverLapse<DataType>,
    Tags::InverseSpacetimeMetric<DataType>, Tags::D4SpacetimeMetric<DataType>,
    Tags::ChristoffelFirstKind<DataType>,
    Tags::ChristoffelThirdIndexUp<DataType>,
    Tags::ChristoffelContraction<DataType>, Tags::GaugeConstraint<DataType>,
    Tags::Normal<DataType>, Tags::NormalOneForm<DataType>,
    Tags::PiOneNormal<DataType>, Tags::HalfPiTwoNormals<DataType>,
    Tags::NormalDotGaugeConstraint<DataType>, Tags::PiSecondIndexUp<DataType>,
    Tags::PhiFirstIndexUp<DataType>, Tags::PhiThirdIndexUp<DataType>,
    Tags::PhiOneNormal<DataType>, Tags::HalfPhiTwoNormals<DataType>>;

template <typename DataType>
using Temporaries = TempBuffer<temporary_tags<DataType>>;

/// A result that the kernels compute directly in the temporaries (the cache on
/// the host), so there is nothing to store
struct InTemporaries {};

namespace detail {
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <auto&... Indices, typename Target, typename Expression>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void store(const Target& target,
                                                 const Expression& expression) {
  ASSERT_DEVICE_CAPABLE(Target);
  if constexpr (not std::is_same_v<Target, InTemporaries>) {
    tenex::evaluate<Indices...>(target, expression);
  }
}

/*!
 * \brief An intermediate result `builder(indices...)`: stored in `storage`
 * and read from there if `Store`, else recomputed where it is used
 *
 * \details Returns a callable that takes the generic indices to use, e.g.
 * `pi_2_up(ti::b, ti::D)`. The `builder` takes the generic indices and returns
 * the tensor expression; its summed indices must not appear where the result
 * is used.
 */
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

/// The inverse of the spatial metric (not a tensor expression)
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void inverse_spatial_metric(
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

SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename Shift, typename InverseSpatialMetric>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void inverse_spacetime_metric(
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

SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename Shift>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void normal_vector(
    const gsl::not_null<tnsr::A<DataType, dim>*> result,
    const Scalar<DataType>& one_over_lapse, const Shift& shift) {
  ASSERT_DEVICE_CAPABLE(DataType, Shift);
  tenex::evaluate<ti::T>(result, one_over_lapse());
  tenex::evaluate<ti::I>(result, -shift(ti::I) * one_over_lapse());
}

// g^{IL} Phi_{lab}
template <typename InverseSpatialMetric, typename Phi>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION auto phi_first_index_up_builder(
    const InverseSpatialMetric& inverse_spatial_metric, const Phi& phi) {
  return [&inverse_spatial_metric, &phi](auto up_i, auto a, auto b) {
    return inverse_spatial_metric(up_i, ti::L) * phi(ti::l, a, b);
  };
}
}  // namespace detail

/*!
 * \brief Kernel 1: the lapse, shift and inverse spatial metric (the cache),
 * \f$\partial_t g_{ab}\f$, the gauge constraint \f$C_a\f$ and the contraction
 * \f$\Gamma_{ac}{}^d \Gamma_{bd}{}^c\f$ of the Christoffel symbols.
 *
 * \details The inputs are tensors (host) or tensor expression leaves at a grid
 * point (`tenex::at_point`, device), the targets are `gsl::not_null` tensors,
 * points of batches, or `InTemporaries`.
 */
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, typename DtSpacetimeMetric, typename LapseTarget,
          typename ShiftTarget, typename InverseSpatialMetricTarget,
          typename ContractionTarget, typename GaugeConstraintTarget,
          typename SpacetimeMetric, typename Pi, typename Phi,
          typename DSpacetimeMetric, typename Gamma1>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void metric_kernel(
    const gsl::not_null<Temporaries<DataType>*> temps,
    const DtSpacetimeMetric& dt_spacetime_metric,
    const LapseTarget& lapse_target, const ShiftTarget& shift_target,
    const InverseSpatialMetricTarget& inverse_spatial_metric_target,
    const ContractionTarget& christoffel_contraction_target,
    const GaugeConstraintTarget& gauge_constraint_target,
    const SpacetimeMetric& spacetime_metric, const Pi& pi, const Phi& phi,
    const DSpacetimeMetric& d_spacetime_metric, const Gamma1& gamma1) {
  ASSERT_DEVICE_CAPABLE(DataType, DtSpacetimeMetric, SpacetimeMetric);
  auto& spatial_metric = get<Tags::SpatialMetric<DataType>>(*temps);
  auto& inverse_spatial_metric =
      get<Tags::InverseSpatialMetric<DataType>>(*temps);
  auto& shift = get<Tags::Shift<DataType>>(*temps);
  auto& lapse = get<Tags::Lapse<DataType>>(*temps);
  tenex::evaluate<ti::i, ti::j>(make_not_null(&spatial_metric),
                                spacetime_metric(ti::i, ti::j));
  detail::inverse_spatial_metric(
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

  // The spacetime derivative of the metric, with the time derivative without
  // the constraint terms
  auto& d4_metric = get<Tags::D4SpacetimeMetric<DataType>>(*temps);
  tenex::evaluate<ti::t, ti::a, ti::b>(
      make_not_null(&d4_metric),
      -lapse() * pi(ti::a, ti::b) + shift(ti::I) * phi(ti::i, ti::a, ti::b));
  tenex::evaluate<ti::i, ti::a, ti::b>(make_not_null(&d4_metric),
                                       phi(ti::i, ti::a, ti::b));
  tenex::evaluate<ti::a, ti::b>(
      dt_spacetime_metric, d4_metric(ti::t, ti::a, ti::b) +
                               (1.0 + gamma1()) * shift(ti::I) *
                                   (d_spacetime_metric(ti::i, ti::a, ti::b) -
                                    phi(ti::i, ti::a, ti::b)));

  auto& inverse_spacetime_metric =
      get<Tags::InverseSpacetimeMetric<DataType>>(*temps);
  auto& one_over_lapse = get<Tags::OneOverLapse<DataType>>(*temps);
  tenex::evaluate(make_not_null(&one_over_lapse), 1.0 / lapse());
  detail::inverse_spacetime_metric(make_not_null(&inverse_spacetime_metric),
                                   one_over_lapse, shift,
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

namespace detail {
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, bool StorePi2Up, bool StorePhi1Up,
          bool StorePhi3Up, bool SplitTimeComponents, typename DtPi,
          typename SpacetimeMetric, typename Pi, typename Phi,
          typename DSpacetimeMetric, typename DPi, typename DPhi,
          typename Gamma0, typename Gamma1, typename Gamma2, typename Lapse,
          typename Shift, typename InverseSpatialMetric, typename Contraction,
          typename GaugeConstraint>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void dt_pi_impl(
    const gsl::not_null<Temporaries<DataType>*> temps, const DtPi& dt_pi,
    const SpacetimeMetric& spacetime_metric, const Pi& pi, const Phi& phi,
    const DSpacetimeMetric& d_spacetime_metric, const DPi& d_pi,
    const DPhi& d_phi, const Gamma0& gamma0, const Gamma1& gamma1,
    const Gamma2& gamma2, const Lapse& lapse, const Shift& shift,
    const InverseSpatialMetric& inverse_spatial_metric,
    const Contraction& christoffel_contraction,
    const GaugeConstraint& gauge_constraint) {
  ASSERT_DEVICE_CAPABLE(DataType, DtPi, SpacetimeMetric);
  constexpr bool store = store_intermediates<DataType>;
  constexpr bool store_pi_2_up = store or StorePi2Up;
  constexpr bool store_phi_1_up = store or StorePhi1Up;
  constexpr bool store_phi_3_up = store or StorePhi3Up;
  auto& one_over_lapse = get<Tags::OneOverLapse<DataType>>(*temps);
  auto& inverse_spacetime_metric =
      get<Tags::InverseSpacetimeMetric<DataType>>(*temps);
  if constexpr (not store) {
    // On the host kernel 1 computed them for this block
    tenex::evaluate(make_not_null(&one_over_lapse), 1.0 / lapse());
    detail::inverse_spacetime_metric(make_not_null(&inverse_spacetime_metric),
                                     one_over_lapse, shift,
                                     inverse_spatial_metric);
  }
  auto& normal = get<Tags::Normal<DataType>>(*temps);
  normal_vector(make_not_null(&normal), one_over_lapse, shift);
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
  const auto pi_2_up = intermediate<store_pi_2_up, ti::b, ti::C>(
      make_not_null(&get<Tags::PiSecondIndexUp<DataType>>(*temps)),
      [&](auto b, auto up_c) { return inv4(up_c, ti::H) * pi(b, ti::h); });
  // g^{IL} Phi_{lab}
  const auto phi_1_up = intermediate<store_phi_1_up, ti::I, ti::a, ti::b>(
      make_not_null(&get<Tags::PhiFirstIndexUp<DataType>>(*temps)),
      phi_first_index_up_builder(inverse_spatial_metric, phi));
  // g^{C G} Phi_{i b g}
  const auto phi_3_up = intermediate<store_phi_3_up, ti::i, ti::b, ti::C>(
      make_not_null(&get<Tags::PhiThirdIndexUp<DataType>>(*temps)),
      [&](auto i, auto b, auto up_c) {
        return inv4(up_c, ti::G) * phi(i, b, ti::g);
      });

  // All terms of the bracket that is multiplied by the lapse, except the ones
  // proportional to the normal one-form n_a = (-lapse, 0, 0, 0), for the
  // result indices `a` and `b`
  const auto bracket = [&](auto a, auto b) {
    return -normal_dot_gauge_constraint() * spacetime_metric(a, b) -
           half_pi_two_normals() * pi(a, b) -
           2.0 * pi(a, ti::d) * pi_2_up(b, ti::D) +
           2.0 * phi_1_up(ti::N, a, ti::d) * phi_3_up(ti::n, b, ti::D) -
           2.0 * christoffel_contraction(a, b) -
           pi_one_normal(ti::j) * phi_1_up(ti::J, a, b) -
           inverse_spatial_metric(ti::I, ti::J) * d_phi(ti::i, ti::j, a, b);
  };
  const auto constraint_and_advection = [&](auto a, auto b) {
    return gamma1() * gamma2() * shift(ti::I) *
               (d_spacetime_metric(ti::i, a, b) - phi(ti::i, a, b)) +
           shift(ti::I) * d_pi(ti::i, a, b);
  };
  if constexpr (SplitTimeComponents or store) {
    // The terms gamma0 (n_a C_b + n_b C_a) of the bracket are only in the
    // components with a time index
    tenex::evaluate<ti::t, ti::t>(
        dt_pi, (-2.0 * gamma0() * lapse() * gauge_constraint(ti::t) +
                bracket(ti::t, ti::t)) *
                       lapse() +
                   constraint_and_advection(ti::t, ti::t));
    tenex::evaluate<ti::t, ti::k>(
        dt_pi, (-gamma0() * lapse() * gauge_constraint(ti::k) +
                bracket(ti::t, ti::k)) *
                       lapse() +
                   constraint_and_advection(ti::t, ti::k));
    tenex::evaluate<ti::k, ti::m>(dt_pi,
                                  bracket(ti::k, ti::m) * lapse() +
                                      constraint_and_advection(ti::k, ti::m));
  } else {
    auto& normal_one_form = get<Tags::NormalOneForm<DataType>>(*temps);
    tenex::evaluate<ti::t>(make_not_null(&normal_one_form), -lapse());
    get<1>(normal_one_form) = 0.0;
    get<2>(normal_one_form) = 0.0;
    get<3>(normal_one_form) = 0.0;
    tenex::evaluate<ti::a, ti::b>(
        dt_pi, (gamma0() * (normal_one_form(ti::a) * gauge_constraint(ti::b) +
                            normal_one_form(ti::b) * gauge_constraint(ti::a)) +
                bracket(ti::a, ti::b)) *
                       lapse() +
                   constraint_and_advection(ti::a, ti::b));
  }
}
}  // namespace detail

/*!
 * \brief Kernel 2: \f$\partial_t \Pi_{ab}\f$
 *
 * \details With `double`s:
 * - `StorePi2Up`, `StorePhi1Up` and `StorePhi3Up` keep the contractions
 *   \f$g^{cd}\Pi_{bd}\f$, \f$\gamma^{ij}\Phi_{jab}\f$ and
 *   \f$g^{cd}\Phi_{ibd}\f$ in (local) temporaries instead of recomputing them
 *   where they are used (with `DataVector`s they are always stored);
 * - `SplitTimeComponents` evaluates the components with time indices
 *   separately, so that the terms with the normal one-form only appear where
 *   they don't vanish (always with `DataVector`s);
 * - `LoadCache` reads the lapse, shift, inverse spatial metric, gauge
 *   constraint and Christoffel contraction into local temporaries once instead
 *   of where they are used.
 */
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, bool StorePi2Up = false, bool StorePhi1Up = false,
          bool StorePhi3Up = false, bool SplitTimeComponents = false,
          bool LoadCache = false, typename DtPi, typename SpacetimeMetric,
          typename Pi, typename Phi, typename DSpacetimeMetric, typename DPi,
          typename DPhi, typename Gamma0, typename Gamma1, typename Gamma2,
          typename Lapse, typename Shift, typename InverseSpatialMetric,
          typename Contraction, typename GaugeConstraint>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void dt_pi_kernel(
    const gsl::not_null<Temporaries<DataType>*> temps, const DtPi& dt_pi,
    const SpacetimeMetric& spacetime_metric, const Pi& pi, const Phi& phi,
    const DSpacetimeMetric& d_spacetime_metric, const DPi& d_pi,
    const DPhi& d_phi, const Gamma0& gamma0, const Gamma1& gamma1,
    const Gamma2& gamma2, const Lapse& lapse, const Shift& shift,
    const InverseSpatialMetric& inverse_spatial_metric,
    const Contraction& christoffel_contraction,
    const GaugeConstraint& gauge_constraint) {
  ASSERT_DEVICE_CAPABLE(DataType, DtPi, SpacetimeMetric);
  if constexpr (LoadCache and not store_intermediates<DataType>) {
    auto& lapse_value = get<Tags::Lapse<DataType>>(*temps);
    auto& shift_value = get<Tags::Shift<DataType>>(*temps);
    auto& inverse_spatial_metric_value =
        get<Tags::InverseSpatialMetric<DataType>>(*temps);
    auto& contraction_value =
        get<Tags::ChristoffelContraction<DataType>>(*temps);
    auto& gauge_constraint_value = get<Tags::GaugeConstraint<DataType>>(*temps);
    tenex::evaluate(make_not_null(&lapse_value), lapse());
    tenex::evaluate<ti::I>(make_not_null(&shift_value), shift(ti::I));
    tenex::evaluate<ti::I, ti::J>(make_not_null(&inverse_spatial_metric_value),
                                  inverse_spatial_metric(ti::I, ti::J));
    tenex::evaluate<ti::a, ti::b>(make_not_null(&contraction_value),
                                  christoffel_contraction(ti::a, ti::b));
    tenex::evaluate<ti::a>(make_not_null(&gauge_constraint_value),
                           gauge_constraint(ti::a));
    detail::dt_pi_impl<DataType, StorePi2Up, StorePhi1Up, StorePhi3Up,
                       SplitTimeComponents>(
        temps, dt_pi, spacetime_metric, pi, phi, d_spacetime_metric, d_pi,
        d_phi, gamma0, gamma1, gamma2, lapse_value, shift_value,
        inverse_spatial_metric_value, contraction_value,
        gauge_constraint_value);
  } else {
    detail::dt_pi_impl<DataType, StorePi2Up, StorePhi1Up, StorePhi3Up,
                       SplitTimeComponents>(
        temps, dt_pi, spacetime_metric, pi, phi, d_spacetime_metric, d_pi,
        d_phi, gamma0, gamma1, gamma2, lapse, shift, inverse_spatial_metric,
        christoffel_contraction, gauge_constraint);
  }
}

/*!
 * \brief Kernel 3: \f$\partial_t \Phi_{iab}\f$
 *
 * \details With `double`s:
 * - `StorePhiFirstIndexUp` stores \f$\gamma^{ij}\Phi_{jab}\f$ in the (local)
 *   temporaries instead of recomputing it for each component, which reads
 *   \f$\Phi\f$ fewer times but takes more registers;
 * - `LoadCache` reads the lapse, shift and inverse spatial metric into local
 *   temporaries once instead of where they are used.
 */
SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
template <typename DataType, bool StorePhiFirstIndexUp = false,
          bool LoadCache = false, typename DtPhi, typename Pi, typename Phi,
          typename DSpacetimeMetric, typename DPi, typename DPhi,
          typename Gamma2, typename Lapse, typename Shift,
          typename InverseSpatialMetric>
SPECTRE_ALWAYS_INLINE KOKKOS_FUNCTION void dt_phi_kernel(
    const gsl::not_null<Temporaries<DataType>*> temps, const DtPhi& dt_phi,
    const Pi& pi, const Phi& phi, const DSpacetimeMetric& d_spacetime_metric,
    const DPi& d_pi, const DPhi& d_phi, const Gamma2& gamma2,
    const Lapse& lapse_leaf, const Shift& shift_leaf,
    const InverseSpatialMetric& inverse_spatial_metric_leaf) {
  ASSERT_DEVICE_CAPABLE(DataType, DtPhi, Pi);
  constexpr bool store = store_intermediates<DataType>;
  const auto body = [&](const auto& lapse, const auto& shift,
                        const auto& inverse_spatial_metric) {
    auto& normal = get<Tags::Normal<DataType>>(*temps);
    if constexpr (not store) {
      // On the host kernel 2 computed it for this block
      auto& one_over_lapse = get<Tags::OneOverLapse<DataType>>(*temps);
      tenex::evaluate(make_not_null(&one_over_lapse), 1.0 / lapse());
      detail::normal_vector(make_not_null(&normal), one_over_lapse, shift);
    }
    auto& phi_one_normal = get<Tags::PhiOneNormal<DataType>>(*temps);
    tenex::evaluate<ti::i, ti::b>(make_not_null(&phi_one_normal),
                                  normal(ti::A) * phi(ti::i, ti::a, ti::b));
    auto& half_phi_two_normals = get<Tags::HalfPhiTwoNormals<DataType>>(*temps);
    tenex::evaluate<ti::i>(make_not_null(&half_phi_two_normals),
                           0.5 * normal(ti::B) * phi_one_normal(ti::i, ti::b));
    const auto phi_1_up = [&]() {
      if constexpr (store) {
        // Kernel 2 stored it for this block
        return [&temps](auto... indices) {
          return get<Tags::PhiFirstIndexUp<DataType>>(*temps)(indices...);
        };
      } else if constexpr (StorePhiFirstIndexUp) {
        return detail::intermediate<true, ti::I, ti::a, ti::b>(
            make_not_null(&get<Tags::PhiFirstIndexUp<DataType>>(*temps)),
            detail::phi_first_index_up_builder(inverse_spatial_metric, phi));
      } else {
        return detail::phi_first_index_up_builder(inverse_spatial_metric, phi);
      }
    }();
    tenex::evaluate<ti::i, ti::a, ti::b>(
        dt_phi, (pi(ti::a, ti::b) * half_phi_two_normals(ti::i) -
                 d_pi(ti::i, ti::a, ti::b) +
                 gamma2() * (d_spacetime_metric(ti::i, ti::a, ti::b) -
                             phi(ti::i, ti::a, ti::b)) +
                 phi_one_normal(ti::i, ti::j) * phi_1_up(ti::J, ti::a, ti::b)) *
                        lapse() +
                    shift(ti::M) * d_phi(ti::m, ti::i, ti::a, ti::b));
  };
  if constexpr (LoadCache and not store) {
    auto& lapse = get<Tags::Lapse<DataType>>(*temps);
    auto& shift = get<Tags::Shift<DataType>>(*temps);
    auto& inverse_spatial_metric =
        get<Tags::InverseSpatialMetric<DataType>>(*temps);
    tenex::evaluate(make_not_null(&lapse), lapse_leaf());
    tenex::evaluate<ti::I>(make_not_null(&shift), shift_leaf(ti::I));
    tenex::evaluate<ti::I, ti::J>(make_not_null(&inverse_spatial_metric),
                                  inverse_spatial_metric_leaf(ti::I, ti::J));
    body(lapse, shift, inverse_spatial_metric);
  } else {
    body(lapse_leaf, shift_leaf, inverse_spatial_metric_leaf);
  }
}
}  // namespace gh_tenex
