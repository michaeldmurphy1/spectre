// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"

#include <memory>
#include <optional>
#include <pup.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.tpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/TMPL.hpp"

namespace gh::BoundaryCorrections {
template <size_t Dim>
UpwindPenalty<Dim>::UpwindPenalty(CkMigrateMessage* msg)
    : BoundaryCorrection(msg) {}

template <size_t Dim>
std::unique_ptr<evolution::BoundaryCorrection> UpwindPenalty<Dim>::get_clone()
    const {
  return std::make_unique<UpwindPenalty>(*this);
}

template <size_t Dim>
void UpwindPenalty<Dim>::pup(PUP::er& p) {
  BoundaryCorrection::pup(p);
}

#ifndef SPECTRE_KOKKOS_DEVICE_PASS
template <size_t Dim>
double UpwindPenalty<Dim>::dg_package_data(
    const gsl::not_null<tnsr::aa<DataVector, Dim, Frame::Inertial>*>
        packaged_char_speed_v_spacetime_metric,
    const gsl::not_null<tnsr::iaa<DataVector, Dim, Frame::Inertial>*>
        packaged_char_speed_v_zero,
    const gsl::not_null<tnsr::aa<DataVector, Dim, Frame::Inertial>*>
        packaged_char_speed_v_plus,
    const gsl::not_null<tnsr::aa<DataVector, Dim, Frame::Inertial>*>
        packaged_char_speed_v_minus,
    const gsl::not_null<tnsr::iaa<DataVector, Dim, Frame::Inertial>*>
        packaged_char_speed_n_times_v_plus,
    const gsl::not_null<tnsr::iaa<DataVector, Dim, Frame::Inertial>*>
        packaged_char_speed_n_times_v_minus,
    const gsl::not_null<tnsr::aa<DataVector, Dim, Frame::Inertial>*>
        packaged_char_speed_gamma2_v_spacetime_metric,
    const gsl::not_null<tnsr::a<DataVector, 3, Frame::Inertial>*>
        packaged_char_speeds,

    const tnsr::aa<DataVector, Dim, Frame::Inertial>& spacetime_metric,
    const tnsr::aa<DataVector, Dim, Frame::Inertial>& pi,
    const tnsr::iaa<DataVector, Dim, Frame::Inertial>& phi,

    const Scalar<DataVector>& constraint_gamma1,
    const Scalar<DataVector>& constraint_gamma2,
    const Scalar<DataVector>& lapse,
    const tnsr::I<DataVector, Dim, Frame::Inertial>& shift,

    const tnsr::i<DataVector, Dim, Frame::Inertial>& normal_covector,
    const tnsr::I<DataVector, Dim, Frame::Inertial>& normal_vector,
    const std::optional<tnsr::I<DataVector, Dim, Frame::Inertial>>&
    /*mesh_velocity*/,
    const std::optional<Scalar<DataVector>>& normal_dot_mesh_velocity) const {
  dg_package_data_impl(
      packaged_char_speed_v_spacetime_metric, packaged_char_speed_v_zero,
      packaged_char_speed_v_plus, packaged_char_speed_v_minus,
      packaged_char_speed_n_times_v_plus, packaged_char_speed_n_times_v_minus,
      packaged_char_speed_gamma2_v_spacetime_metric, packaged_char_speeds,
      spacetime_metric, pi, phi, constraint_gamma1, constraint_gamma2, lapse,
      shift, normal_covector, normal_vector,
      normal_dot_mesh_velocity.has_value() ? &*normal_dot_mesh_velocity
                                           : nullptr);
  return max(max(get<0>(*packaged_char_speeds), get<1>(*packaged_char_speeds),
                 get<2>(*packaged_char_speeds), get<3>(*packaged_char_speeds)));
}

template <size_t Dim>
void UpwindPenalty<Dim>::dg_boundary_terms(
    const gsl::not_null<tnsr::aa<DataVector, Dim, Frame::Inertial>*>
        boundary_correction_spacetime_metric,
    const gsl::not_null<tnsr::aa<DataVector, Dim, Frame::Inertial>*>
        boundary_correction_pi,
    const gsl::not_null<tnsr::iaa<DataVector, Dim, Frame::Inertial>*>
        boundary_correction_phi,

    const tnsr::aa<DataVector, Dim, Frame::Inertial>&
        char_speed_v_spacetime_metric_int,
    const tnsr::iaa<DataVector, Dim, Frame::Inertial>& char_speed_v_zero_int,
    const tnsr::aa<DataVector, Dim, Frame::Inertial>& char_speed_v_plus_int,
    const tnsr::aa<DataVector, Dim, Frame::Inertial>& char_speed_v_minus_int,
    const tnsr::iaa<DataVector, Dim, Frame::Inertial>&
        char_speed_normal_times_v_plus_int,
    const tnsr::iaa<DataVector, Dim, Frame::Inertial>&
        char_speed_normal_times_v_minus_int,
    const tnsr::aa<DataVector, Dim, Frame::Inertial>&
        char_speed_constraint_gamma2_v_spacetime_metric_int,
    const tnsr::a<DataVector, 3, Frame::Inertial>& char_speeds_int,

    const tnsr::aa<DataVector, Dim, Frame::Inertial>&
        char_speed_v_spacetime_metric_ext,
    const tnsr::iaa<DataVector, Dim, Frame::Inertial>& char_speed_v_zero_ext,
    const tnsr::aa<DataVector, Dim, Frame::Inertial>& char_speed_v_plus_ext,
    const tnsr::aa<DataVector, Dim, Frame::Inertial>& char_speed_v_minus_ext,
    const tnsr::iaa<DataVector, Dim, Frame::Inertial>&
        char_speed_normal_times_v_plus_ext,
    const tnsr::iaa<DataVector, Dim, Frame::Inertial>&
        char_speed_normal_times_v_minus_ext,
    const tnsr::aa<DataVector, Dim, Frame::Inertial>&
        char_speed_constraint_gamma2_v_spacetime_metric_ext,
    const tnsr::a<DataVector, 3, Frame::Inertial>& char_speeds_ext,
    dg::Formulation /*dg_formulation*/) const {
  dg_boundary_terms_impl(
      boundary_correction_spacetime_metric, boundary_correction_pi,
      boundary_correction_phi, char_speed_v_spacetime_metric_int,
      char_speed_v_zero_int, char_speed_v_plus_int, char_speed_v_minus_int,
      char_speed_normal_times_v_plus_int, char_speed_normal_times_v_minus_int,
      char_speed_constraint_gamma2_v_spacetime_metric_int, char_speeds_int,
      char_speed_v_spacetime_metric_ext, char_speed_v_zero_ext,
      char_speed_v_plus_ext, char_speed_v_minus_ext,
      char_speed_normal_times_v_plus_ext, char_speed_normal_times_v_minus_ext,
      char_speed_constraint_gamma2_v_spacetime_metric_ext, char_speeds_ext);
}
#endif  // SPECTRE_KOKKOS_DEVICE_PASS

template <size_t Dim>
bool operator==(const UpwindPenalty<Dim>& /*lhs*/,
                const UpwindPenalty<Dim>& /*rhs*/) {
  return true;
}

template <size_t Dim>
bool operator!=(const UpwindPenalty<Dim>& lhs, const UpwindPenalty<Dim>& rhs) {
  return not(lhs == rhs);
}

template <size_t Dim>
// NOLINTNEXTLINE
PUP::able::PUP_ID UpwindPenalty<Dim>::my_PUP_ID = 0;

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)
#define DTYPE(data) BOOST_PP_TUPLE_ELEM(1, data)

#define INSTANTIATE_IMPL(_, data)                                              \
  template void UpwindPenalty<DIM(data)>::dg_package_data_impl(                \
      gsl::not_null<tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>*>        \
          packaged_char_speed_v_spacetime_metric,                              \
      gsl::not_null<tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>*>       \
          packaged_char_speed_v_zero,                                          \
      gsl::not_null<tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>*>        \
          packaged_char_speed_v_plus,                                          \
      gsl::not_null<tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>*>        \
          packaged_char_speed_v_minus,                                         \
      gsl::not_null<tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>*>       \
          packaged_char_speed_n_times_v_plus,                                  \
      gsl::not_null<tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>*>       \
          packaged_char_speed_n_times_v_minus,                                 \
      gsl::not_null<tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>*>        \
          packaged_char_speed_gamma2_v_spacetime_metric,                       \
      gsl::not_null<tnsr::a<DTYPE(data), 3, Frame::Inertial>*>                 \
          packaged_char_speeds,                                                \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          spacetime_metric,                                                    \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>& pi,             \
      const tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>& phi,           \
      const Scalar<DTYPE(data)>& constraint_gamma1,                            \
      const Scalar<DTYPE(data)>& constraint_gamma2,                            \
      const Scalar<DTYPE(data)>& lapse,                                        \
      const tnsr::I<DTYPE(data), DIM(data), Frame::Inertial>& shift,           \
      const tnsr::i<DTYPE(data), DIM(data), Frame::Inertial>& normal_covector, \
      const tnsr::I<DTYPE(data), DIM(data), Frame::Inertial>& normal_vector,   \
      const Scalar<DTYPE(data)>* normal_dot_mesh_velocity);                    \
  template void UpwindPenalty<DIM(data)>::dg_boundary_terms_impl(              \
      gsl::not_null<tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>*>        \
          boundary_correction_spacetime_metric,                                \
      gsl::not_null<tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>*>        \
          boundary_correction_pi,                                              \
      gsl::not_null<tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>*>       \
          boundary_correction_phi,                                             \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_v_spacetime_metric_int,                                   \
      const tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>&                \
          char_speed_v_zero_int,                                               \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_v_plus_int,                                               \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_v_minus_int,                                              \
      const tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>&                \
          char_speed_normal_times_v_plus_int,                                  \
      const tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>&                \
          char_speed_normal_times_v_minus_int,                                 \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_constraint_gamma2_v_spacetime_metric_int,                 \
      const tnsr::a<DTYPE(data), 3, Frame::Inertial>& char_speeds_int,         \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_v_spacetime_metric_ext,                                   \
      const tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>&                \
          char_speed_v_zero_ext,                                               \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_v_plus_ext,                                               \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_v_minus_ext,                                              \
      const tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>&                \
          char_speed_normal_times_v_plus_ext,                                  \
      const tnsr::iaa<DTYPE(data), DIM(data), Frame::Inertial>&                \
          char_speed_normal_times_v_minus_ext,                                 \
      const tnsr::aa<DTYPE(data), DIM(data), Frame::Inertial>&                 \
          char_speed_constraint_gamma2_v_spacetime_metric_ext,                 \
      const tnsr::a<DTYPE(data), 3, Frame::Inertial>& char_speeds_ext);

GENERATE_INSTANTIATIONS(INSTANTIATE_IMPL, (1, 2, 3),
                        SPECTRE_DEVICE_AND_HOST_TYPES((double),
                                                      (double, DataVector)))

#undef INSTANTIATE_IMPL
#undef DTYPE
#undef DIM

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(_, data)                                       \
  template class UpwindPenalty<DIM(data)>;                           \
  template bool operator==(const UpwindPenalty<DIM(data)>& /*lhs*/,  \
                           const UpwindPenalty<DIM(data)>& /*rhs*/); \
  template bool operator!=(const UpwindPenalty<DIM(data)>& /*lhs*/,  \
                           const UpwindPenalty<DIM(data)>& /*rhs*/);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace gh::BoundaryCorrections
