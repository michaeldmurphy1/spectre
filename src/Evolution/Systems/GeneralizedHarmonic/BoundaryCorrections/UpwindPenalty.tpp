// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"

#include <cstddef>
#include <type_traits>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/TempBuffer.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/Kokkos/Unroll.hpp"
#include "Utilities/Math.hpp"
#include "Utilities/TMPL.hpp"

namespace gh::BoundaryCorrections {
template <size_t Dim>
template <typename DataType>
KOKKOS_FUNCTION void UpwindPenalty<Dim>::dg_package_data_impl(
    const gsl::not_null<tnsr::aa<DataType, Dim, Frame::Inertial>*>
        packaged_char_speed_v_spacetime_metric,
    const gsl::not_null<tnsr::iaa<DataType, Dim, Frame::Inertial>*>
        packaged_char_speed_v_zero,
    const gsl::not_null<tnsr::aa<DataType, Dim, Frame::Inertial>*>
        packaged_char_speed_v_plus,
    const gsl::not_null<tnsr::aa<DataType, Dim, Frame::Inertial>*>
        packaged_char_speed_v_minus,
    const gsl::not_null<tnsr::iaa<DataType, Dim, Frame::Inertial>*>
        packaged_char_speed_n_times_v_plus,
    const gsl::not_null<tnsr::iaa<DataType, Dim, Frame::Inertial>*>
        packaged_char_speed_n_times_v_minus,
    const gsl::not_null<tnsr::aa<DataType, Dim, Frame::Inertial>*>
        packaged_char_speed_gamma2_v_spacetime_metric,
    const gsl::not_null<tnsr::a<DataType, 3, Frame::Inertial>*>
        packaged_char_speeds,

    const tnsr::aa<DataType, Dim, Frame::Inertial>& spacetime_metric,
    const tnsr::aa<DataType, Dim, Frame::Inertial>& pi,
    const tnsr::iaa<DataType, Dim, Frame::Inertial>& phi,

    const Scalar<DataType>& constraint_gamma1,
    const Scalar<DataType>& constraint_gamma2, const Scalar<DataType>& lapse,
    const tnsr::I<DataType, Dim, Frame::Inertial>& shift,

    const tnsr::i<DataType, Dim, Frame::Inertial>& normal_covector,
    const tnsr::I<DataType, Dim, Frame::Inertial>& normal_vector,
    const Scalar<DataType>* const normal_dot_mesh_velocity) {
  // Compute the char speeds without the mesh movement, then add the mesh
  // movement. We compute the zero-speed first since it is just the normal
  // dotted into the shift.
  {
    Scalar<DataType> shift_dot_normal{};
    if constexpr (std::is_same_v<DataType, DataVector>) {
      get(shift_dot_normal)
          .set_data_ref(make_not_null(&get<1>(*packaged_char_speeds)));
    }
    dot_product(make_not_null(&shift_dot_normal), shift, normal_covector);
    get(shift_dot_normal) *= -1.0;
    if constexpr (std::is_same_v<DataType, double>) {
      get<1>(*packaged_char_speeds) = get(shift_dot_normal);
    }
    // the metric mode speed is the zero speed times (1 + gamma_1)
    get<0>(*packaged_char_speeds) =
        (1.0 + get(constraint_gamma1)) * get(shift_dot_normal);
    // 2 = plus, 3 = minus
    get<2>(*packaged_char_speeds) = get(lapse) + get(shift_dot_normal);
    get<3>(*packaged_char_speeds) = -get(lapse) + get(shift_dot_normal);
  }

  if (normal_dot_mesh_velocity != nullptr) {
    get<0>(*packaged_char_speeds) -=
        get(*normal_dot_mesh_velocity) * (1. + get(constraint_gamma1));
    get<1>(*packaged_char_speeds) -= get(*normal_dot_mesh_velocity);
    get<2>(*packaged_char_speeds) -= get(*normal_dot_mesh_velocity);
    get<3>(*packaged_char_speeds) -= get(*normal_dot_mesh_velocity);
  }

  SPECTRE_DEVICE_UNROLL
  for (size_t a = 0; a < Dim + 1; ++a) {
    SPECTRE_DEVICE_UNROLL
    for (size_t b = a; b < Dim + 1; ++b) {
      packaged_char_speed_gamma2_v_spacetime_metric->get(a, b) =
          get(constraint_gamma2) * spacetime_metric.get(a, b);
    }
  }

  // Computes the contribution to the boundary correction from one side of the
  // interface.
  //
  // Note: when UpwindPenalty::dg_boundary_terms() is called, an Element passes
  // in its own packaged data to fill the interior fields, and its neighbor's
  // packaged data to fill the exterior fields. This introduces a sign flip for
  // each normal used in computing the exterior fields.
  // Use v_psi allocation as n^i Phi_i
  {
    tnsr::aa<DataType, Dim, Frame::Inertial>& normal_dot_phi =
        *packaged_char_speed_v_spacetime_metric;
    SPECTRE_DEVICE_UNROLL
    for (size_t a = 0; a < Dim + 1; ++a) {
      SPECTRE_DEVICE_UNROLL
      for (size_t b = a; b < Dim + 1; ++b) {
        normal_dot_phi.get(a, b) = get<0>(normal_vector) * phi.get(0, a, b);
        SPECTRE_DEVICE_UNROLL
        for (size_t i = 1; i < Dim; ++i) {
          normal_dot_phi.get(a, b) += normal_vector.get(i) * phi.get(i, a, b);
        }
      }
    }

    SPECTRE_DEVICE_UNROLL
    for (size_t a = 0; a < Dim + 1; ++a) {
      SPECTRE_DEVICE_UNROLL
      for (size_t b = a; b < Dim + 1; ++b) {
        packaged_char_speed_v_plus->get(a, b) =
            get<2>(*packaged_char_speeds) *
            (pi.get(a, b) + normal_dot_phi.get(a, b) -
             packaged_char_speed_gamma2_v_spacetime_metric->get(a, b));
        packaged_char_speed_v_minus->get(a, b) =
            get<3>(*packaged_char_speeds) *
            (pi.get(a, b) - normal_dot_phi.get(a, b) -
             packaged_char_speed_gamma2_v_spacetime_metric->get(a, b));

        SPECTRE_DEVICE_UNROLL
        for (size_t i = 0; i < Dim; ++i) {
          packaged_char_speed_v_zero->get(i, a, b) =
              get<1>(*packaged_char_speeds) *
              (phi.get(i, a, b) -
               normal_covector.get(i) * normal_dot_phi.get(a, b));
        }
      }
    }
  }

  SPECTRE_DEVICE_UNROLL
  for (size_t a = 0; a < Dim + 1; ++a) {
    SPECTRE_DEVICE_UNROLL
    for (size_t b = a; b < Dim + 1; ++b) {
      SPECTRE_DEVICE_UNROLL
      for (size_t d = 0; d < Dim; ++d) {
        packaged_char_speed_n_times_v_plus->get(d, a, b) =
            packaged_char_speed_v_plus->get(a, b) * normal_covector.get(d);
        packaged_char_speed_n_times_v_minus->get(d, a, b) =
            packaged_char_speed_v_minus->get(a, b) * normal_covector.get(d);
      }
      packaged_char_speed_v_spacetime_metric->get(a, b) =
          get<0>(*packaged_char_speeds) * spacetime_metric.get(a, b);
      packaged_char_speed_gamma2_v_spacetime_metric->get(a, b) *=
          get<0>(*packaged_char_speeds);
    }
  }
}

template <size_t Dim>
template <typename DataType>
KOKKOS_FUNCTION void UpwindPenalty<Dim>::dg_boundary_terms_impl(
    const gsl::not_null<tnsr::aa<DataType, Dim, Frame::Inertial>*>
        boundary_correction_spacetime_metric,
    const gsl::not_null<tnsr::aa<DataType, Dim, Frame::Inertial>*>
        boundary_correction_pi,
    const gsl::not_null<tnsr::iaa<DataType, Dim, Frame::Inertial>*>
        boundary_correction_phi,

    const tnsr::aa<DataType, Dim, Frame::Inertial>&
        char_speed_v_spacetime_metric_int,
    const tnsr::iaa<DataType, Dim, Frame::Inertial>& char_speed_v_zero_int,
    const tnsr::aa<DataType, Dim, Frame::Inertial>& char_speed_v_plus_int,
    const tnsr::aa<DataType, Dim, Frame::Inertial>& char_speed_v_minus_int,
    const tnsr::iaa<DataType, Dim, Frame::Inertial>&
        char_speed_normal_times_v_plus_int,
    const tnsr::iaa<DataType, Dim, Frame::Inertial>&
        char_speed_normal_times_v_minus_int,
    const tnsr::aa<DataType, Dim, Frame::Inertial>&
        char_speed_constraint_gamma2_v_spacetime_metric_int,
    const tnsr::a<DataType, 3, Frame::Inertial>& char_speeds_int,

    const tnsr::aa<DataType, Dim, Frame::Inertial>&
        char_speed_v_spacetime_metric_ext,
    const tnsr::iaa<DataType, Dim, Frame::Inertial>& char_speed_v_zero_ext,
    const tnsr::aa<DataType, Dim, Frame::Inertial>& char_speed_v_plus_ext,
    const tnsr::aa<DataType, Dim, Frame::Inertial>& char_speed_v_minus_ext,
    const tnsr::iaa<DataType, Dim, Frame::Inertial>&
        char_speed_normal_times_v_plus_ext,
    const tnsr::iaa<DataType, Dim, Frame::Inertial>&
        char_speed_normal_times_v_minus_ext,
    const tnsr::aa<DataType, Dim, Frame::Inertial>&
        char_speed_constraint_gamma2_v_spacetime_metric_ext,
    const tnsr::a<DataType, 3, Frame::Inertial>& char_speeds_ext) {
  TempBuffer<tmpl::list<
      ::Tags::TempScalar<0, DataType>, ::Tags::TempScalar<1, DataType>,
      ::Tags::TempScalar<2, DataType>, ::Tags::TempScalar<3, DataType>,
      ::Tags::TempScalar<4, DataType>, ::Tags::TempScalar<5, DataType>,
      ::Tags::TempScalar<6, DataType>, ::Tags::TempScalar<7, DataType>>>
      buffer(get_size(char_speeds_int[0]));
  DataType& weighted_lambda_spacetime_metric_int =
      get(get<::Tags::TempScalar<0, DataType>>(buffer));
  weighted_lambda_spacetime_metric_int = step_function(-char_speeds_int[0]);
  DataType& weighted_lambda_spacetime_metric_ext =
      get(get<::Tags::TempScalar<1, DataType>>(buffer));
  weighted_lambda_spacetime_metric_ext = -step_function(char_speeds_ext[0]);

  DataType& weighted_lambda_zero_int =
      get(get<::Tags::TempScalar<2, DataType>>(buffer));
  weighted_lambda_zero_int = step_function(-char_speeds_int[1]);
  DataType& weighted_lambda_zero_ext =
      get(get<::Tags::TempScalar<3, DataType>>(buffer));
  weighted_lambda_zero_ext = -step_function(char_speeds_ext[1]);

  DataType& weighted_lambda_plus_int =
      get(get<::Tags::TempScalar<4, DataType>>(buffer));
  weighted_lambda_plus_int = step_function(-char_speeds_int[2]);
  DataType& weighted_lambda_plus_ext =
      get(get<::Tags::TempScalar<5, DataType>>(buffer));
  weighted_lambda_plus_ext = -step_function(char_speeds_ext[2]);

  DataType& weighted_lambda_minus_int =
      get(get<::Tags::TempScalar<6, DataType>>(buffer));
  weighted_lambda_minus_int = step_function(-char_speeds_int[3]);
  DataType& weighted_lambda_minus_ext =
      get(get<::Tags::TempScalar<7, DataType>>(buffer));
  weighted_lambda_minus_ext = -step_function(char_speeds_ext[3]);

  // D_spacetime_metric = Theta(-lambda_spacetime_metric^{ext})
  // lambda_spacetime_metric^{ext} v_spacetime_metric^{ext}
  //       - Theta(-lambda_spacetime_metric^{int}) lambda_spacetime_metric^{int}
  //       v_spacetime_metric^{int}
  // where the unit normals on both sides point in the same direction, out
  // of the current element. Since lambda_spacetime_metric from the neighbor is
  // computing with the normal vector pointing into the current element in the
  // code, we need to swap the sign of lambda_spacetime_metric^{ext}.
  for (size_t a = 0; a < Dim + 1; ++a) {
    for (size_t b = a; b < Dim + 1; ++b) {
      boundary_correction_spacetime_metric->get(a, b) =
          weighted_lambda_spacetime_metric_ext *
              char_speed_v_spacetime_metric_ext.get(a, b) -
          weighted_lambda_spacetime_metric_int *
              char_speed_v_spacetime_metric_int.get(a, b);

      boundary_correction_pi->get(a, b) =
          0.5 * (weighted_lambda_plus_ext * char_speed_v_plus_ext.get(a, b) +
                 weighted_lambda_minus_ext * char_speed_v_minus_ext.get(a, b)) +
          weighted_lambda_spacetime_metric_ext *
              char_speed_constraint_gamma2_v_spacetime_metric_ext.get(a, b)

          -
          0.5 * (weighted_lambda_plus_int * char_speed_v_plus_int.get(a, b) +
                 weighted_lambda_minus_int * char_speed_v_minus_int.get(a, b)) -
          weighted_lambda_spacetime_metric_int *
              char_speed_constraint_gamma2_v_spacetime_metric_int.get(a, b);

      for (size_t d = 0; d < Dim; ++d) {
        // Overall minus sign on ext because of normal vector is opposite
        // direction.
        boundary_correction_phi->get(d, a, b) =
            -0.5 * (weighted_lambda_minus_ext *
                        char_speed_normal_times_v_minus_ext.get(d, a, b) -
                    weighted_lambda_plus_ext *
                        char_speed_normal_times_v_plus_ext.get(d, a, b)) +
            weighted_lambda_zero_ext * char_speed_v_zero_ext.get(d, a, b)

            - 0.5 * (weighted_lambda_plus_int *
                         char_speed_normal_times_v_plus_int.get(d, a, b) -
                     weighted_lambda_minus_int *
                         char_speed_normal_times_v_minus_int.get(d, a, b)) -
            weighted_lambda_zero_int * char_speed_v_zero_int.get(d, a, b);
      }
    }
  }
}
}  // namespace gh::BoundaryCorrections
