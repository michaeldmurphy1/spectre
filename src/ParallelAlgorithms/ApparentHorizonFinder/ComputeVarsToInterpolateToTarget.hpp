// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "DataStructures/LinkedMessageId.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Domain.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/HorizonAliases.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/Storage.hpp"
#include "Utilities/Gsl.hpp"

namespace ah {
/*!
 * \brief The `ah::vars_to_interpolate_to_target` in the inertial frame from
 * the `ah::source_vars`.
 *
 * \details The spatial metric and its inverse, the extrinsic curvature, the
 * spatial Ricci tensor (from \f$\Phi\f$ and its derivative) and the spatial
 * Christoffel symbols (from \f$\Phi\f$). These are the inertial quantities
 * of `compute_vars_to_interpolate_to_target`, e.g. for computing them
 * elsewhere (on a device) and transforming them to the frame of a horizon
 * with the overload that takes them.
 */
void inertial_vars_to_interpolate_to_target(
    gsl::not_null<
        Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>*>
        inertial_vars,
    const tnsr::aa<DataVector, 3>& spacetime_metric,
    const tnsr::aa<DataVector, 3>& pi, const tnsr::iaa<DataVector, 3>& phi,
    const tnsr::ijaa<DataVector, 3>& deriv_phi);

/*!
 * \brief Compute the `ah::vars_to_interpolate_to_target` in the frame `Fr`
 * for a given \p element_id from those in the inertial frame (see
 * `inertial_vars_to_interpolate_to_target`).
 *
 * \details In the grid or distorted frame of a time-dependent block, the
 * metric, extrinsic curvature and Ricci tensor are transformed with the
 * Jacobian of the maps at the \p time, and the Christoffel symbols are
 * computed from the derivative of the transformed metric. Otherwise all frames
 * are the inertial one.
 */
template <typename Fr>
void compute_vars_to_interpolate_to_target(
    gsl::not_null<Variables<ah::vars_to_interpolate_to_target<3, Fr>>*>
        target_vars,
    const Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>&
        inertial_vars,
    const LinkedMessageId<double>& time, const Domain<3>& domain,
    const Mesh<3>& mesh, const ElementId<3>& element_id,
    const domain::FunctionsOfTimeMap& functions_of_time);

/*!
 * \brief Compute the `ah::vars_to_interpolate_to_target` for a given
 * \p element_id from the `ah::source_vars` in that element.
 */
template <typename Fr>
void compute_vars_to_interpolate_to_target(
    gsl::not_null<Variables<ah::vars_to_interpolate_to_target<3, Fr>>*>
        target_vars,
    const tnsr::aa<DataVector, 3>& spacetime_metric,
    const tnsr::aa<DataVector, 3>& pi, const tnsr::iaa<DataVector, 3>& phi,
    const tnsr::ijaa<DataVector, 3>& deriv_phi,
    const LinkedMessageId<double>& time, const Domain<3>& domain,
    const Mesh<3>& mesh, const ElementId<3>& element_id,
    const domain::FunctionsOfTimeMap& functions_of_time);
}  // namespace ah
