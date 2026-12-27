// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "ParallelAlgorithms/ApparentHorizonFinder/ComputeVarsToInterpolateToTarget.hpp"

#include <algorithm>
#include <type_traits>

#include "DataStructures/LinkedMessageId.hpp"
#include "DataStructures/TaggedContainers.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/TempBuffer.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/EagerMath/FrameTransform.hpp"
#include "DataStructures/Tensor/IndexType.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/Composition.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/ElementToBlockLogicalMap.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/HorizonAliases.hpp"
#include "ParallelAlgorithms/ApparentHorizonFinder/Storage.hpp"
#include "PointwiseFunctions/GeneralRelativity/Christoffel.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/Christoffel.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ExtrinsicCurvature.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/Ricci.hpp"
#include "PointwiseFunctions/GeneralRelativity/Lapse.hpp"
#include "PointwiseFunctions/GeneralRelativity/Shift.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeNormalVector.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace ah {
void inertial_vars_to_interpolate_to_target(
    const gsl::not_null<
        Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>*>
        inertial_vars,
    const tnsr::aa<DataVector, 3>& spacetime_metric,
    const tnsr::aa<DataVector, 3>& pi, const tnsr::iaa<DataVector, 3>& phi,
    const tnsr::ijaa<DataVector, 3>& deriv_phi) {
  // This will only change the size if it isn't already the correct size
  inertial_vars->initialize(get<0, 0>(spacetime_metric).size());

  using inertial_shift_tag = ::Tags::TempI<1, 3, Frame::Inertial, DataVector>;
  using inertial_spacetime_normal_vector_tag =
      ::Tags::TempA<2, 3, Frame::Inertial, DataVector>;
  using lapse_tag = gr::Tags::Lapse<DataVector>;
  TempBuffer<tmpl::list<lapse_tag, inertial_shift_tag,
                        inertial_spacetime_normal_vector_tag>>
      buffer{get<0, 0>(spacetime_metric).size()};

  auto& lapse = get<lapse_tag>(buffer);
  auto& inertial_shift = get<inertial_shift_tag>(buffer);
  auto& inertial_spacetime_normal_vector =
      get<inertial_spacetime_normal_vector_tag>(buffer);
  auto& inertial_metric =
      get<gr::Tags::SpatialMetric<DataVector, 3>>(*inertial_vars);
  auto& inertial_inv_metric =
      get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(*inertial_vars);
  auto& inertial_ex_curvature =
      get<gr::Tags::ExtrinsicCurvature<DataVector, 3>>(*inertial_vars);
  auto& inertial_spatial_ricci =
      get<gr::Tags::SpatialRicci<DataVector, 3>>(*inertial_vars);

  gr::spatial_metric(make_not_null(&inertial_metric), spacetime_metric);
  // put determinant of 3-metric temporarily into lapse to save memory.
  determinant_and_inverse(make_not_null(&lapse),
                          make_not_null(&inertial_inv_metric), inertial_metric);

  // Compute inertial extrinsic curvature
  gr::shift(make_not_null(&inertial_shift), spacetime_metric,
            inertial_inv_metric);
  gr::lapse(make_not_null(&lapse), inertial_shift, spacetime_metric);
  gr::spacetime_normal_vector(make_not_null(&inertial_spacetime_normal_vector),
                              lapse, inertial_shift);
  gh::extrinsic_curvature(make_not_null(&inertial_ex_curvature),
                          inertial_spacetime_normal_vector, pi, phi);

  // Compute inertial spatial ricci
  gh::spatial_ricci_tensor(make_not_null(&inertial_spatial_ricci), phi,
                           deriv_phi, inertial_inv_metric);

  // Compute inertial spatial christoffel symbols
  gh::christoffel_second_kind(
      make_not_null(&get<gr::Tags::SpatialChristoffelSecondKind<DataVector, 3>>(
          *inertial_vars)),
      phi, inertial_inv_metric);
}

namespace {
// The variables in the frame `Fr` from those in the inertial frame. The
// jacobians can be omitted if the frame is truly the inertial one since they
// won't be needed.
template <typename Fr>
void transform_vars_to_interpolate_to_target(
    const gsl::not_null<Variables<ah::vars_to_interpolate_to_target<3, Fr>>*>
        target_vars,
    const Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>&
        inertial_vars,
    const Mesh<3>& mesh,
    const Jacobian<DataVector, 3, Fr, Frame::Inertial>& jac_frame_to_inertial,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical, Fr>&
        invjac_logical_to_frame) {
  // Frame tags
  using metric_tag = gr::Tags::SpatialMetric<DataVector, 3, Fr>;
  using inv_metric_tag = gr::Tags::InverseSpatialMetric<DataVector, 3, Fr>;
  using det_tag = gr::Tags::Lapse<DataVector>;
  using phi_tag = ::Tags::Tempijj<7, 3, Fr, DataVector>;
  using ex_curvature_tag = gr::Tags::ExtrinsicCurvature<DataVector, 3, Fr>;
  using spatial_christoffel_tag =
      gr::Tags::SpatialChristoffelSecondKind<DataVector, 3, Fr>;
  using spatial_ricci_tag = gr::Tags::SpatialRicci<DataVector, 3, Fr>;

  TempBuffer<tmpl::list<det_tag, phi_tag>> buffer{
      inertial_vars.number_of_grid_points()};

  auto& frame_metric = get<metric_tag>(*target_vars);
  transform::to_different_frame(
      make_not_null(&frame_metric),
      get<gr::Tags::SpatialMetric<DataVector, 3>>(inertial_vars),
      jac_frame_to_inertial);

  // Invert transformed 3-metric and put determinant of 3-metric temporarily
  // into the buffer
  auto& frame_inv_metric = get<inv_metric_tag>(*target_vars);
  determinant_and_inverse(make_not_null(&get<det_tag>(buffer)),
                          make_not_null(&frame_inv_metric), frame_metric);

  // Transform extrinsic curvature
  auto& frame_extrinsic_curvature = get<ex_curvature_tag>(*target_vars);
  transform::to_different_frame(
      make_not_null(&frame_extrinsic_curvature),
      get<gr::Tags::ExtrinsicCurvature<DataVector, 3>>(inertial_vars),
      jac_frame_to_inertial);

  // Differentiate 3-metric to compute spatial christoffel
  auto& frame_phi = get<phi_tag>(buffer);
  auto& frame_christoffel_second_kind =
      get<spatial_christoffel_tag>(*target_vars);
  partial_derivative(make_not_null(&frame_phi), frame_metric, mesh,
                     invjac_logical_to_frame);
  gr::christoffel_second_kind(make_not_null(&frame_christoffel_second_kind),
                              frame_phi, frame_inv_metric);

  // Transform spatial ricci
  auto& frame_spatial_ricci = get<spatial_ricci_tag>(*target_vars);
  transform::to_different_frame(
      make_not_null(&frame_spatial_ricci),
      get<gr::Tags::SpatialRicci<DataVector, 3>>(inertial_vars),
      jac_frame_to_inertial);
}

// The variables in the frame `Fr` where all frames are the same as the
// inertial one: their components are those of the inertial variables
template <typename Fr>
void copy_vars_to_interpolate_to_target(
    const gsl::not_null<Variables<ah::vars_to_interpolate_to_target<3, Fr>>*>
        target_vars,
    const Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>&
        inertial_vars) {
  std::copy_n(inertial_vars.data(), inertial_vars.size(), target_vars->data());
}
}  // namespace

template <typename Fr>
void compute_vars_to_interpolate_to_target(
    const gsl::not_null<Variables<ah::vars_to_interpolate_to_target<3, Fr>>*>
        target_vars,
    const Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>&
        inertial_vars,
    const LinkedMessageId<double>& time, const Domain<3>& domain,
    const Mesh<3>& mesh, const ElementId<3>& element_id,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  // This will only change the size if it isn't already the correct size
  target_vars->initialize(inertial_vars.number_of_grid_points());

  const auto& block = domain.blocks()[element_id.block_id()];
  if (block.is_time_dependent()) {
    ASSERT(not functions_of_time.empty(),
           "Functions of time are not passed to "
           "compute_vars_to_interpolate_to_target but the block is "
           "time-dependent.");
    if constexpr (std::is_same_v<Fr, ::Frame::Grid>) {
      const ElementMap<3, Fr> map_logical_to_grid{
          element_id, block.moving_mesh_logical_to_grid_map().get_clone()};
      const auto logical_coords = logical_coordinates(mesh);
      const auto jac_grid_to_inertial =
          block.moving_mesh_grid_to_inertial_map().jacobian(
              map_logical_to_grid(logical_coords), time.id, functions_of_time);
      const auto invjac_logical_to_grid =
          map_logical_to_grid.inv_jacobian(logical_coords);

      transform_vars_to_interpolate_to_target(target_vars, inertial_vars, mesh,
                                              jac_grid_to_inertial,
                                              invjac_logical_to_grid);
    } else if constexpr (std::is_same_v<Fr, ::Frame::Distorted>) {
      ASSERT(block.has_distorted_frame(),
             "Block doesn't have a distorted frame but this horizon is in the "
             "distorted frame.");
      const domain::CoordinateMaps::Composition
          element_logical_to_distorted_map{
              domain::element_to_block_logical_map(element_id),
              block.moving_mesh_logical_to_grid_map().get_clone(),
              block.moving_mesh_grid_to_distorted_map().get_clone()};
      const auto logical_coords = logical_coordinates(mesh);
      const auto jac_distorted_to_inertial =
          block.moving_mesh_distorted_to_inertial_map().jacobian(
              element_logical_to_distorted_map(logical_coords, time.id,
                                               functions_of_time),
              time.id, functions_of_time);
      const auto invjac_logical_to_distorted =
          element_logical_to_distorted_map.inv_jacobian(logical_coords, time.id,
                                                        functions_of_time);

      transform_vars_to_interpolate_to_target(target_vars, inertial_vars, mesh,
                                              jac_distorted_to_inertial,
                                              invjac_logical_to_distorted);
    } else {
      copy_vars_to_interpolate_to_target(target_vars, inertial_vars);
    }
  } else {
    // No frame transformations needed, since the maps are time-independent
    // and therefore all the frames are the same.
    copy_vars_to_interpolate_to_target(target_vars, inertial_vars);
  }
}

template <typename Fr>
void compute_vars_to_interpolate_to_target(
    const gsl::not_null<Variables<ah::vars_to_interpolate_to_target<3, Fr>>*>
        target_vars,
    const tnsr::aa<DataVector, 3>& spacetime_metric,
    const tnsr::aa<DataVector, 3>& pi, const tnsr::iaa<DataVector, 3>& phi,
    const tnsr::ijaa<DataVector, 3>& deriv_phi,
    const LinkedMessageId<double>& time, const Domain<3>& domain,
    const Mesh<3>& mesh, const ElementId<3>& element_id,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  Variables<ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>
      inertial_vars{};
  inertial_vars_to_interpolate_to_target(make_not_null(&inertial_vars),
                                         spacetime_metric, pi, phi, deriv_phi);
  compute_vars_to_interpolate_to_target(target_vars, inertial_vars, time,
                                        domain, mesh, element_id,
                                        functions_of_time);
}

#define FRAME(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATE(_, data)                                                  \
  template void compute_vars_to_interpolate_to_target(                        \
      const gsl::not_null<                                                    \
          Variables<ah::vars_to_interpolate_to_target<3, FRAME(data)>>*>      \
          target_vars,                                                        \
      const tnsr::aa<DataVector, 3>& spacetime_metric,                        \
      const tnsr::aa<DataVector, 3>& pi, const tnsr::iaa<DataVector, 3>& phi, \
      const tnsr::ijaa<DataVector, 3>& deriv_phi,                             \
      const LinkedMessageId<double>& time, const Domain<3>& domain,           \
      const Mesh<3>& mesh, const ElementId<3>& element_id,                    \
      const domain::FunctionsOfTimeMap& functions_of_time);                   \
  template void compute_vars_to_interpolate_to_target(                        \
      const gsl::not_null<                                                    \
          Variables<ah::vars_to_interpolate_to_target<3, FRAME(data)>>*>      \
          target_vars,                                                        \
      const Variables<                                                        \
          ah::vars_to_interpolate_to_target<3, ::Frame::Inertial>>&           \
          inertial_vars,                                                      \
      const LinkedMessageId<double>& time, const Domain<3>& domain,           \
      const Mesh<3>& mesh, const ElementId<3>& element_id,                    \
      const domain::FunctionsOfTimeMap& functions_of_time);

GENERATE_INSTANTIATIONS(INSTANTIATE,
                        (Frame::Inertial, Frame::Distorted, Frame::Grid))

#undef INSTANTIATE
#undef FRAME
}  // namespace ah
