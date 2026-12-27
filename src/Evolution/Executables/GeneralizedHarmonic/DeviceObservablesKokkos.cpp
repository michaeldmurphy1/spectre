// Distributed under the MIT License.
// See LICENSE.txt for details.

// The evaluation of the observable tensors of patches on the device (see
// `evolution::patches::device_compute`), instantiated for the events of
// `EvolveGhNoBlackHolePatches`, or `EvolveGhSingleBlackHolePatches` (with
// `SINGLE_BLACK_HOLE`) or `EvolveGhBinaryBlackHolePatches` (with
// `BINARY_BLACK_HOLE`), and of the data of horizon finds on the device for the
// latter two. It is in its own file so that the kernels of all
// observable tensors don't add to the compilation of the executable's main
// file.

#if defined(SINGLE_BLACK_HOLE) and SINGLE_BLACK_HOLE
#include "Evolution/Executables/GeneralizedHarmonic/EvolveGhSingleBlackHolePatches.hpp"
#elif defined(BINARY_BLACK_HOLE) and BINARY_BLACK_HOLE
#include "Evolution/Executables/GeneralizedHarmonic/EvolveGhBinaryBlackHolePatches.hpp"
#else
#include "Evolution/Executables/GeneralizedHarmonic/EvolveGhNoBlackHolePatches.hpp"
#endif
#include "Evolution/Patches/DeviceComputeTagsKokkos.tpp"
#include "Evolution/Patches/DeviceHorizonVariablesKokkos.tpp"

#include <string>
#include <vector>

#include "DataStructures/Tensor/EagerMath/Norms.hpp"

// The definitions of the functions of the compute tags, so that the kernels
// inline them
#include "Evolution/Systems/GeneralizedHarmonic/Constraints.tpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/Christoffel.tpp"
#include "PointwiseFunctions/GeneralRelativity/InverseSpacetimeMetric.tpp"
#include "PointwiseFunctions/GeneralRelativity/Lapse.tpp"
#include "PointwiseFunctions/GeneralRelativity/Shift.tpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeNormalOneForm.tpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeNormalVector.tpp"

// The kernels call these large and rarely observed constraints instead of
// inlining them (see DeviceObservablesKokkos.cpp of GhValenciaDivClean)
extern template void gh::two_index_constraint(
    gsl::not_null<tnsr::ia<double, 3, Frame::Inertial>*> constraint,
    const tnsr::ab<double, 3, Frame::Inertial>& spacetime_d_gauge_function,
    const tnsr::a<double, 3, Frame::Inertial>& spacetime_normal_one_form,
    const tnsr::A<double, 3, Frame::Inertial>& spacetime_normal_vector,
    const tnsr::II<double, 3, Frame::Inertial>& inverse_spatial_metric,
    const tnsr::AA<double, 3, Frame::Inertial>& inverse_spacetime_metric,
    const tnsr::aa<double, 3, Frame::Inertial>& pi,
    const tnsr::iaa<double, 3, Frame::Inertial>& phi,
    const tnsr::iaa<double, 3, Frame::Inertial>& d_pi,
    const tnsr::ijaa<double, 3, Frame::Inertial>& d_phi,
    const Scalar<double>& gamma2,
    const tnsr::iaa<double, 3, Frame::Inertial>& three_index_constraint);
extern template void gh::f_constraint(
    gsl::not_null<tnsr::a<double, 3, Frame::Inertial>*> constraint,
    const tnsr::a<double, 3, Frame::Inertial>& gauge_function,
    const tnsr::ab<double, 3, Frame::Inertial>& spacetime_d_gauge_function,
    const tnsr::a<double, 3, Frame::Inertial>& spacetime_normal_one_form,
    const tnsr::A<double, 3, Frame::Inertial>& spacetime_normal_vector,
    const tnsr::II<double, 3, Frame::Inertial>& inverse_spatial_metric,
    const tnsr::AA<double, 3, Frame::Inertial>& inverse_spacetime_metric,
    const tnsr::aa<double, 3, Frame::Inertial>& pi,
    const tnsr::iaa<double, 3, Frame::Inertial>& phi,
    const tnsr::iaa<double, 3, Frame::Inertial>& d_pi,
    const tnsr::ijaa<double, 3, Frame::Inertial>& d_phi,
    const Scalar<double>& gamma2,
    const tnsr::iaa<double, 3, Frame::Inertial>& three_index_constraint);
extern template void gh::constraint_energy(
    gsl::not_null<Scalar<double>*> energy,
    const tnsr::a<double, 3, Frame::Inertial>& gauge_constraint,
    const tnsr::a<double, 3, Frame::Inertial>& f_constraint,
    const tnsr::ia<double, 3, Frame::Inertial>& two_index_constraint,
    const tnsr::iaa<double, 3, Frame::Inertial>& three_index_constraint,
    const tnsr::iaa<double, 3, Frame::Inertial>& four_index_constraint,
    const tnsr::II<double, 3, Frame::Inertial>& inverse_spatial_metric,
    const Scalar<double>& spatial_metric_determinant,
    double gauge_constraint_multiplier, double two_index_constraint_multiplier,
    double three_index_constraint_multiplier,
    double four_index_constraint_multiplier);

namespace {
using metavariables = EvolutionMetavarsWithPatches;
using sources =
    typename metavariables::patch_tag::type::device_observable_sources;
}  // namespace

template evolution::patches::device_compute::DeviceNormStatistics
evolution::patches::device_compute::device_norm_statistics<metavariables,
                                                           sources>(
    const Kokkos::DefaultExecutionSpace& exec, const sources& sources,
    const std::vector<std::string>& tensor_names, size_t elements_per_chunk);
template evolution::patches::device_compute::DeviceTensors
evolution::patches::device_compute::device_tensors<metavariables, sources>(
    const Kokkos::DefaultExecutionSpace& exec, const sources& sources,
    const std::vector<std::string>& tensor_names, size_t elements_per_chunk);
#if (defined(SINGLE_BLACK_HOLE) and SINGLE_BLACK_HOLE) or \
    (defined(BINARY_BLACK_HOLE) and BINARY_BLACK_HOLE)
template std::vector<evolution::patches::device_compute::horizon_variables>
evolution::patches::device_compute::device_horizon_variables<metavariables,
                                                             sources>(
    const Kokkos::DefaultExecutionSpace& exec, const sources& sources,
    const std::vector<size_t>& slots, size_t elements_per_chunk);
#endif
