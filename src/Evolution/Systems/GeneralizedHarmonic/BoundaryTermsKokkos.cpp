// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/BoundaryTermsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cmath>
#include <cstddef>
#include <optional>
#include <tuple>
#include <utility>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/PointwiseOnFacesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.tpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Math.hpp"
#include "Utilities/TMPL.hpp"

namespace gh {
namespace {
constexpr size_t dim = 3;
using UpwindPenalty = BoundaryCorrections::UpwindPenalty<dim>;
using evolution::dg::dg_patch::pointwise::at_index;
using evolution::dg::dg_patch::pointwise::FaceToVolume;
using evolution::dg::dg_patch::pointwise::patch_views;
using evolution::dg::dg_patch::pointwise::policy;
using evolution::dg::dg_patch::pointwise::write_at;
}  // namespace

void package_data_on_faces_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<packaged_data_tags>*> packaged_data,
    const gsl::not_null<PatchVariables<face_normal_tags>*> normals,
    const evolution::dg::dg_patch::PatchMeshes& meshes,
    const Direction<3>& direction,
    const PatchVariables<evolved_tags_on_device>& evolved_variables_of_all,
    const VolumeTermsOnDevice& volume_terms,
    const VolumeTermsOnDevice::InverseJacobianView& inverse_jacobian,
    const std::optional<
        VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>>&
        mesh_velocity) {
  const size_t number_of_elements = meshes.number_of_elements();
  const size_t number_of_face_points =
      number_of_elements == 0 ? 0 : meshes.face_points(direction.dimension());
  ASSERT(packaged_data->number_of_grid_points() == number_of_face_points and
             packaged_data->number_of_elements() == number_of_elements and
             normals->number_of_grid_points() == number_of_face_points and
             normals->number_of_elements() == number_of_elements,
         "The packaged data ("
             << packaged_data->number_of_grid_points() << " points, "
             << packaged_data->number_of_elements()
             << " elements) and normals (" << normals->number_of_grid_points()
             << " points, " << normals->number_of_elements()
             << " elements) don't fit the faces of " << number_of_elements
             << " elements with " << number_of_face_points << " points");
  // Lifting needs the same quadratures, so check them here too
  for (size_t m = 0; m < meshes.number_of_meshes(); ++m) {
    (void)dg::lift_flux_factor(meshes.mesh(m), direction);
  }
  const FaceToVolume face_to_volume{meshes, direction};
  const size_t dimension = direction.dimension();
  const bool upper = direction.side() == Side::Upper;
  // The volume data (with several meshes as one grid point per element, as
  // `gh_cache()` of the `volume_terms`)
  const auto evolved_variables =
      meshes.points_as_elements(evolved_variables_of_all);
  const auto gammas = meshes.points_as_elements(volume_terms.gammas());
  const auto inverse_jacobian_at_points =
      meshes.points_as_elements(inverse_jacobian);

  // The volume data
  const auto spacetime_metric =
      get<::Tags::PatchView<gr::Tags::SpacetimeMetric<DataVector, dim>>>(
          evolved_variables);
  const auto pi =
      get<::Tags::PatchView<gh::Tags::Pi<DataVector, dim>>>(evolved_variables);
  const auto phi =
      get<::Tags::PatchView<gh::Tags::Phi<DataVector, dim>>>(evolved_variables);
  const auto gamma1 =
      get<::Tags::PatchView<gh::Tags::ConstraintGamma1>>(gammas);
  const auto gamma2 =
      get<::Tags::PatchView<gh::Tags::ConstraintGamma2>>(gammas);
  const auto& gh_cache = volume_terms.gh_cache();
  const auto lapse =
      get<::Tags::PatchView<gr::Tags::Lapse<DataVector>>>(gh_cache);
  const auto shift =
      get<::Tags::PatchView<gr::Tags::Shift<DataVector, dim>>>(gh_cache);
  const auto inverse_spatial_metric =
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, dim>>>(
          gh_cache);
  // The components of the inverse Jacobian, at `logical * 3 + spatial`
  Kokkos::Array<size_t, 9> inverse_jacobian_components{};
  for (size_t logical = 0; logical < dim; ++logical) {
    for (size_t j = 0; j < dim; ++j) {
      inverse_jacobian_components[logical * dim + j] =
          InverseJacobian<DataVector, dim, Frame::ElementLogical,
                          Frame::Inertial>::get_storage_index(logical, j);
    }
  }
  const bool moving = mesh_velocity.has_value();
  // Not read if the mesh doesn't move
  const auto velocity_of_mesh =
      moving ? *mesh_velocity
             : VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>{};
  const auto magnitude_of_normal = get(
      get<::Tags::PatchView<evolution::dg::Tags::MagnitudeOfNormal>>(*normals));
  const auto normal_covector =
      get<::Tags::PatchView<evolution::dg::Tags::NormalCovector<dim>>>(
          *normals);
  const auto packaged_views = patch_views(packaged_data_tags{}, *packaged_data);

  // The normals and the packaged data
  Kokkos::parallel_for(
      "gh::package_data_on_faces_on_device",
      policy(exec, number_of_face_points, number_of_elements),
      KOKKOS_LAMBDA(const size_t f, const size_t e) {
        if (f >= face_to_volume.face_points(e, number_of_face_points)) {
          return;
        }
        const auto [i, ev] = face_to_volume(f, e);
        // As `internal_mortar_data` and
        // `unit_normal_vector_and_covector_and_magnitude_impl`
        tnsr::i<double, dim> covector{};
        for (size_t j = 0; j < dim; ++j) {
          covector.get(j) = inverse_jacobian_at_points(
              i, inverse_jacobian_components[dimension * dim + j], ev);
          if (not upper) {
            covector.get(j) *= -1.0;
          }
        }
        const auto inverse_metric =
            make_at_index(inverse_spatial_metric, i, ev);
        tnsr::I<double, dim> vector{};
        for (size_t j = 0; j < dim; ++j) {
          vector.get(j) = inverse_metric.get(j, 0) * get<0>(covector);
          for (size_t k = 1; k < dim; ++k) {
            vector.get(j) += inverse_metric.get(j, k) * covector.get(k);
          }
        }
        Scalar<double> magnitude{};
        dot_product(make_not_null(&magnitude), vector, covector);
        get(magnitude) = sqrt(get(magnitude));
        const double one_over_magnitude = 1.0 / get(magnitude);
        for (size_t j = 0; j < dim; ++j) {
          covector.get(j) *= one_over_magnitude;
          vector.get(j) *= one_over_magnitude;
        }
        magnitude_of_normal(f, e) = get(magnitude);
        write_at(normal_covector, covector, f, e);
        Scalar<double> normal_dot_mesh_velocity{};
        if (moving) {
          dot_product(make_not_null(&normal_dot_mesh_velocity),
                      make_at_index(velocity_of_mesh, i, ev), covector);
        }

        auto packaged = at_index(packaged_data_tags{}, packaged_views, f, e);
        std::apply(
            [&](auto&... fields) {
              UpwindPenalty::dg_package_data_impl(
                  make_not_null(&fields)...,
                  make_at_index(spacetime_metric, i, ev),
                  make_at_index(pi, i, ev), make_at_index(phi, i, ev),
                  make_at_index(gamma1, i, ev), make_at_index(gamma2, i, ev),
                  make_at_index(lapse, i, ev), make_at_index(shift, i, ev),
                  covector, vector,
                  moving ? &normal_dot_mesh_velocity : nullptr);
            },
            packaged);
        [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
          (write_at(std::get<Is>(packaged_views), std::get<Is>(packaged), f, e),
           ...);
        }(std::make_index_sequence<tmpl::size<packaged_data_tags>::value>{});
      });
}

void boundary_terms_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<evolved_tags_on_device>*>
        boundary_corrections,
    const PatchVariables<packaged_data_tags>& interior_packaged_data,
    const PatchVariables<packaged_data_tags>& exterior_packaged_data,
    const Kokkos::View<const bool*>& elements,
    const Kokkos::View<const size_t*>& points_of_elements) {
  const size_t number_of_points =
      interior_packaged_data.number_of_grid_points();
  const size_t number_of_elements = interior_packaged_data.number_of_elements();
  ASSERT(
      exterior_packaged_data.number_of_grid_points() == number_of_points and
          exterior_packaged_data.number_of_elements() == number_of_elements and
          boundary_corrections->number_of_grid_points() == number_of_points and
          boundary_corrections->number_of_elements() == number_of_elements,
      "The packaged data and the boundary corrections must have the same "
      "number of points and elements");
  const bool all_elements = elements.extent(0) == 0;
  const bool all_points = points_of_elements.extent(0) == 0;
  ASSERT(all_points or points_of_elements.extent(0) == number_of_elements,
         "Got the points of " << points_of_elements.extent(0)
                              << " elements instead of " << number_of_elements);
  const auto gh_interior =
      patch_views(packaged_data_tags{}, interior_packaged_data);
  const auto gh_exterior =
      patch_views(packaged_data_tags{}, exterior_packaged_data);
  const auto gh_corrections =
      patch_views(evolved_tags_on_device{}, *boundary_corrections);
  // As `UpwindPenalty::dg_boundary_terms_impl`, one
  // component at a time from the packaged data in memory, since holding all
  // packaged tensors of both sides at a point takes ~3 KB of local memory per
  // thread
  const auto v_spacetime_metric_int = std::get<0>(gh_interior);
  const auto v_zero_int = std::get<1>(gh_interior);
  const auto v_plus_int = std::get<2>(gh_interior);
  const auto v_minus_int = std::get<3>(gh_interior);
  const auto normal_times_v_plus_int = std::get<4>(gh_interior);
  const auto normal_times_v_minus_int = std::get<5>(gh_interior);
  const auto gamma2_v_spacetime_metric_int = std::get<6>(gh_interior);
  const auto char_speeds_int = std::get<7>(gh_interior);
  const auto v_spacetime_metric_ext = std::get<0>(gh_exterior);
  const auto v_zero_ext = std::get<1>(gh_exterior);
  const auto v_plus_ext = std::get<2>(gh_exterior);
  const auto v_minus_ext = std::get<3>(gh_exterior);
  const auto normal_times_v_plus_ext = std::get<4>(gh_exterior);
  const auto normal_times_v_minus_ext = std::get<5>(gh_exterior);
  const auto gamma2_v_spacetime_metric_ext = std::get<6>(gh_exterior);
  const auto char_speeds_ext = std::get<7>(gh_exterior);
  const auto spacetime_metric_correction = std::get<0>(gh_corrections);
  const auto pi_correction = std::get<1>(gh_corrections);
  const auto phi_correction = std::get<2>(gh_corrections);
  Kokkos::parallel_for(
      "gh::boundary_terms_on_device",
      policy(exec, number_of_points, number_of_elements),
      KOKKOS_LAMBDA(const size_t f, const size_t e) {
        if ((not all_elements and not elements(e)) or
            (not all_points and f >= points_of_elements(e))) {
          return;
        }
        const double weight_spacetime_metric_int =
            step_function(-char_speeds_int[0](f, e));
        const double weight_spacetime_metric_ext =
            -step_function(char_speeds_ext[0](f, e));
        const double weight_zero_int = step_function(-char_speeds_int[1](f, e));
        const double weight_zero_ext = -step_function(char_speeds_ext[1](f, e));
        const double weight_plus_int = step_function(-char_speeds_int[2](f, e));
        const double weight_plus_ext = -step_function(char_speeds_ext[2](f, e));
        const double weight_minus_int =
            step_function(-char_speeds_int[3](f, e));
        const double weight_minus_ext =
            -step_function(char_speeds_ext[3](f, e));
        // The components of the symmetric pairs (a, b) ...
        [&]<size_t... Ss>(std::index_sequence<Ss...> /*meta*/) {
          (
              [&]<size_t S>(std::integral_constant<size_t, S> /*meta*/) {
                spacetime_metric_correction[S](f, e) =
                    weight_spacetime_metric_ext *
                        v_spacetime_metric_ext[S](f, e) -
                    weight_spacetime_metric_int *
                        v_spacetime_metric_int[S](f, e);
                pi_correction[S](f, e) =
                    0.5 * (weight_plus_ext * v_plus_ext[S](f, e) +
                           weight_minus_ext * v_minus_ext[S](f, e)) +
                    weight_spacetime_metric_ext *
                        gamma2_v_spacetime_metric_ext[S](f, e) -
                    0.5 * (weight_plus_int * v_plus_int[S](f, e) +
                           weight_minus_int * v_minus_int[S](f, e)) -
                    weight_spacetime_metric_int *
                        gamma2_v_spacetime_metric_int[S](f, e);
              }(std::integral_constant<size_t, Ss>{}),
              ...);
        }(std::make_index_sequence<
            tnsr::aa<double, dim, Frame::Inertial>::size()>{});
        // ... and of the triples (d, a, b)
        [&]<size_t... Ss>(std::index_sequence<Ss...> /*meta*/) {
          (
              [&]<size_t S>(std::integral_constant<size_t, S> /*meta*/) {
                phi_correction[S](f, e) =
                    -0.5 *
                        (weight_minus_ext * normal_times_v_minus_ext[S](f, e) -
                         weight_plus_ext * normal_times_v_plus_ext[S](f, e)) +
                    weight_zero_ext * v_zero_ext[S](f, e) -
                    0.5 *
                        (weight_plus_int * normal_times_v_plus_int[S](f, e) -
                         weight_minus_int * normal_times_v_minus_int[S](f, e)) -
                    weight_zero_int * v_zero_int[S](f, e);
              }(std::integral_constant<size_t, Ss>{}),
              ...);
        }(std::make_index_sequence<
            tnsr::iaa<double, dim, Frame::Inertial>::size()>{});
      });
}
}  // namespace gh
#endif  // SPECTRE_KOKKOS
