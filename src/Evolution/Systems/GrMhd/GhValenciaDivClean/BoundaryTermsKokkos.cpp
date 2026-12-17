// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryTermsKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cmath>
#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "DataStructures/Index.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.tpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/AtFixedDensity.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/VisitDeviceView.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/Math.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean {
namespace {
constexpr size_t dim = 3;
using UpwindPenalty = gh::BoundaryCorrections::UpwindPenalty<dim>;
using Hll = ValenciaDivClean::BoundaryCorrections::Hll;
using gh_packaged_data_tags = typename UpwindPenalty::dg_package_field_tags;
using hll_packaged_data_tags = typename Hll::dg_package_field_tags;
static_assert(
    std::is_same_v<packaged_data_tags,
                   tmpl::append<gh_packaged_data_tags, hll_packaged_data_tags>>,
    "The GH packaged data must come first");

template <typename Tag>
using Batch = typename ::Tags::PatchView<Tag>::type;

Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<2>> policy(
    const Kokkos::DefaultExecutionSpace& exec, const size_t number_of_points,
    const size_t number_of_elements) {
  return {exec, {0, 0}, {number_of_points, number_of_elements}};
}

// Write the `value` at a grid point of a batch of tensors
template <typename BatchTensor, typename ValueTensor>
KOKKOS_FORCEINLINE_FUNCTION void write_at(const BatchTensor& batch,
                                          const ValueTensor& value,
                                          const size_t i, const size_t e) {
  for (size_t c = 0; c < ValueTensor::size(); ++c) {
    batch[c](i, e) = value[c];
  }
}

// The batch views of the `Tags` of the `batch`, in a tuple
template <typename... Tags, typename Batched>
auto patch_views(tmpl::list<Tags...> /*meta*/, const Batched& batch) {
  return std::tuple{get<::Tags::PatchView<Tags>>(batch)...};
}

// The tensors at a grid point of the batch views of the `Tags`, in a tuple
template <typename... Tags, typename Views>
KOKKOS_FUNCTION auto at_index(tmpl::list<Tags...> /*meta*/, const Views& views,
                              const size_t i, const size_t e) {
  return [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
    return std::tuple{make_at_index(std::get<Is>(views), i, e)...};
  }(std::make_index_sequence<sizeof...(Tags)>{});
}

// The equation of state of `Hll::dg_package_data_impl`, which only computes
// the sound speed squared (if the hydro speeds are used), as in the FD
// packaged data on the device
template <typename DeviceView>
struct HllEquationOfState {
  const DeviceView* equation_of_state;

  KOKKOS_FUNCTION Scalar<double>
  sound_speed_squared_from_density_and_temperature(
      const Scalar<double>& rest_mass_density,
      const Scalar<double>& temperature,
      const Scalar<double>& electron_fraction) const {
    return EquationsOfState::at_fixed_density(*equation_of_state,
                                              get(rest_mass_density))
        .sound_speed_squared_from_density_and_temperature(
            rest_mass_density, temperature, electron_fraction);
  }
};

// Where the volume data of the face point `f` of element `e` (in the
// direction's `dimension`, on the `upper` side) is: the volume grid point and
// element in the batches of the volume data. With one mesh (`extents`) those
// of the element; with several meshes (`element_extents` and `offsets` of the
// elements, see `evolution::dg::dg_patch::PatchMeshes`) the batches are of all
// grid points as one grid point per element, and the faces are padded.
struct FaceToVolume {
  Index<dim> extents{};
  size_t dimension = 0;
  bool upper = false;
  Kokkos::View<const Kokkos::Array<size_t, 3>*> element_extents{};
  Kokkos::View<const size_t*> offsets{};

  FaceToVolume(const evolution::dg::dg_patch::PatchMeshes& meshes,
               const Direction<dim>& direction)
      : dimension(direction.dimension()),
        upper(direction.side() == Side::Upper) {
    if (meshes.has_several_meshes()) {
      element_extents = meshes.device_tables().extents;
      offsets = meshes.device_tables().offsets;
    } else {
      extents = meshes.mesh(0).extents();
    }
  }

  KOKKOS_FUNCTION bool several_meshes() const { return offsets.extent(0) > 0; }
  // The points of element `e`'s face, out of the `padded_points`
  KOKKOS_FUNCTION size_t face_points(const size_t e,
                                     const size_t padded_points) const {
    if (not several_meshes()) {
      return padded_points;
    }
    const Kokkos::Array<size_t, 3>& n = element_extents(e);
    return n[0] * n[1] * n[2] / n[dimension];
  }
  KOKKOS_FUNCTION Kokkos::pair<size_t, size_t> operator()(
      const size_t f, const size_t e) const {
    if (not several_meshes()) {
      return {dg::volume_point_on_face(extents, dimension, upper, f), e};
    }
    return {0, offsets(e) + dg::volume_point_on_face(element_extents(e),
                                                     dimension, upper, f)};
  }
};

// `Hll::use_hydro_speeds` for the face in `direction` of each of the
// `number_of_elements` elements
Kokkos::View<const bool*> use_hydro_speeds_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<Kokkos::View<bool*>*> scratch,
    const FaceToVolume& face_to_volume, const size_t number_of_face_points,
    const size_t number_of_elements,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const Hll& hll) {
  const auto rest_mass_density =
      get(get<::Tags::PatchView<hydro::Tags::RestMassDensity<DataVector>>>(
          primitives));
  const auto& tilde_b =
      get<::Tags::PatchView<ValenciaDivClean::Tags::TildeB<>>>(
          evolved_variables);
  const auto tilde_b_x = get<0>(tilde_b);
  const auto tilde_b_y = get<1>(tilde_b);
  const auto tilde_b_z = get<2>(tilde_b);
  const double magnetic_field_cutoff = hll.magnetic_field_magnitude_for_hydro();
  const double density_cutoff = hll.light_speed_density_cutoff();
  if (scratch->extent(0) != number_of_elements) {
    *scratch = Kokkos::View<bool*>{
        Kokkos::view_alloc(exec, "GhValenciaDivClean use hydro speeds"),
        number_of_elements};
  }
  const Kokkos::View<bool*>& result = *scratch;
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  Kokkos::parallel_for(
      "GhValenciaDivClean::use_hydro_speeds_on_device",
      TeamPolicy(exec, static_cast<int>(number_of_elements), Kokkos::AUTO),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const auto e = static_cast<size_t>(team.league_rank());
        const size_t face_points =
            face_to_volume.face_points(e, number_of_face_points);
        double max_magnitude_tilde_b = 0.0;
        double max_rest_mass_density = 0.0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, face_points),
            [&](const size_t f, double& local_max) {
              const auto [i, ev] = face_to_volume(f, e);
              local_max =
                  Kokkos::max(local_max, sqrt(square(tilde_b_x(i, ev)) +
                                              square(tilde_b_y(i, ev)) +
                                              square(tilde_b_z(i, ev))));
            },
            Kokkos::Max<double>(max_magnitude_tilde_b));
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, face_points),
            [&](const size_t f, double& local_max) {
              const auto [i, ev] = face_to_volume(f, e);
              local_max = Kokkos::max(local_max, rest_mass_density(i, ev));
            },
            Kokkos::Max<double>(max_rest_mass_density));
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
          // As `Hll::use_hydro_speeds`
          result(e) = not(max_magnitude_tilde_b > magnetic_field_cutoff) and
                      max_rest_mass_density > density_cutoff;
        });
      });
  return result;
}
// The `Hll` packaged data on the faces (see `package_data_on_faces_on_device`)
// with the equation of state `device_view`, in a function rather than in the
// generic lambda of `EquationsOfState::visit_device_view`, in which nvcc can't
// define device lambdas
template <typename DeviceView, typename Captures>
void hll_package_data_on_device(const Kokkos::DefaultExecutionSpace& exec,
                                const size_t number_of_face_points,
                                const size_t number_of_elements,
                                const DeviceView& device_view,
                                const Captures& captures) {
  using hll_evolved_tags = ValenciaDivClean::subcell::evolved_tags_on_device;
  const auto face_to_volume = std::get<0>(captures);
  const auto moving = std::get<3>(captures);
  const auto normal_covector = std::get<4>(captures);
  const auto velocity_of_mesh = std::get<5>(captures);
  const auto spacetime_metric = std::get<6>(captures);
  const auto spatial_velocity = std::get<7>(captures);
  const auto hll_packaged = std::get<8>(captures);
  const auto tilde_vars = std::get<9>(captures);
  const auto fluxes = std::get<10>(captures);
  const auto lapse = std::get<11>(captures);
  const auto shift = std::get<12>(captures);
  const auto rest_mass_density = std::get<13>(captures);
  const auto electron_fraction = std::get<14>(captures);
  const auto temperature = std::get<15>(captures);
  const auto use_hydro_speeds = std::get<16>(captures);
  const auto light_speed_density_cutoff = std::get<17>(captures);
  Kokkos::parallel_for(
      "GhValenciaDivClean::package_data_on_faces_on_device::grmhd",
      policy(exec, number_of_face_points, number_of_elements),
      KOKKOS_LAMBDA(const size_t f, const size_t e) {
        if (f >= face_to_volume.face_points(e, number_of_face_points)) {
          return;
        }
        const auto [i, ev] = face_to_volume(f, e);
        const auto covector = make_at_index(normal_covector, f, e);
        Scalar<double> normal_dot_mesh_velocity{};
        if (moving) {
          dot_product(make_not_null(&normal_dot_mesh_velocity),
                      make_at_index(velocity_of_mesh, i, ev), covector);
        }
        // The spatial velocity one form, as the GRMHD time derivative
        // computes it with the spatial part of the spacetime metric
        const auto g = make_at_index(spacetime_metric, i, ev);
        const auto velocity = make_at_index(spatial_velocity, i, ev);
        tnsr::i<double, dim> velocity_one_form{};
        for (size_t j = 0; j < dim; ++j) {
          velocity_one_form.get(j) = g.get(j + 1, 1) * get<0>(velocity);
          for (size_t k = 1; k < dim; ++k) {
            velocity_one_form.get(j) += g.get(j + 1, k + 1) * velocity.get(k);
          }
        }
        const HllEquationOfState<DeviceView> hll_equation_of_state{
            &device_view};
        auto packaged = at_index(hll_packaged_data_tags{}, hll_packaged, f, e);
        const auto tilde = at_index(hll_evolved_tags{}, tilde_vars, i, ev);
        const auto flux = at_index(flux_tags_on_device{}, fluxes, i, ev);
        std::apply(
            [&](auto&... fields) {
              std::apply(
                  [&](const auto&... evolved) {
                    std::apply(
                        [&](const auto&... flux_values) {
                          Hll::dg_package_data_impl(
                              make_not_null(&fields)..., evolved...,
                              flux_values..., make_at_index(lapse, i, ev),
                              make_at_index(shift, i, ev), velocity_one_form,
                              make_at_index(rest_mass_density, i, ev),
                              make_at_index(electron_fraction, i, ev),
                              make_at_index(temperature, i, ev), velocity,
                              covector,
                              moving ? &normal_dot_mesh_velocity : nullptr,
                              hll_equation_of_state, use_hydro_speeds(e),
                              light_speed_density_cutoff);
                        },
                        flux);
                  },
                  tilde);
            },
            packaged);
        [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
          (write_at(std::get<Is>(hll_packaged), std::get<Is>(packaged), f, e),
           ...);
        }(std::make_index_sequence<
            tmpl::size<hll_packaged_data_tags>::value>{});
      });
}
}  // namespace

void package_data_on_faces_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<packaged_data_tags>*> packaged_data,
    const gsl::not_null<PatchVariables<face_normal_tags>*> normals,
    const gsl::not_null<Kokkos::View<bool*>*> use_hydro_speeds_scratch,
    const evolution::dg::dg_patch::PatchMeshes& meshes,
    const Direction<3>& direction,
    const PatchVariables<subcell::evolved_tags_on_device>&
        evolved_variables_of_all,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives_of_all,
    const VolumeTermsOnDevice& volume_terms,
    const VolumeTermsOnDevice::InverseJacobianView& inverse_jacobian,
    const std::optional<
        VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>>&
        mesh_velocity,
    const Hll& hll,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state) {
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
  const auto primitives = meshes.points_as_elements(primitives_of_all);
  const auto gammas = meshes.points_as_elements(volume_terms.gammas());
  const auto fluxes_of_volume =
      meshes.points_as_elements(volume_terms.fluxes());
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
  const auto gh_packaged = patch_views(gh_packaged_data_tags{}, *packaged_data);

  // 1. The normals and the GH packaged data
  Kokkos::parallel_for(
      "GhValenciaDivClean::package_data_on_faces_on_device::gh",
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

        auto packaged = at_index(gh_packaged_data_tags{}, gh_packaged, f, e);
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
          (write_at(std::get<Is>(gh_packaged), std::get<Is>(packaged), f, e),
           ...);
        }(std::make_index_sequence<tmpl::size<gh_packaged_data_tags>::value>{});
      });

  // 2. The GRMHD packaged data, with the normals of step 1
  const auto use_hydro_speeds = use_hydro_speeds_on_device(
      exec, use_hydro_speeds_scratch, face_to_volume, number_of_face_points,
      number_of_elements, evolved_variables, primitives, hll);
  const double light_speed_density_cutoff = hll.light_speed_density_cutoff();
  const auto hll_packaged =
      patch_views(hll_packaged_data_tags{}, *packaged_data);
  const auto tilde_vars = patch_views(
      ValenciaDivClean::subcell::evolved_tags_on_device{}, evolved_variables);
  const auto fluxes = patch_views(flux_tags_on_device{}, fluxes_of_volume);
  const auto rest_mass_density =
      get<::Tags::PatchView<hydro::Tags::RestMassDensity<DataVector>>>(
          primitives);
  const auto electron_fraction =
      get<::Tags::PatchView<hydro::Tags::ElectronFraction<DataVector>>>(
          primitives);
  const auto temperature =
      get<::Tags::PatchView<hydro::Tags::Temperature<DataVector>>>(primitives);
  const auto spatial_velocity =
      get<::Tags::PatchView<hydro::Tags::SpatialVelocity<DataVector, dim>>>(
          primitives);
  const auto captures = std::tuple{face_to_volume,
                                   dimension,
                                   upper,
                                   moving,
                                   normal_covector,
                                   velocity_of_mesh,
                                   spacetime_metric,
                                   spatial_velocity,
                                   hll_packaged,
                                   tilde_vars,
                                   fluxes,
                                   lapse,
                                   shift,
                                   rest_mass_density,
                                   electron_fraction,
                                   temperature,
                                   use_hydro_speeds,
                                   light_speed_density_cutoff};
  EquationsOfState::visit_device_view(
      equation_of_state, [&](const auto& device_view) {
        hll_package_data_on_device(exec, number_of_face_points,
                                   number_of_elements, device_view, captures);
      });
}

void boundary_terms_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<subcell::evolved_tags_on_device>*>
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
  using gh_evolved_tags = subcell::gh_tags_on_device;
  using hll_evolved_tags = ValenciaDivClean::subcell::evolved_tags_on_device;
  const auto gh_interior =
      patch_views(gh_packaged_data_tags{}, interior_packaged_data);
  const auto gh_exterior =
      patch_views(gh_packaged_data_tags{}, exterior_packaged_data);
  const auto hll_interior =
      patch_views(hll_packaged_data_tags{}, interior_packaged_data);
  const auto hll_exterior =
      patch_views(hll_packaged_data_tags{}, exterior_packaged_data);
  const auto gh_corrections =
      patch_views(gh_evolved_tags{}, *boundary_corrections);
  const auto hll_corrections =
      patch_views(hll_evolved_tags{}, *boundary_corrections);
  // The GH correction, as `UpwindPenalty::dg_boundary_terms_impl`, one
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
      "GhValenciaDivClean::boundary_terms_on_device::gh",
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

  // The GRMHD correction
  Kokkos::parallel_for(
      "GhValenciaDivClean::boundary_terms_on_device::grmhd",
      policy(exec, number_of_points, number_of_elements),
      KOKKOS_LAMBDA(const size_t f, const size_t e) {
        if ((not all_elements and not elements(e)) or
            (not all_points and f >= points_of_elements(e))) {
          return;
        }
        auto corrections = at_index(hll_evolved_tags{}, hll_corrections, f, e);
        const auto interior =
            at_index(hll_packaged_data_tags{}, hll_interior, f, e);
        const auto exterior =
            at_index(hll_packaged_data_tags{}, hll_exterior, f, e);
        std::apply(
            [&](auto&... results) {
              std::apply(
                  [&](const auto&... interior_fields) {
                    std::apply(
                        [&](const auto&... exterior_fields) {
                          Hll::dg_boundary_terms_impl(
                              make_not_null(&results)..., interior_fields...,
                              exterior_fields...,
                              dg::Formulation::StrongInertial);
                        },
                        exterior);
                  },
                  interior);
            },
            corrections);
        [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
          (write_at(std::get<Is>(hll_corrections), std::get<Is>(corrections), f,
                    e),
           ...);
        }(std::make_index_sequence<tmpl::size<hll_evolved_tags>::value>{});
      });
}
}  // namespace grmhd::GhValenciaDivClean
#endif  // SPECTRE_KOKKOS
