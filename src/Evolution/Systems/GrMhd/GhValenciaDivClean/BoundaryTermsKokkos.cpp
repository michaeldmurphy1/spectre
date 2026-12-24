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
#include "Evolution/DiscontinuousGalerkin/DgPatch/PointwiseOnFacesKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryTermsKokkos.hpp"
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
using evolution::dg::dg_patch::pointwise::at_index;
using evolution::dg::dg_patch::pointwise::FaceToVolume;
using evolution::dg::dg_patch::pointwise::patch_views;
using evolution::dg::dg_patch::pointwise::policy;
using evolution::dg::dg_patch::pointwise::write_at;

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

  // 1. The normals and the GH packaged data
  {
    auto gh_packaged = leading_tags<gh_packaged_data_tags>(*packaged_data);
    gh::package_data_on_faces_on_device(
        exec, make_not_null(&gh_packaged), normals, meshes, direction,
        leading_tags<subcell::gh_tags_on_device>(evolved_variables_of_all),
        volume_terms.gh_terms(), inverse_jacobian, mesh_velocity);
  }

  const FaceToVolume face_to_volume{meshes, direction};
  const size_t dimension = direction.dimension();
  const bool upper = direction.side() == Side::Upper;
  // The volume data (with several meshes as one grid point per element, as
  // `gh_cache()` of the `volume_terms`)
  const auto evolved_variables =
      meshes.points_as_elements(evolved_variables_of_all);
  const auto primitives = meshes.points_as_elements(primitives_of_all);
  const auto fluxes_of_volume =
      meshes.points_as_elements(volume_terms.fluxes());
  const auto spacetime_metric =
      get<::Tags::PatchView<gr::Tags::SpacetimeMetric<DataVector, dim>>>(
          evolved_variables);
  const auto& gh_cache = volume_terms.gh_cache();
  const auto lapse =
      get<::Tags::PatchView<gr::Tags::Lapse<DataVector>>>(gh_cache);
  const auto shift =
      get<::Tags::PatchView<gr::Tags::Shift<DataVector, dim>>>(gh_cache);
  const bool moving = mesh_velocity.has_value();
  // Not read if the mesh doesn't move
  const auto velocity_of_mesh =
      moving ? *mesh_velocity
             : VolumeTermsOnDevice::Batch<VolumeTermsOnDevice::MeshVelocity>{};
  const auto normal_covector =
      get<::Tags::PatchView<evolution::dg::Tags::NormalCovector<dim>>>(
          *normals);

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
  const bool all_elements = elements.extent(0) == 0;
  const bool all_points = points_of_elements.extent(0) == 0;
  using hll_evolved_tags = ValenciaDivClean::subcell::evolved_tags_on_device;
  const auto hll_interior =
      patch_views(hll_packaged_data_tags{}, interior_packaged_data);
  const auto hll_exterior =
      patch_views(hll_packaged_data_tags{}, exterior_packaged_data);
  const auto hll_corrections =
      patch_views(hll_evolved_tags{}, *boundary_corrections);

  // The GH correction
  {
    auto gh_corrections =
        leading_tags<subcell::gh_tags_on_device>(*boundary_corrections);
    gh::boundary_terms_on_device(
        exec, make_not_null(&gh_corrections),
        leading_tags<gh_packaged_data_tags>(interior_packaged_data),
        leading_tags<gh_packaged_data_tags>(exterior_packaged_data), elements,
        points_of_elements);
  }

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
