// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/PrimitiveFromConservativeOnDeviceKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <boost/preprocessor/tuple/elem.hpp>
#include <cstddef>
#include <iomanip>
#include <string>
#include <type_traits>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/PointwiseStatus.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/EagerMath/RaiseOrLowerIndex.tpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/KastaunEtAl.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/KastaunEtAl.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/KastaunEtAlHydro.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/KastaunEtAlHydro.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/NewmanHamlin.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/NewmanHamlin.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PalenzuelaEtAl.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PalenzuelaEtAl.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PrimitiveFromConservative.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PrimitiveFromConservative.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/PrimitiveFromConservativeOptions.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/VisitDeviceView.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/ScratchViewKokkos.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::ValenciaDivClean {
namespace {
// Whether the `DeviceView` of the EOS has the bounds that the recovery uses
template <typename DeviceView>
concept has_bounds = requires(const DeviceView& eos) {
  eos.electron_fraction_upper_bound();
  eos.specific_enthalpy_lower_bound();
};

// Whether `tilde_d` is below the cutoff for the inversion on the whole grid of
// an element
struct WholeGridBelowCutoff : db::SimpleTag {
  using type = bool;
};

// Whether `tilde_d` is below `cutoff` on the whole grid of each element, as
// `PrimitiveFromConservative` decides for its grid. With `element_offsets`,
// the batch holds one grid point per element and the elements are the ranges
// of grid points between consecutive offsets (see
// `primitive_from_conservative_on_device`); the decision of each is stored at
// each of its grid points.
Kokkos::View<const bool*> whole_grid_below_cutoff_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const typename ::Tags::PatchView<Tags::TildeD>::type& tilde_d,
    const double cutoff, Kokkos::View<bool*>* const scratch,
    const Kokkos::View<const size_t*>& element_offsets) {
  const auto& tilde_d_view = get(tilde_d);
  const size_t number_of_grid_points = tilde_d_view.extent(0);
  const size_t number_of_elements = tilde_d_view.extent(1);
  const Kokkos::View<bool*> result =
      scratch_view(exec, scratch, "WholeGridBelowCutoff", number_of_elements);
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  if (element_offsets.extent(0) > 0) {
    ASSERT(number_of_grid_points == 1,
           "With element offsets the batch must hold one grid point per "
           "element, not "
               << number_of_grid_points);
    Kokkos::parallel_for(
        "WholeGridBelowCutoff",
        TeamPolicy(exec, static_cast<int>(element_offsets.extent(0) - 1),
                   Kokkos::AUTO),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const auto k = static_cast<size_t>(team.league_rank());
          const size_t first = element_offsets(k);
          const size_t end = element_offsets(k + 1);
          double max_tilde_d = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, first, end),
              [&](const size_t p, double& local_max) {
                local_max = Kokkos::max(local_max, tilde_d_view(0, p));
              },
              Kokkos::Max<double>(max_tilde_d));
          const bool below_cutoff = max_tilde_d < cutoff;
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, first, end),
              [&](const size_t p) { result(p) = below_cutoff; });
        });
    return result;
  }
  Kokkos::parallel_for(
      "WholeGridBelowCutoff",
      TeamPolicy(exec, static_cast<int>(number_of_elements), Kokkos::AUTO),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const auto e = static_cast<size_t>(team.league_rank());
        double max_tilde_d = 0.0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, number_of_grid_points),
            [&](const size_t i, double& local_max) {
              local_max = Kokkos::max(local_max, tilde_d_view(i, e));
            },
            Kokkos::Max<double>(max_tilde_d));
        Kokkos::single(Kokkos::PerTeam(team),
                       [&]() { result(e) = max_tilde_d < cutoff; });
      });
  return result;
}

// Recovers the primitive variables at a grid point, like
// `PrimitiveFromConservative`. The primitive variables before the recovery are
// arguments, and the pressure among them is the initial guess. If all schemes
// fail, the status is `failed` and the primitive variables keep their values
// from before the recovery, so the caller can report them.
template <typename OrderedListOfPrimitiveRecoverySchemes,
          bool EnforcePhysicality, typename DeviceView>
struct PrimitiveFromConservativeAtGridPoint {
  using return_tags =
      typename PrimitiveFromConservative<OrderedListOfPrimitiveRecoverySchemes,
                                         false>::return_tags;
  using argument_tags = tmpl::list<
      Tags::TildeD, Tags::TildeYe, Tags::TildeTau, Tags::TildeS<>,
      Tags::TildeB<>, Tags::TildePhi, gr::Tags::SpatialMetric<DataVector, 3>,
      gr::Tags::InverseSpatialMetric<DataVector, 3>,
      gr::Tags::SqrtDetSpatialMetric<DataVector>,
      hydro::Tags::RestMassDensity<DataVector>,
      hydro::Tags::ElectronFraction<DataVector>,
      hydro::Tags::SpecificInternalEnergy<DataVector>,
      hydro::Tags::SpatialVelocity<DataVector, 3>,
      hydro::Tags::MagneticField<DataVector, 3>,
      hydro::Tags::DivergenceCleaningField<DataVector>,
      hydro::Tags::LorentzFactor<DataVector>, hydro::Tags::Pressure<DataVector>,
      hydro::Tags::Temperature<DataVector>,
      EquationsOfState::Tags::DeviceView<DeviceView>,
      Tags::PrimitiveFromConservativeOptions,
      ::Tags::PerElement<WholeGridBelowCutoff>>;

  KOKKOS_FORCEINLINE_FUNCTION static PointwiseStatus apply(
      const gsl::not_null<Scalar<double>*> rest_mass_density,
      const gsl::not_null<Scalar<double>*> electron_fraction,
      const gsl::not_null<Scalar<double>*> specific_internal_energy,
      const gsl::not_null<tnsr::I<double, 3, Frame::Inertial>*>
          spatial_velocity,
      const gsl::not_null<tnsr::I<double, 3, Frame::Inertial>*> magnetic_field,
      const gsl::not_null<Scalar<double>*> divergence_cleaning_field,
      const gsl::not_null<Scalar<double>*> lorentz_factor,
      const gsl::not_null<Scalar<double>*> pressure,
      const gsl::not_null<Scalar<double>*> temperature,
      const Scalar<double>& tilde_d, const Scalar<double>& tilde_ye,
      const Scalar<double>& tilde_tau,
      const tnsr::i<double, 3, Frame::Inertial>& tilde_s,
      const tnsr::I<double, 3, Frame::Inertial>& tilde_b,
      const Scalar<double>& tilde_phi,
      const tnsr::ii<double, 3, Frame::Inertial>& spatial_metric,
      const tnsr::II<double, 3, Frame::Inertial>& inv_spatial_metric,
      const Scalar<double>& sqrt_det_spatial_metric,
      const Scalar<double>& previous_rest_mass_density,
      const Scalar<double>& previous_electron_fraction,
      const Scalar<double>& previous_specific_internal_energy,
      const tnsr::I<double, 3, Frame::Inertial>& previous_spatial_velocity,
      const tnsr::I<double, 3, Frame::Inertial>& previous_magnetic_field,
      const Scalar<double>& previous_divergence_cleaning_field,
      const Scalar<double>& previous_lorentz_factor,
      const Scalar<double>& initial_pressure,
      const Scalar<double>& previous_temperature, const DeviceView& eos,
      const PrimitiveFromConservativeOptions& options,
      const bool whole_grid_below_cutoff) {
    using std::max;
    using std::min;
    constexpr bool is_barotropic =
        PrimitiveFromConservative_detail::eos_is_barotropic<DeviceView>;
    const double sqrt_det_g = get(sqrt_det_spatial_metric);
    get(*divergence_cleaning_field) = get(tilde_phi) / sqrt_det_g;
    for (size_t i = 0; i < 3; ++i) {
      magnetic_field->get(i) = tilde_b.get(i) / sqrt_det_g;
    }
    *pressure = initial_pressure;

    if (whole_grid_below_cutoff) {
      // Like `PrimitiveFromConservative`, set the atmosphere first. This also
      // changes the initial guess of the pressure.
      get(*rest_mass_density) = options.density_when_skipping_inversion();
      get(*electron_fraction) = min(eos.electron_fraction_upper_bound(),
                                    max(get(tilde_ye) / get(tilde_d),
                                        eos.electron_fraction_lower_bound()));
      if constexpr (is_barotropic) {
        *specific_internal_energy =
            eos.specific_internal_energy_from_density_and_temperature(
                *rest_mass_density, Scalar<double>{0.0}, Scalar<double>{0.0});
      } else {
        get(*specific_internal_energy) =
            eos.specific_internal_energy_lower_bound(get(*rest_mass_density),
                                                     get(*electron_fraction));
      }
      *temperature = eos.temperature_from_density_and_energy(
          *rest_mass_density, *specific_internal_energy, *electron_fraction);
      *pressure = eos.pressure_from_density_and_temperature(
          *rest_mass_density, *temperature, *electron_fraction);
      get(*lorentz_factor) = 1.0;
      for (size_t i = 0; i < 3; ++i) {
        spatial_velocity->get(i) = 0.0;
      }
    }

    tnsr::I<double, 3, Frame::Inertial> tilde_s_upper{};
    raise_or_lower_index(make_not_null(&tilde_s_upper), tilde_s,
                         inv_spatial_metric);
    Scalar<double> momentum_density_squared{};
    dot_product(make_not_null(&momentum_density_squared), tilde_s,
                tilde_s_upper);
    Scalar<double> momentum_density_dot_magnetic_field{};
    dot_product(make_not_null(&momentum_density_dot_magnetic_field), tilde_s,
                *magnetic_field);
    Scalar<double> magnetic_field_squared{};
    dot_product(make_not_null(&magnetic_field_squared), *magnetic_field,
                *magnetic_field, spatial_metric);

    const bool recovered = PrimitiveFromConservative_detail::recover_at_point<
        OrderedListOfPrimitiveRecoverySchemes, EnforcePhysicality,
        PrimitiveFromConservative<OrderedListOfPrimitiveRecoverySchemes,
                                  false>::use_hydro_optimization>(
        make_not_null(&get(*rest_mass_density)),
        make_not_null(&get(*electron_fraction)),
        make_not_null(&get(*specific_internal_energy)), spatial_velocity,
        make_not_null(&get(*lorentz_factor)), make_not_null(&get(*pressure)),
        get(tilde_d), get(tilde_ye), get(tilde_tau) / sqrt_det_g,
        get(momentum_density_squared) / square(sqrt_det_g),
        get(momentum_density_dot_magnetic_field) / sqrt_det_g,
        get(magnetic_field_squared), get(tilde_d) / sqrt_det_g, sqrt_det_g,
        *magnetic_field, tilde_s_upper, eos, options);
    if (not recovered) {
      *rest_mass_density = previous_rest_mass_density;
      *electron_fraction = previous_electron_fraction;
      *specific_internal_energy = previous_specific_internal_energy;
      *spatial_velocity = previous_spatial_velocity;
      *magnetic_field = previous_magnetic_field;
      *divergence_cleaning_field = previous_divergence_cleaning_field;
      *lorentz_factor = previous_lorentz_factor;
      *pressure = initial_pressure;
      *temperature = previous_temperature;
      return {.flag = false, .failed = true};
    }

    if constexpr (is_barotropic) {
      // Project back to the sub-manifold that satisfies the EOS, see
      // `PrimitiveFromConservative`
      *specific_internal_energy =
          eos.specific_internal_energy_from_density_and_temperature(
              *rest_mass_density, Scalar<double>{0.0}, Scalar<double>{0.0});
    }
    *temperature = eos.temperature_from_density_and_energy(
        *rest_mass_density, *specific_internal_energy, *electron_fraction);
    return {.flag = false, .failed = false};
  }
};

// Recovers with a `PointwiseStatusSummary` result if `status` is `nullptr`,
// and else records the status in `*status`
template <typename OrderedListOfPrimitiveRecoverySchemes,
          bool EnforcePhysicality, typename StatusPointer>
PointwiseStatusSummary recover_impl(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<hydro::grmhd_tags<DataVector>>*>
        primitives,
    const StatusPointer status,
    const typename ::Tags::PatchView<Tags::TildeD>::type& tilde_d,
    const typename ::Tags::PatchView<Tags::TildeYe>::type& tilde_ye,
    const typename ::Tags::PatchView<Tags::TildeTau>::type& tilde_tau,
    const typename ::Tags::PatchView<Tags::TildeS<>>::type& tilde_s,
    const typename ::Tags::PatchView<Tags::TildeB<>>::type& tilde_b,
    const typename ::Tags::PatchView<Tags::TildePhi>::type& tilde_phi,
    const typename ::Tags::PatchView<
        gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&
        inv_spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&
        sqrt_det_spatial_metric,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const PrimitiveFromConservativeOptions& primitive_from_conservative_options,
    Kokkos::View<bool*>* const per_element_scratch,
    const Kokkos::View<const size_t*>& element_offsets) {
  const Kokkos::View<const bool*> whole_grid_below_cutoff =
      whole_grid_below_cutoff_on_device(
          exec, tilde_d,
          primitive_from_conservative_options.cutoff_d_for_inversion(),
          per_element_scratch, element_offsets);
  PointwiseStatusSummary result{};
  EquationsOfState::visit_device_view(equation_of_state, [&](const auto&
                                                                 device_view) {
    using DeviceView = std::decay_t<decltype(device_view)>;
    static_assert(has_bounds<DeviceView>,
                  "The DeviceView has no bounds for primitive recovery.");
    using Function = PrimitiveFromConservativeAtGridPoint<
        OrderedListOfPrimitiveRecoverySchemes, EnforcePhysicality, DeviceView>;
    // The primitive variables are both arguments and results. This is safe
    // because the arguments at a grid point are read before the results
    // there are written.
    const auto arguments =
        [&]<typename... ArgumentTags, typename... PrimitiveTags>(
            tmpl::list<ArgumentTags...> /*meta*/,
            tmpl::list<PrimitiveTags...> /*meta*/) {
          return make_device_arguments<ArgumentTags...>(
              exec, tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b, tilde_phi,
              spatial_metric, inv_spatial_metric, sqrt_det_spatial_metric,
              get<::Tags::PatchView<PrimitiveTags>>(*primitives)...,
              device_view, primitive_from_conservative_options,
              whole_grid_below_cutoff);
        }(typename Function::argument_tags{}, hydro::grmhd_tags<DataVector>{});
    result = apply_pointwise_on_device_with_status<Function>(
        exec, primitives, status, typename Function::return_tags{},
        typename Function::argument_tags{}, arguments);
  });
  return result;
}

// ERRORs with the variables at the failed grid point, which
// `point(tmpl::type_<Tag>{})` returns, like the error of
// `PrimitiveFromConservative`. `is_first` is whether it is the first failure,
// else any.
template <typename Point>
[[noreturn]] void error_recovering_primitives(
    const PointwiseStatusSummary& status,
    const std::string& element_description, const bool is_first,
    const Point& point) {
  const double sqrt_det_g =
      get(point(tmpl::type_<gr::Tags::SqrtDetSpatialMetric<DataVector>>{}));
  const auto tilde_s = point(tmpl::type_<Tags::TildeS<>>{});
  const auto tilde_b = point(tmpl::type_<Tags::TildeB<>>{});
  const auto spatial_metric =
      point(tmpl::type_<gr::Tags::SpatialMetric<DataVector, 3>>{});
  const auto inv_spatial_metric =
      point(tmpl::type_<gr::Tags::InverseSpatialMetric<DataVector, 3>>{});
  double momentum_density_squared = 0.0;
  double momentum_density_dot_magnetic_field = 0.0;
  double magnetic_field_squared = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    momentum_density_dot_magnetic_field += tilde_s.get(i) * tilde_b.get(i);
    for (size_t j = 0; j < 3; ++j) {
      momentum_density_squared +=
          inv_spatial_metric.get(i, j) * tilde_s.get(i) * tilde_s.get(j);
      magnetic_field_squared +=
          spatial_metric.get(i, j) * tilde_b.get(i) * tilde_b.get(j);
    }
  }
  ERROR("All primitive inversion schemes failed on the device at "
        << status.number_of_failures << " grid points. "
        << (is_first ? "The first" : "One of them")
        << " is s = " << status.first_failed_grid_point << " of "
        << element_description << ".\n"
        << std::setprecision(17) << "tau = "
        << get(point(tmpl::type_<Tags::TildeTau>{})) / sqrt_det_g << "\n"
        << "rest_mass_density_times_lorentz_factor = "
        << get(point(tmpl::type_<Tags::TildeD>{})) / sqrt_det_g << "\n"
        << "momentum_density_squared = "
        << momentum_density_squared / square(sqrt_det_g) << "\n"
        << "momentum_density_dot_magnetic_field = "
        << momentum_density_dot_magnetic_field / square(sqrt_det_g) << "\n"
        << "magnetic_field_squared = "
        << magnetic_field_squared / square(sqrt_det_g) << "\n"
        << "previous_rest_mass_density = "
        << get(point(tmpl::type_<hydro::Tags::RestMassDensity<DataVector>>{}))
        << "\n"
        << "previous_pressure = "
        << get(point(tmpl::type_<hydro::Tags::Pressure<DataVector>>{})) << "\n"
        << "previous_lorentz_factor = "
        << get(point(tmpl::type_<hydro::Tags::LorentzFactor<DataVector>>{}))
        << "\n");
}
}  // namespace

template <typename OrderedListOfPrimitiveRecoverySchemes,
          bool EnforcePhysicality>
PointwiseStatusSummary primitive_from_conservative_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<hydro::grmhd_tags<DataVector>>*>
        primitives,
    const typename ::Tags::PatchView<Tags::TildeD>::type& tilde_d,
    const typename ::Tags::PatchView<Tags::TildeYe>::type& tilde_ye,
    const typename ::Tags::PatchView<Tags::TildeTau>::type& tilde_tau,
    const typename ::Tags::PatchView<Tags::TildeS<>>::type& tilde_s,
    const typename ::Tags::PatchView<Tags::TildeB<>>::type& tilde_b,
    const typename ::Tags::PatchView<Tags::TildePhi>::type& tilde_phi,
    const typename ::Tags::PatchView<
        gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&
        inv_spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&
        sqrt_det_spatial_metric,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const PrimitiveFromConservativeOptions& primitive_from_conservative_options,
    Kokkos::View<bool*>* const per_element_scratch,
    const Kokkos::View<const size_t*>& element_offsets) {
  return recover_impl<OrderedListOfPrimitiveRecoverySchemes,
                      EnforcePhysicality>(
      exec, primitives, nullptr, tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b,
      tilde_phi, spatial_metric, inv_spatial_metric, sqrt_det_spatial_metric,
      equation_of_state, primitive_from_conservative_options,
      per_element_scratch, element_offsets);
}

template <typename OrderedListOfPrimitiveRecoverySchemes,
          bool EnforcePhysicality>
void primitive_from_conservative_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<hydro::grmhd_tags<DataVector>>*>
        primitives,
    const gsl::not_null<
        DeferredPointwiseStatus<primitive_recovery_snapshot_tags>*>
        status,
    const typename ::Tags::PatchView<Tags::TildeD>::type& tilde_d,
    const typename ::Tags::PatchView<Tags::TildeYe>::type& tilde_ye,
    const typename ::Tags::PatchView<Tags::TildeTau>::type& tilde_tau,
    const typename ::Tags::PatchView<Tags::TildeS<>>::type& tilde_s,
    const typename ::Tags::PatchView<Tags::TildeB<>>::type& tilde_b,
    const typename ::Tags::PatchView<Tags::TildePhi>::type& tilde_phi,
    const typename ::Tags::PatchView<
        gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&
        inv_spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&
        sqrt_det_spatial_metric,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const PrimitiveFromConservativeOptions& primitive_from_conservative_options,
    Kokkos::View<bool*>* const per_element_scratch,
    const Kokkos::View<const size_t*>& element_offsets) {
  recover_impl<OrderedListOfPrimitiveRecoverySchemes, EnforcePhysicality>(
      exec, primitives, status.get(), tilde_d, tilde_ye, tilde_tau, tilde_s,
      tilde_b, tilde_phi, spatial_metric, inv_spatial_metric,
      sqrt_det_spatial_metric, equation_of_state,
      primitive_from_conservative_options, per_element_scratch,
      element_offsets);
}

void error_recovering_primitives_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const PointwiseStatusSummary& status,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const typename ::Tags::PatchView<Tags::TildeD>::type& tilde_d,
    const typename ::Tags::PatchView<Tags::TildeTau>::type& tilde_tau,
    const typename ::Tags::PatchView<Tags::TildeS<>>::type& tilde_s,
    const typename ::Tags::PatchView<Tags::TildeB<>>::type& tilde_b,
    const typename ::Tags::PatchView<
        gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&
        inv_spatial_metric,
    const typename ::Tags::PatchView<
        gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&
        sqrt_det_spatial_metric,
    const std::string& element_description) {
  ASSERT(status.number_of_failures > 0,
         "There is no failure to report: primitive_from_conservative_on_device "
         "succeeded at all grid points.");
  const size_t s = status.first_failed_grid_point;
  const size_t e = status.first_failed_element;
  // The primitive variables at failed grid points hold the values before the
  // recovery
  error_recovering_primitives(
      status, element_description, true,
      [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        const auto& batch_tensor = [&]() -> const auto& {
          if constexpr (std::is_same_v<Tag, Tags::TildeD>) {
            return tilde_d;
          } else if constexpr (std::is_same_v<Tag, Tags::TildeTau>) {
            return tilde_tau;
          } else if constexpr (std::is_same_v<Tag, Tags::TildeS<>>) {
            return tilde_s;
          } else if constexpr (std::is_same_v<Tag, Tags::TildeB<>>) {
            return tilde_b;
          } else if constexpr (std::is_same_v<Tag, gr::Tags::SpatialMetric<
                                                       DataVector, 3>>) {
            return spatial_metric;
          } else if constexpr (std::is_same_v<Tag,
                                              gr::Tags::InverseSpatialMetric<
                                                  DataVector, 3>>) {
            return inv_spatial_metric;
          } else if constexpr (std::is_same_v<Tag,
                                              gr::Tags::SqrtDetSpatialMetric<
                                                  DataVector>>) {
            return sqrt_det_spatial_metric;
          } else {
            return get<::Tags::PatchView<Tag>>(primitives);
          }
        }();
        return extract_point_to_host(exec, batch_tensor, s, e);
      });
}

void error_recovering_primitives_on_device(
    const DeferredPointwiseStatus<primitive_recovery_snapshot_tags>& status,
    const std::string& element_description) {
  ASSERT(status.failed(),
         "There is no failure to report: primitive_from_conservative_on_device "
         "succeeded at all grid points.");
  const auto snapshot = status.snapshot();
  error_recovering_primitives(
      status.summary(), element_description, false,
      [&snapshot]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        return get<::Tags::AtIndex<Tag>>(snapshot);
      });
}

#define RECOVERY(data) BOOST_PP_TUPLE_ELEM(0, data)
#define PHYSICALITY(data) BOOST_PP_TUPLE_ELEM(1, data)

#define INSTANTIATION(_, data)                                              \
  template PointwiseStatusSummary                                           \
  primitive_from_conservative_on_device<RECOVERY(data), PHYSICALITY(data)>( \
      const Kokkos::DefaultExecutionSpace& exec,                            \
      gsl::not_null<PatchVariables<hydro::grmhd_tags<DataVector>>*>         \
          primitives,                                                       \
      const typename ::Tags::PatchView<Tags::TildeD>::type& tilde_d,        \
      const typename ::Tags::PatchView<Tags::TildeYe>::type& tilde_ye,      \
      const typename ::Tags::PatchView<Tags::TildeTau>::type& tilde_tau,    \
      const typename ::Tags::PatchView<Tags::TildeS<>>::type& tilde_s,      \
      const typename ::Tags::PatchView<Tags::TildeB<>>::type& tilde_b,      \
      const typename ::Tags::PatchView<Tags::TildePhi>::type& tilde_phi,    \
      const typename ::Tags::PatchView<                                     \
          gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,    \
      const typename ::Tags::PatchView<                                     \
          gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&             \
          inv_spatial_metric,                                               \
      const typename ::Tags::PatchView<                                     \
          gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&                \
          sqrt_det_spatial_metric,                                          \
      const EquationsOfState::EquationOfState<true, 3>& equation_of_state,  \
      const PrimitiveFromConservativeOptions&                               \
          primitive_from_conservative_options,                              \
      Kokkos::View<bool*>* per_element_scratch,                             \
      const Kokkos::View<const size_t*>& element_offsets);                  \
  template void                                                             \
  primitive_from_conservative_on_device<RECOVERY(data), PHYSICALITY(data)>( \
      const Kokkos::DefaultExecutionSpace& exec,                            \
      gsl::not_null<PatchVariables<hydro::grmhd_tags<DataVector>>*>         \
          primitives,                                                       \
      gsl::not_null<                                                        \
          DeferredPointwiseStatus<primitive_recovery_snapshot_tags>*>       \
          status,                                                           \
      const typename ::Tags::PatchView<Tags::TildeD>::type& tilde_d,        \
      const typename ::Tags::PatchView<Tags::TildeYe>::type& tilde_ye,      \
      const typename ::Tags::PatchView<Tags::TildeTau>::type& tilde_tau,    \
      const typename ::Tags::PatchView<Tags::TildeS<>>::type& tilde_s,      \
      const typename ::Tags::PatchView<Tags::TildeB<>>::type& tilde_b,      \
      const typename ::Tags::PatchView<Tags::TildePhi>::type& tilde_phi,    \
      const typename ::Tags::PatchView<                                     \
          gr::Tags::SpatialMetric<DataVector, 3>>::type& spatial_metric,    \
      const typename ::Tags::PatchView<                                     \
          gr::Tags::InverseSpatialMetric<DataVector, 3>>::type&             \
          inv_spatial_metric,                                               \
      const typename ::Tags::PatchView<                                     \
          gr::Tags::SqrtDetSpatialMetric<DataVector>>::type&                \
          sqrt_det_spatial_metric,                                          \
      const EquationsOfState::EquationOfState<true, 3>& equation_of_state,  \
      const PrimitiveFromConservativeOptions&                               \
          primitive_from_conservative_options,                              \
      Kokkos::View<bool*>* per_element_scratch,                             \
      const Kokkos::View<const size_t*>& element_offsets);

namespace {
using NewmanHamlinThenPalenzuelaEtAl =
    tmpl::list<PrimitiveRecoverySchemes::NewmanHamlin,
               PrimitiveRecoverySchemes::PalenzuelaEtAl>;
using KastaunThenNewmanThenPalenzuela =
    tmpl::list<PrimitiveRecoverySchemes::KastaunEtAl,
               PrimitiveRecoverySchemes::NewmanHamlin,
               PrimitiveRecoverySchemes::PalenzuelaEtAl>;
}  // namespace

// The recovery schemes used in the subcell actions
GENERATE_INSTANTIATIONS(INSTANTIATION,
                        (tmpl::list<PrimitiveRecoverySchemes::KastaunEtAl>,
                         tmpl::list<PrimitiveRecoverySchemes::NewmanHamlin>,
                         tmpl::list<PrimitiveRecoverySchemes::PalenzuelaEtAl>,
                         NewmanHamlinThenPalenzuelaEtAl,
                         KastaunThenNewmanThenPalenzuela),
                        (true, false))

#undef INSTANTIATION
#undef PHYSICALITY
#undef RECOVERY
}  // namespace grmhd::ValenciaDivClean
#endif  // SPECTRE_KOKKOS
