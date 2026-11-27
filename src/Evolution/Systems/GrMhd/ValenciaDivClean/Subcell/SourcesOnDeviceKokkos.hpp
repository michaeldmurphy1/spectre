// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Sources.hpp"
// So that the kernels inline the sources
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Sources.tpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace grmhd::ValenciaDivClean::subcell {
/*!
 * \brief The sources of the GRMHD variables as their time derivatives,
 * including the mesh velocity term \f$-u \partial_i v^i_g\f$, as the host
 * sets them before adding the flux divergence (`subcell::TimeDerivative` for
 * FD and `evolution::dg::Actions::detail::volume_terms` for DG), as a
 * pointwise function for `apply_pointwise_on_device`.
 *
 * \details The `DivTag` is the divergence of the mesh velocity \f$\partial_i
 * v^i_g\f$, either a `double` per element (e.g. a `::Tags::PerElement`) or a
 * `Scalar` at each grid point. The mesh velocity term is skipped where it is
 * zero.
 */
template <typename DivTag>
struct SourcesAsTimeDerivatives {
  using return_tags = dt_tags_on_device;
  using argument_tags = tmpl::push_back<ComputeSources::argument_tags, DivTag>;

  template <typename... SourceArgs>
  KOKKOS_FUNCTION static void apply(
      const gsl::not_null<Scalar<double>*> dt_tilde_d,
      const gsl::not_null<Scalar<double>*> dt_tilde_ye,
      const gsl::not_null<Scalar<double>*> dt_tilde_tau,
      const gsl::not_null<tnsr::i<double, 3>*> dt_tilde_s,
      const gsl::not_null<tnsr::I<double, 3>*> dt_tilde_b,
      const gsl::not_null<Scalar<double>*> dt_tilde_phi,
      const Scalar<double>& tilde_d, const Scalar<double>& tilde_ye,
      const Scalar<double>& tilde_tau, const tnsr::i<double, 3>& tilde_s,
      const tnsr::I<double, 3>& tilde_b, const Scalar<double>& tilde_phi,
      const SourceArgs&... source_args) {
    // The last argument is the divergence of the mesh velocity
    const auto call = [&](const auto&... args) {
      ComputeSources::apply(dt_tilde_tau, dt_tilde_s, dt_tilde_b, dt_tilde_phi,
                            tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b,
                            tilde_phi, args...);
    };
    const double div_mesh_velocity = apply_all_but_last(call, source_args...);
    // No sources for these
    get(*dt_tilde_d) = 0.0;
    get(*dt_tilde_ye) = 0.0;
    if (div_mesh_velocity != 0.0) {
      get(*dt_tilde_d) -= div_mesh_velocity * get(tilde_d);
      get(*dt_tilde_ye) -= div_mesh_velocity * get(tilde_ye);
      get(*dt_tilde_tau) -= div_mesh_velocity * get(tilde_tau);
      get(*dt_tilde_phi) -= div_mesh_velocity * get(tilde_phi);
      for (size_t i = 0; i < 3; ++i) {
        dt_tilde_s->get(i) -= div_mesh_velocity * tilde_s.get(i);
        dt_tilde_b->get(i) -= div_mesh_velocity * tilde_b.get(i);
      }
    }
  }

 private:
  // Calls `function` with all arguments but the last, and returns the last,
  // which is a `double` or a `Scalar<double>`
  template <typename Function, typename... Args>
  KOKKOS_FUNCTION static double apply_all_but_last(const Function& function,
                                                   const Args&... args) {
    return apply_all_but_last_impl(
        function, std::make_index_sequence<sizeof...(Args) - 1>{}, args...);
  }

  template <typename Function, size_t... Is, typename... Args>
  KOKKOS_FUNCTION static double apply_all_but_last_impl(
      const Function& function, std::index_sequence<Is...> /*meta*/,
      const Args&... args) {
    const auto arguments = std::forward_as_tuple(args...);
    function(std::get<Is>(arguments)...);
    const auto& last = std::get<sizeof...(Args) - 1>(arguments);
    if constexpr (std::is_same_v<std::decay_t<decltype(last)>, double>) {
      return last;
    } else {
      return get(last);
    }
  }
};

}  // namespace grmhd::ValenciaDivClean::subcell
#endif  // SPECTRE_KOKKOS
