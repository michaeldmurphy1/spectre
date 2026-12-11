// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/BatchLayout/StackTrafficKokkos.hpp"

#include <utility>

#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

// This file must not include Fluxes.tpp or ConservativeFromPrimitive.tpp, so
// that its kernels call the functions' explicit instantiations.
namespace StackTraffic_detail {
namespace {
// Wrappers with their own names, so that their kernels differ from the
// inlining ones in Test_StackTrafficKokkos.cpp
template <typename Function>
struct OutOfLine {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  template <typename... Args>
  KOKKOS_FUNCTION static void apply(Args&&... args) {
    Function::apply(std::forward<Args>(args)...);
  }
};

template <typename Function, typename Results, typename Arguments>
void apply(const Kokkos::DefaultExecutionSpace& exec, Results& results,
           const Arguments& arguments) {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  [&]<typename... ResultTags, typename... ArgumentTags>(
      tmpl::list<ResultTags...> /*meta*/,
      tmpl::list<ArgumentTags...> /*meta*/) {
    ApplyPointwiseOnDevice_detail::apply_on_batch<OutOfLine<Function>>(
        exec,
        tuples::TaggedTuple<::Tags::BatchView<ResultTags>...>{
            get<::Tags::BatchView<ResultTags>>(results)...},
        results.number_of_grid_points(), results.number_of_elements(),
        argument_tags{},
        make_device_arguments<ArgumentTags...>(
            exec, get<::Tags::BatchView<ArgumentTags>>(arguments)...));
  }(return_tags{}, argument_tags{});
}
}  // namespace

void compute_fluxes_out_of_line(const Kokkos::DefaultExecutionSpace& exec,
                                FluxResults& results,
                                const FluxArguments& arguments) {
  apply<grmhd::ValenciaDivClean::ComputeFluxes>(exec, results, arguments);
}

void conservative_from_primitive_out_of_line(
    const Kokkos::DefaultExecutionSpace& exec, ConservativeResults& results,
    const ConservativeArguments& arguments) {
  apply<grmhd::ValenciaDivClean::ConservativeFromPrimitive>(exec, results,
                                                            arguments);
}
}  // namespace StackTraffic_detail
