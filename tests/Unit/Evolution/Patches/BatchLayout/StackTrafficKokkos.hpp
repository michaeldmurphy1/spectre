// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "DataStructures/BatchedVariablesKokkos.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

// The out-of-line variants of the stack-traffic benchmarks
// (Test_StackTrafficKokkos.cpp): StackTrafficOutOfLine.cpp doesn't include
// the .tpp definitions of the pointwise functions, so its kernels call them
// instead of inlining them, as kernels in files without the .tpp do.
namespace StackTraffic_detail {
using FluxResults =
    BatchedVariables<grmhd::ValenciaDivClean::ComputeFluxes::return_tags>;
using FluxArguments =
    BatchedVariables<grmhd::ValenciaDivClean::ComputeFluxes::argument_tags>;
using ConservativeResults = BatchedVariables<
    grmhd::ValenciaDivClean::ConservativeFromPrimitive::return_tags>;
using ConservativeArguments = BatchedVariables<
    grmhd::ValenciaDivClean::ConservativeFromPrimitive::argument_tags>;

void compute_fluxes_out_of_line(const Kokkos::DefaultExecutionSpace& exec,
                                FluxResults& results,
                                const FluxArguments& arguments);

void conservative_from_primitive_out_of_line(
    const Kokkos::DefaultExecutionSpace& exec, ConservativeResults& results,
    const ConservativeArguments& arguments);
}  // namespace StackTraffic_detail
