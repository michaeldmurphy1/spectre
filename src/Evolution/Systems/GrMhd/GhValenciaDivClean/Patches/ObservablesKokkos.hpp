// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/GeneralizedHarmonic/Patches/ObservablesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"

#ifdef SPECTRE_KOKKOS
namespace grmhd::GhValenciaDivClean::patches {
using gh::patches::element_box_compute_tags;
namespace ObservablesKokkos_detail = gh::patches::ObservablesKokkos_detail;

/// What GhValenciaDivClean FD and DG patches provide to evaluate observable
/// tensors on the device (see `gh::patches::DeviceObservableSources`): the
/// GhValenciaDivClean evolved variables, and the primitive variables
/// `PrimitiveTagsList`
template <typename PrimitiveTagsList>
using DeviceObservableSources =
    gh::patches::DeviceObservableSources<subcell::evolved_tags_on_device,
                                         PrimitiveTagsList>;
}  // namespace grmhd::GhValenciaDivClean::patches
#endif  // SPECTRE_KOKKOS
