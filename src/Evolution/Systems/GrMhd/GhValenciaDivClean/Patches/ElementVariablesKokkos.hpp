// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/System.hpp"
#include "Evolution/Systems/RadiationTransport/NoNeutrinos/System.hpp"
#include "PointwiseFunctions/Hydro/TagsDeclarations.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace grmhd::GhValenciaDivClean::patches {
/// The evolved system of the FD and DG patches, without neutrinos
using System =
    grmhd::GhValenciaDivClean::System<RadiationTransport::NoNeutrinos::System>;

/// The variables of the DataBox of an element on the host that the DataBoxes
/// of the elements of patches for events hold (see `Patch::make_element_box`):
/// the evolved and primitive variables and the time derivatives of the evolved
/// variables
using element_variables_tags =
    tmpl::list<System::variables_tag, System::primitive_variables_tag,
               db::add_tag_prefix<::Tags::dt, System::variables_tag>>;

/// The variables of an element that the initial data gives on the host: the
/// GH variables and the primitive variables
using initial_data_tags =
    tmpl::append<subcell::gh_tags_on_device, hydro::grmhd_tags<DataVector>>;
}  // namespace grmhd::GhValenciaDivClean::patches
#endif  // SPECTRE_KOKKOS
