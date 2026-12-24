// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/ShellFilterKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.tpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/ShellFilterKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "NumericalAlgorithms/Spectral/Filtering.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/TensorYlm/Filter.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeString.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
using FilterTags = typename patches::System::variables_tag::tags_list;
static_assert(std::is_same_v<FilterTags, subcell::evolved_tags_on_device>,
              "The filter acts on the evolved variables on the device, which "
              "must be the variables of the system.");

template <typename Tag>
uint32_t first_component() {
  return evolution::dg::dg_patch::first_component<Tag, FilterTags>();
}
}  // namespace

evolution::dg::dg_patch::ShellFilterPieces shell_filter_pieces() {
  evolution::dg::dg_patch::ShellFilterPieces result{
      Variables<FilterTags>::number_of_independent_components};
  gh::add_shell_filter_pieces(
      make_not_null(&result),
      first_component<gr::Tags::SpacetimeMetric<DataVector, 3>>(),
      first_component<gh::Tags::Pi<DataVector, 3>>(),
      first_component<gh::Tags::Phi<DataVector, 3>>());
  // The ValenciaDivClean variables: scalars, and the lower and upper vectors
  // TildeS and TildeB, which are both filtered by the vector matrix
  result.add_scalar(first_component<ValenciaDivClean::Tags::TildeD>());
  result.add_scalar(first_component<ValenciaDivClean::Tags::TildeYe>());
  result.add_scalar(first_component<ValenciaDivClean::Tags::TildeTau>());
  result.add_vector(first_component<ValenciaDivClean::Tags::TildeS<>>(), false);
  result.add_vector(first_component<ValenciaDivClean::Tags::TildeB<>>(), true);
  result.add_scalar(first_component<ValenciaDivClean::Tags::TildePhi>());
  return result;
}

evolution::dg::dg_patch::DeviceShellFilter make_device_shell_filter(
    const Kokkos::DefaultExecutionSpace& exec,
    const Filters::SphericalShell<FilterTags>& filter, const Mesh<3>& mesh,
    const std::vector<Direction<3>>& face_directions, std::vector<size_t> slots,
    const size_t number_of_elements) {
  return evolution::dg::dg_patch::make_device_shell_filter(
      exec, filter, mesh, face_directions, std::move(slots), number_of_elements,
      shell_filter_pieces());
}
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
