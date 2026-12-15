// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/DgPatch/GeometryKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cstddef>
#include <type_traits>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/InertialGeometryKokkos.hpp"
#include "Domain/Tags.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::dg::dg_patch {
namespace {
// The components of the `Tag` in a batch of the `Tags`
template <typename Tag, typename... Tags>
Kokkos::pair<size_t, size_t> components_of(tmpl::list<Tags...> /*meta*/) {
  size_t first = 0;
  bool before = true;
  ((before = before and not std::is_same_v<Tags, Tag>,
    first += before ? Tags::type::size() : 0),
   ...);
  return {first, first + Tag::type::size()};
}
}  // namespace

Geometry::Geometry(const Kokkos::DefaultExecutionSpace& exec,
                   const std::vector<ElementMap<3, Frame::Grid>>& element_maps,
                   const Mesh<3>& mesh)
    : mesh_(mesh),
      divergence_(mesh,
                  divergence_components<
                      tmpl::list<::domain::Tags::MeshVelocityTensor<3>>>()) {
  const size_t number_of_points = mesh.number_of_grid_points();
  const size_t number_of_elements = element_maps.size();
  // As the compute tags of an element on the host
  PatchVariables<::domain::logical_to_grid_geometry_tags<3>, Kokkos::HostSpace>
      host_logical_to_grid{number_of_points, number_of_elements,
                           PatchLayout::ElementMajor};
  const auto logical_coordinates = ::logical_coordinates(mesh);
  for (size_t slot = 0; slot < number_of_elements; ++slot) {
    Variables<::domain::logical_to_grid_geometry_tags<3>> element{};
    set_data_ref_to_element(make_not_null(&element), host_logical_to_grid,
                            slot);
    get<::domain::Tags::Coordinates<3, Frame::Grid>>(element) =
        element_maps[slot](logical_coordinates);
    get<::domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Grid>>(
        element) = element_maps[slot].inv_jacobian(logical_coordinates);
  }
  logical_to_grid_ = PatchVariables<::domain::logical_to_grid_geometry_tags<3>>{
      exec, number_of_points, number_of_elements};
  deep_copy(exec, make_not_null(&logical_to_grid_), host_logical_to_grid);
  inertial_ = PatchVariables<::domain::inertial_geometry_tags<3, true>>{
      exec, number_of_points, number_of_elements};
  div_mesh_velocity_ = PatchVariables<tmpl::list<Tags::DivMeshVelocity>>{
      exec, number_of_points, number_of_elements};
  Kokkos::deep_copy(exec, div_mesh_velocity_.view(), 0.0);
  // The host batch is freed when this returns
  exec.fence("evolution::dg::dg_patch::Geometry");
}

void Geometry::update(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<const ::domain::CoordinateMaps::DeviceMap<3>*>&
        grid_to_inertial,
    const bool mesh_is_moving) {
  ::domain::inertial_geometry_on_device<true>(
      exec, make_not_null(&inertial_), logical_to_grid_, grid_to_inertial);
  if (mesh_is_moving) {
    using tags = ::domain::inertial_geometry_tags<3, true>;
    divergence_.apply(
        exec, div_mesh_velocity_.view(),
        Kokkos::subview(
            inertial_.view(), Kokkos::ALL(),
            components_of<::domain::Tags::MeshVelocityTensor<3>>(tags{}),
            Kokkos::ALL()),
        Kokkos::subview(inertial_.view(), Kokkos::ALL(),
                        components_of<::domain::Tags::InverseJacobian<
                            3, Frame::ElementLogical, Frame::Inertial>>(tags{}),
                        Kokkos::ALL()));
  }
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
