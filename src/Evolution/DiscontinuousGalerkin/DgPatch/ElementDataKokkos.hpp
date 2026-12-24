// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <vector>

#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/DgPatchElementsKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace evolution::dg::dg_patch {
/// The quadrature weight of each grid point of the `mesh`, as
/// `definite_integral` integrates on the mesh (with which the elements compute
/// their volume), in device memory allocated on `exec`
Kokkos::View<double*> observation_weights(
    const Kokkos::DefaultExecutionSpace& exec, const Mesh<3>& mesh);

/*!
 * \brief A batch of the `data` of the elements of a DG patch with the
 * `elements` (in slot order) on the device, as the patch stores its batches
 * (see `PatchMeshes`), copied on `exec`, which is fenced.
 */
template <typename TagsList>
PatchVariables<TagsList> batch_from_elements(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const std::vector<Variables<TagsList>>& data) {
  const size_t number_of_elements = elements.number_of_elements();
  const auto& meshes = elements.meshes();
  const size_t number_of_points = meshes.buffer_points();
  const size_t number_of_batch_elements = meshes.buffer_elements();
  if (data.size() != number_of_elements) {
    ERROR("Got the data of " << data.size() << " elements, but the patch has "
                             << number_of_elements);
  }
  const ElementMajorPatchVariables<TagsList, Kokkos::HostSpace> host_batch{
      Kokkos::DefaultHostExecutionSpace{}, number_of_points,
      number_of_batch_elements};
  if (elements.has_several_meshes()) {
    // Each element's points at its offset among all points
    const auto& host_view = host_batch.view();
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      const size_t offset = meshes.offset(slot);
      size_t component = 0;
      tmpl::for_each<TagsList>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        for (const auto& tensor_component : get<Tag>(data[slot])) {
          for (size_t i = 0; i < tensor_component.size(); ++i) {
            host_view(offset + i, component, 0) = tensor_component[i];
          }
          ++component;
        }
      });
    }
  } else {
    for (size_t slot = 0; slot < number_of_elements; ++slot) {
      Variables<TagsList> element{};
      set_data_ref_to_element(make_not_null(&element), host_batch, slot);
      element.assign_subset(data[slot]);
    }
  }
  PatchVariables<TagsList> result{exec, number_of_points,
                                  number_of_batch_elements};
  deep_copy(exec, make_not_null(&result), host_batch);
  // The host batch must stay valid until the copy is done
  exec.fence("evolution::dg::dg_patch::batch_from_elements");
  return result;
}

/// The `ElementVariables` (a `tuples::TaggedTuple` of `Variables` tags) of
/// each element of a DG patch with the `elements`, without values (with the
/// right sizes)
template <typename ElementVariables>
std::vector<ElementVariables> element_variables_without_values(
    const DgPatchElements& elements) {
  std::vector<ElementVariables> result(elements.number_of_elements());
  for (size_t slot = 0; slot < result.size(); ++slot) {
    tmpl::for_each<typename ElementVariables::tags_list>(
        [&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          get<Tag>(result[slot])
              .initialize(elements.slot_meshes()[slot].number_of_grid_points());
        });
  }
  return result;
}

/*!
 * \brief The `ElementVariables` (a `tuples::TaggedTuple` of `Variables` tags)
 * of each element of a DG patch with the `elements`, from the `host_batches`
 * (`ElementMajorPatchVariables` in host memory of the patch's batches, one for
 * each tag of the `ElementVariables`, in order).
 *
 * \details With one mesh the `Variables` refer to the data of the host
 * batches, with several meshes they are copies of each element's points.
 */
template <typename ElementVariables, typename... HostBatches>
std::vector<ElementVariables> element_variables_from_batches(
    const DgPatchElements& elements, const HostBatches&... host_batches) {
  using tags = typename ElementVariables::tags_list;
  static_assert(tmpl::size<tags>::value == sizeof...(HostBatches),
                "One host batch for each variables tag");
  std::vector<ElementVariables> result(elements.number_of_elements());
  const auto& meshes = elements.meshes();
  for (size_t slot = 0; slot < result.size(); ++slot) {
    [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
      (
          [&]<typename Host>(const auto vars, const Host& host) {
            if (elements.has_several_meshes()) {
              // A copy of the element's points at its offset among all points
              const size_t points =
                  meshes.slot_mesh(slot).number_of_grid_points();
              const size_t offset = meshes.offset(slot);
              vars->initialize(points);
              const auto& view = host.view();
              double* const data = vars->data();
              for (size_t c = 0; c < view.extent(1); ++c) {
                for (size_t i = 0; i < points; ++i) {
                  gsl::at(gsl::span<double>{data, vars->size()},
                          c * points + i) = view(offset + i, c, 0);
                }
              }
            } else {
              set_data_ref_to_element(vars, host, slot);
            }
          }(make_not_null(&get<tmpl::at_c<tags, Is>>(result[slot])),
            host_batches),
          ...);
    }(std::make_index_sequence<sizeof...(HostBatches)>{});
  }
  return result;
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
