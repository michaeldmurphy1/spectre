// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/DiscontinuousGalerkin/DgPatch/BoundaryFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/BoundaryConditionsImpl.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/NormalCovectorAndMagnitude.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/PackageDataImpl.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/PrettyType.hpp"

namespace evolution::dg::dg_patch {
namespace BoundaryFaces_detail {
// The points of a face that `BoundaryFaces::apply()` processes at once: the
// face's direction, its index among the faces in that direction, and the first
// point and number of points
struct PointsChunk {
  size_t face = 0;
  size_t k = 0;
  size_t first = 0;
  size_t size = 0;
};
// The most points of a face that `BoundaryFaces::apply()` processes at once,
// on one PE
constexpr size_t points_per_chunk = 32;

// Copies `size` points of each component of `source`, starting at the point
// `source_first`, into `destination`, starting at its point
// `destination_first`
template <typename Tags>
void copy_points(const gsl::not_null<Variables<Tags>*> destination,
                 const size_t destination_first, const Variables<Tags>& source,
                 const size_t source_first, const size_t size) {
  const size_t destination_points = destination->number_of_grid_points();
  const size_t source_points = source.number_of_grid_points();
  ASSERT(destination_first + size <= destination_points and
             source_first + size <= source_points,
         "Can't copy " << size << " points from the point " << source_first
                       << " of " << source_points << " to the point "
                       << destination_first << " of " << destination_points);
  const gsl::span<const double> from{source.data(), source.size()};
  const gsl::span<double> to{destination->data(), destination->size()};
  for (size_t c = 0; c < Variables<Tags>::number_of_independent_components;
       ++c) {
    for (size_t i = 0; i < size; ++i) {
      to[c * destination_points + destination_first + i] =
          from[c * source_points + source_first + i];
    }
  }
}

// Calls `f(tmpl::type_<Condition>{})` with the `Condition` at `index` in the
// `Conditions`
template <typename... Conditions, typename F>
void with_condition_type(tmpl::list<Conditions...> /*meta*/, const size_t index,
                         F&& f) {
  size_t i = 0;
  (((i++ == index) ? f(tmpl::type_<Conditions>{}) : void()), ...);
}
}  // namespace BoundaryFaces_detail

template <typename Policy>
BoundaryFaces<Policy>::BoundaryFaces(
    const Kokkos::DefaultExecutionSpace& exec, const DgPatchElements& elements,
    const ExternalBoundaryConditions& external_boundary_conditions)
    : face_directions_(elements.face_directions()) {
  const auto& meshes = elements.meshes();
  if (meshes.has_several_meshes()) {
    element_extents_ = meshes.device_tables().extents;
    offsets_ = meshes.device_tables().offsets;
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(face_points_of_slots_, d) = meshes.device_tables().face_points[d];
    }
  } else {
    volume_extents_ = meshes.mesh(0).extents();
  }
  // The conditions of the faces, and their index in `boundary_conditions`
  std::vector<size_t> types{};
  for (const auto& [slot, face] : elements.boundary_faces()) {
    const ElementId<3>& id = elements.elements()[slot].id();
    const Direction<3>& direction = face_directions_[face];
    const auto& condition =
        *external_boundary_conditions.at(id.block_id()).at(direction);
    std::optional<size_t> type{};
    size_t index = 0;
    tmpl::for_each<boundary_conditions>(
        [&condition, &type,
         &index]<typename Condition>(tmpl::type_<Condition> /*meta*/) {
          if (typeid(condition) == typeid(Condition)) {
            type = index;
          }
          ++index;
        });
    if (not type.has_value()) {
      ERROR("DG patches don't support the boundary condition "
            << pretty_type::get_runtime_type_name(condition)
            << " of the element " << id << " in the direction " << direction);
    }
    types.push_back(*type);
    conditions_.push_back(condition.get_clone());
  }
  const size_t number_of_faces = face_directions_.size();
  slots_.resize(number_of_faces);
  masks_.resize(number_of_faces);
  has_ghost_faces_.resize(number_of_faces, false);
  conditions_in_direction_.resize(number_of_faces);
  condition_types_.resize(number_of_faces);
  element_ids_.resize(number_of_faces);
  inputs_.resize(number_of_faces);
  exterior_.resize(number_of_faces);
  dt_corrections_.resize(number_of_faces);
  face_points_.resize(number_of_faces);
  for (size_t face = 0; face < number_of_faces; ++face) {
    const auto& in_direction = elements.boundary_faces_in_direction(face);
    if (in_direction.faces.empty()) {
      continue;
    }
    slots_[face] = in_direction.slots;
    masks_[face] =
        Kokkos::View<bool*>{Kokkos::view_alloc(exec, "BoundaryFaces mask"),
                            elements.number_of_elements()};
    const auto host_mask = Kokkos::create_mirror_view(masks_[face]);
    for (size_t slot = 0; slot < host_mask.extent(0); ++slot) {
      host_mask(slot) = false;
    }
    for (const size_t b : in_direction.faces) {
      conditions_in_direction_[face].push_back(conditions_[b].get());
      condition_types_[face].push_back(types[b]);
      const size_t slot = elements.boundary_faces()[b].first;
      element_ids_[face].push_back(elements.elements()[slot].id());
      face_points_[face].push_back(
          meshes.face_points(face_directions_[face].dimension(), slot));
      // Only faces with ghost conditions have boundary terms
      BoundaryFaces_detail::with_condition_type(
          boundary_conditions{}, types[b],
          [this, face, &host_mask,
           slot]<typename Condition>(tmpl::type_<Condition> /*meta*/) {
            if constexpr (BoundaryFaces_detail::has_ghost_conditions(
                              tmpl::list<Condition>{})) {
              host_mask(slot) = true;
              has_ghost_faces_[face] = true;
            } else {
              (void)this, (void)face, (void)host_mask, (void)slot;
            }
          });
    }
    Kokkos::deep_copy(exec, masks_[face], host_mask);
    exec.fence("BoundaryFaces");
    // Padded to the most points of a face in the dimension, as the patch's
    // faces (see `evolution::dg::dg_patch::PatchMeshes`)
    const size_t number_of_face_points =
        meshes.face_points(face_directions_[face].dimension());
    const size_t faces_in_direction = in_direction.faces.size();
    // The host applies the boundary conditions face by face, so the data of
    // each face is contiguous. The corrections of faces without time
    // derivative conditions stay zero.
    inputs_[face] = ElementMajorPatchVariables<input_tags, PinnedSpace>{
        exec, number_of_face_points, faces_in_direction};
    exterior_[face] =
        ElementMajorPatchVariables<packaged_data_tags, PinnedSpace>{
            exec, number_of_face_points, faces_in_direction};
    dt_corrections_[face] = ElementMajorPatchVariables<dt_tags, PinnedSpace>{
        exec, number_of_face_points, faces_in_direction};
    Kokkos::deep_copy(exec, dt_corrections_[face].view(), 0.0);
    exec.fence("BoundaryFaces");
  }
}

template <typename Policy>
BoundaryFaces_detail::VolumePoints BoundaryFaces<Policy>::volume_points(
    const size_t face) const {
  return BoundaryFaces_detail::make_volume_points(
      volume_extents_, element_extents_, offsets_, face_points_of_slots_,
      face_directions_[face]);
}

template <typename Policy>
void BoundaryFaces<Policy>::add_dt_corrections(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& dt_vars) const {
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    if (conditions_in_direction_[face].empty()) {
      continue;
    }
    const auto corrections = dt_corrections_[face].view();
    const auto slots = slots_[face];
    const BoundaryFaces_detail::VolumePoints points = volume_points(face);
    const bool points_as_elements =
        points.several_meshes() and dt_vars.extent(0) == 1;
    ASSERT(dt_vars.extent(1) == corrections.extent(1),
           "The time derivatives have " << dt_vars.extent(1)
                                        << " components instead of "
                                        << corrections.extent(1));
    Kokkos::parallel_for(
        "evolution::dg::dg_patch::BoundaryFaces::add_dt_corrections",
        Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
            exec, {0, 0, 0},
            {corrections.extent(0), corrections.extent(1), slots.extent(0)}),
        KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t k) {
          if (not points.on_face(f, slots(k))) {
            return;
          }
          const auto [point, element] = points(f, slots(k), points_as_elements);
          dt_vars(point, c, element) += corrections(f, c, k);
        });
  }
}

template <typename Policy>
void BoundaryFaces<Policy>::zero_corrections(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
    const size_t face) const {
  if (conditions_in_direction_[face].empty()) {
    return;
  }
  const auto slots = slots_[face];
  Kokkos::parallel_for(
      "evolution::dg::dg_patch::BoundaryFaces::zero_corrections",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {corrections.extent(0), corrections.extent(1), slots.extent(0)}),
      KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t k) {
        corrections(f, c, slots(k)) = 0.0;
      });
}

template <typename Policy>
void BoundaryFaces<Policy>::apply(const BoundaryCorrection& boundary_correction,
                                  const Arguments& arguments, const double time,
                                  const bool mesh_is_moving) {
  // The boundary conditions are pointwise, so the points of the faces are
  // processed in chunks, independently, on the PEs of the node that are idle
  // (a patch can have few faces on external boundaries, e.g. that of the
  // outermost spherical shell)
  std::vector<BoundaryFaces_detail::PointsChunk> chunks{};
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    for (size_t k = 0; k < conditions_in_direction_[face].size(); ++k) {
      const size_t number_of_points = face_points_[face][k];
      for (size_t first = 0; first < number_of_points;
           first += BoundaryFaces_detail::points_per_chunk) {
        chunks.push_back(
            {.face = face,
             .k = k,
             .first = first,
             .size = std::min(BoundaryFaces_detail::points_per_chunk,
                              number_of_points - first)});
      }
    }
  }
  Parallel::parallel_for_on_node(chunks.size(), [&](const size_t c) {
    const size_t face = chunks[c].face;
    const size_t k = chunks[c].k;
    BoundaryFaces_detail::with_condition_type(
        boundary_conditions{}, condition_types_[face][k],
        [&]<typename Condition>(tmpl::type_<Condition> /*meta*/) {
          apply_condition(
              static_cast<const Condition&>(*conditions_in_direction_[face][k]),
              boundary_correction, arguments, time, mesh_is_moving, face, k,
              chunks[c].first, chunks[c].size);
        });
  });
}

template <typename Policy>
template <typename Condition>
void BoundaryFaces<Policy>::apply_condition(
    const Condition& condition, const BoundaryCorrection& boundary_correction,
    const Arguments& arguments, const double time, const bool mesh_is_moving,
    const size_t face, const size_t k, const size_t first,
    const size_t number_of_points) {
  namespace detail = evolution::dg::Actions::detail;
  using BcType = evolution::BoundaryConditions::Type;
  constexpr bool has_prims = System::has_primitive_and_conservative_vars;
  using variables_tags = typename System::variables_tag::tags_list;
  using flux_variables = typename System::flux_variables;
  using fluxes_tags = db::wrap_tags_in<::Tags::Flux, flux_variables,
                                       tmpl::size_t<3>, Frame::Inertial>;
  using inverse_spatial_metric_tag =
      typename System::inverse_spatial_metric_tag;
  static_assert(detail::has_inverse_spatial_metric_tag_v<System>);
  static_assert(
      std::is_same_v<dt_tags, db::wrap_tags_in<::Tags::dt, variables_tags>>,
      "The time derivative corrections are written to a batch of "
      "the time derivatives of the system's variables");
  constexpr bool uses_ghost_condition =
      Condition::bc_type == BcType::Ghost or
      Condition::bc_type == BcType::GhostAndTimeDerivative;
  constexpr bool uses_time_derivative_condition =
      Condition::bc_type == BcType::TimeDerivative or
      Condition::bc_type == BcType::GhostAndTimeDerivative;
  using gridless_tags = typename Condition::dg_gridless_tags;
  static_assert(std::is_same_v<gridless_tags, tmpl::list<>> or
                    std::is_same_v<gridless_tags, tmpl::list<::Tags::Time>>,
                "DG patches only pass the time to boundary conditions");
  // As `apply_boundary_condition_on_face`
  using bcondition_interior_tags = tmpl::append<
      tmpl::list<detail::NormalVector<3>>,
      typename Condition::dg_interior_evolved_variables_tags,
      detail::boundary_condition_primitive_tags<has_prims, Condition>,
      typename Condition::dg_interior_temporary_tags,
      detail::get_dt_vars_from_boundary_condition<Condition>,
      detail::get_deriv_vars_from_boundary_condition<Condition>>;
  using interior_tags = tmpl::remove_duplicates<
      tmpl::append<bcondition_interior_tags,
                   tmpl::list<inverse_spatial_metric_tag,
                              detail::OneOverNormalVectorMagnitude>>>;

  const Direction<3>& direction = face_directions_[face];
  Variables<input_tags> face_inputs{};
  Variables<dt_tags> face_dt_correction{};
  Variables<packaged_data_tags> face_exterior_packaged_data{};
  set_data_ref_to_element(make_not_null(&face_inputs), inputs_[face], k);
  set_data_ref_to_element(make_not_null(&face_dt_correction),
                          dt_corrections_[face], k);
  set_data_ref_to_element(make_not_null(&face_exterior_packaged_data),
                          exterior_[face], k);
  // The chunk's points
  Variables<input_tags> inputs{number_of_points};
  BoundaryFaces_detail::copy_points(make_not_null(&inputs), 0, face_inputs,
                                    first, number_of_points);
  Variables<interior_tags> interior{number_of_points};
  Scalar<DataVector> magnitude_of_normal{number_of_points};
  tnsr::i<DataVector, 3> unnormalized_normal_covector{number_of_points};
  tnsr::i<DataVector, 3> normal_covector{number_of_points};
  // The interior data on the face, and the temporaries that the device
  // doesn't keep, as the host computes them in the volume
  tmpl::for_each<interior_tags>(
      [&inputs, &interior]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        if constexpr (tmpl::list_contains_v<input_tags, Tag>) {
          get<Tag>(interior) = get<Tag>(inputs);
        }
      });
  Policy::interior_temporaries(make_not_null(&interior), inputs, arguments);

  // The unit normal covector and normal vector, as the host normalizes them
  const auto& inverse_jacobian =
      get<::domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                          Frame::Inertial>>(inputs);
  for (size_t i = 0; i < 3; ++i) {
    unnormalized_normal_covector.get(i) =
        inverse_jacobian.get(direction.dimension(), i);
    if (const double sign = direction.sign(); sign != 1.0) {
      unnormalized_normal_covector.get(i) *= sign;
    }
  }
  detail::unit_normal_vector_and_covector_and_magnitude_impl<System>(
      make_not_null(&magnitude_of_normal), make_not_null(&normal_covector),
      make_not_null(&interior), unnormalized_normal_covector);
  std::optional<tnsr::I<DataVector, 3>> face_mesh_velocity{};
  if (mesh_is_moving) {
    face_mesh_velocity = get<::domain::Tags::MeshVelocityTensor<3>>(inputs);
  }

  const auto report = [this, &direction, face,
                       k](const std::optional<std::string>& message) {
    if (message.has_value()) {
      ERROR(*message << "\n\nIn element:" << element_ids_[face][k]
                     << "\nIn direction: " << direction);
    }
  };
  // As `apply_boundary_condition_impl`, with the `dg_gridless_tags`
  const auto apply_impl = [&interior, time](const auto& apply_bc) {
    if constexpr (std::is_same_v<gridless_tags, tmpl::list<>>) {
      (void)time;
      return detail::apply_boundary_condition_impl(apply_bc, interior,
                                                   bcondition_interior_tags{});
    } else {
      return detail::apply_boundary_condition_impl(
          apply_bc, interior, bcondition_interior_tags{}, time);
    }
  };

  if constexpr (Condition::bc_type == BcType::DemandOutgoingCharSpeeds) {
    // Only checks that all characteristic speeds are directed out of the
    // element
    (void)boundary_correction;
    report(apply_impl([&](const auto&... face_and_volume_args) {
      return condition.dg_demand_outgoing_char_speeds(
          face_mesh_velocity, normal_covector, face_and_volume_args...);
    }));
    return;
  }

  // The corrections of the time derivatives
  if constexpr (uses_time_derivative_condition) {
    Variables<dt_tags> dt_correction{number_of_points};
    tmpl::as_pack<variables_tags>(
        [&]<typename... EvolvedTags>(tmpl::type_<EvolvedTags>... /*meta*/) {
          report(apply_impl([&](const auto&... interior_face_and_volume_args) {
            return condition.dg_time_derivative(
                make_not_null(&get<::Tags::dt<EvolvedTags>>(dt_correction))...,
                face_mesh_velocity, normal_covector,
                interior_face_and_volume_args...);
          }));
        });
    BoundaryFaces_detail::copy_points(make_not_null(&face_dt_correction), first,
                                      dt_correction, 0, number_of_points);
  }

  // The ghost state
  if constexpr (uses_ghost_condition) {
    using correction_temp_tags =
        typename BoundaryCorrection::dg_package_data_temporary_tags;
    using correction_prim_tags =
        detail::boundary_correction_primitive_tags<has_prims,
                                                   BoundaryCorrection>;
    using exterior_tags = tmpl::remove_duplicates<tmpl::append<
        variables_tags, fluxes_tags, correction_temp_tags, correction_prim_tags,
        tmpl::list<
            inverse_spatial_metric_tag, detail::OneOverNormalVectorMagnitude,
            detail::NormalVector<3>, evolution::dg::Tags::NormalCovector<3>>>>;
    // As `ComputeTimeDerivative` passes them to
    // `apply_boundary_condition_on_face`
    using package_input_tags = tmpl::remove_duplicates<
        tmpl::append<variables_tags, fluxes_tags, correction_temp_tags,
                     typename detail::get_primitive_vars<has_prims>::template f<
                         BoundaryCorrection>>>;
    using dg_package_data_projected_tags =
        tmpl::append<variables_tags, fluxes_tags, correction_temp_tags,
                     correction_prim_tags>;
    Variables<exterior_tags> exterior{number_of_points};
    Variables<packaged_data_tags> exterior_packaged_data{number_of_points};
    tmpl::as_pack<package_input_tags>(
        [&]<typename... InputTags>(tmpl::type_<InputTags>... /*meta*/) {
          report(apply_impl([&](const auto&... interior_face_and_volume_args) {
            return condition.dg_ghost(
                make_not_null(&get<InputTags>(exterior))...,
                make_not_null(&get<inverse_spatial_metric_tag>(exterior)),
                face_mesh_velocity, normal_covector,
                interior_face_and_volume_args...);
          }));
        });
    // The mesh velocity is subtracted from the exterior fluxes
    if (face_mesh_velocity.has_value()) {
      tmpl::for_each<flux_variables>([&face_mesh_velocity,
                                      &exterior]<typename VarTag>(
                                         tmpl::type_<VarTag> /*meta*/) {
        using flux_tag = db::add_tag_prefix<::Tags::Flux, VarTag,
                                            tmpl::size_t<3>, Frame::Inertial>;
        auto& flux = get<flux_tag>(exterior);
        const auto& var = get<VarTag>(exterior);
        for (size_t storage_index = 0; storage_index < flux.size();
             ++storage_index) {
          const auto flux_index = flux.get_tensor_index(storage_index);
          flux[storage_index] -=
              var.get(all_but_specified_element_of(flux_index, 0)) *
              face_mesh_velocity->get(gsl::at(flux_index, 0));
        }
      });
    }
    // The reversed normal, normalized with the exterior inverse spatial
    // metric
    auto& exterior_normal_covector =
        get<evolution::dg::Tags::NormalCovector<3>>(exterior);
    auto& exterior_normal_vector = get<detail::NormalVector<3>>(exterior);
    const auto& exterior_inverse_spatial_metric =
        get<inverse_spatial_metric_tag>(exterior);
    for (size_t i = 0; i < 3; ++i) {
      exterior_normal_covector.get(i) = -normal_covector.get(i);
    }
    for (size_t i = 0; i < 3; ++i) {
      exterior_normal_vector.get(i) = get<0>(exterior_normal_covector) *
                                      exterior_inverse_spatial_metric.get(i, 0);
      for (size_t j = 1; j < 3; ++j) {
        exterior_normal_vector.get(i) +=
            exterior_normal_covector.get(j) *
            exterior_inverse_spatial_metric.get(i, j);
      }
    }
    Scalar<DataVector>& magnitude =
        get<detail::OneOverNormalVectorMagnitude>(exterior);
    dot_product(make_not_null(&magnitude), exterior_normal_covector,
                exterior_normal_vector);
    get(magnitude) = sqrt(get(magnitude));
    for (size_t i = 0; i < 3; ++i) {
      exterior_normal_covector.get(i) /= get(magnitude);
      exterior_normal_vector.get(i) /= get(magnitude);
    }
    std::apply(
        [&](const auto&... package_data_arguments) {
          detail::dg_package_data<System>(
              make_not_null(&exterior_packaged_data), boundary_correction,
              exterior, exterior_normal_covector, face_mesh_velocity,
              dg_package_data_projected_tags{}, package_data_arguments...);
        },
        Policy::package_data_arguments(arguments));
    BoundaryFaces_detail::copy_points(
        make_not_null(&face_exterior_packaged_data), first,
        exterior_packaged_data, 0, number_of_points);
  } else {
    (void)boundary_correction;
  }
}
}  // namespace evolution::dg::dg_patch
#endif  // SPECTRE_KOKKOS
