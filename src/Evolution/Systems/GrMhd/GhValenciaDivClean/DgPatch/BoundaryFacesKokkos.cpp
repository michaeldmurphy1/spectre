// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/BoundaryFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/BoundaryConditionsImpl.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/NormalCovectorAndMagnitude.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/PackageDataImpl.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Constraints.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FdPatch/PatchKokkos.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "PointwiseFunctions/GeneralRelativity/InverseSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeNormalVector.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
// The index of the first component of `Tag` in the `Tags`
template <typename Tag, typename... Tags>
constexpr size_t first_component(tmpl::list<Tags...> /*meta*/) {
  static_assert((std::is_same_v<Tag, Tags> or ...), "The tag isn't listed");
  size_t result = 0;
  bool found = false;
  ((found = found or std::is_same_v<Tag, Tags>,
    result += found ? 0 : Tags::type::size()),
   ...);
  return result;
}

// Whether the `Copied` tags are contiguous in the `AllTags`, in order
template <typename... Copied, typename AllTags>
constexpr bool contiguous(tmpl::list<Copied...> /*meta*/, AllTags all_tags) {
  size_t expected =
      first_component<tmpl::front<tmpl::list<Copied...>>>(all_tags);
  bool result = true;
  ((result = result and first_component<Copied>(all_tags) == expected,
    expected += Copied::type::size()),
   ...);
  return result;
}

template <typename... Copied>
constexpr size_t number_of_components(tmpl::list<Copied...> /*meta*/) {
  return (Copied::type::size() + ...);
}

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

// The volume point (grid point and element in the volume batches) of the point
// `f` of the face in `dimension` (on the `upper` side) of the element in
// `slot`: with one mesh (`offsets` empty) of the `extents`, else of the
// `element_extents` of the slot, among the grid points of all elements
// starting at `offsets(slot)`, whose faces have `face_points(slot)` points.
// With several meshes, a batch of all grid points is either one element of
// them or one grid point per element (`points_as_elements`, see
// `evolution::dg::dg_patch::PatchMeshes::points_as_elements()`).
struct VolumePoints {
  KOKKOS_FUNCTION bool several_meshes() const { return offsets.extent(0) > 0; }
  // Whether the point `f` is a point of the slot's face (not padding)
  KOKKOS_FUNCTION bool on_face(const size_t f, const size_t slot) const {
    return not several_meshes() or f < face_points(slot);
  }
  KOKKOS_FUNCTION Kokkos::pair<size_t, size_t> operator()(
      const size_t f, const size_t slot,
      const bool points_as_elements = false) const {
    if (not several_meshes()) {
      return {::dg::volume_point_on_face(extents, dimension, upper, f), slot};
    }
    const size_t point =
        offsets(slot) +
        ::dg::volume_point_on_face(element_extents(slot), dimension, upper, f);
    return points_as_elements ? Kokkos::pair<size_t, size_t>{0, point}
                              : Kokkos::pair<size_t, size_t>{point, 0};
  }

  Index<3> extents{};
  Kokkos::View<const Kokkos::Array<size_t, 3>*> element_extents{};
  Kokkos::View<const size_t*> offsets{};
  Kokkos::View<const size_t*> face_points{};
  size_t dimension = 0;
  bool upper = false;
};

VolumePoints make_volume_points(
    const Index<3>& extents,
    const Kokkos::View<const Kokkos::Array<size_t, 3>*>& element_extents,
    const Kokkos::View<const size_t*>& offsets,
    const std::array<Kokkos::View<const size_t*>, 3>& face_points,
    const Direction<3>& direction) {
  return VolumePoints{
      .extents = extents,
      .element_extents = element_extents,
      .offsets = offsets,
      .face_points = gsl::at(face_points, direction.dimension()),
      .dimension = direction.dimension(),
      .upper = direction.side() == Side::Upper};
}

// Enqueue copying the components of the `CopiedTags` (contiguous in the
// `VolumeTags` and the `FaceTags`) of the elements in the `slots` at the
// points of their faces from the `volume` batch to the `faces` batch
template <typename CopiedTags, typename VolumeTags, typename FaceTags,
          typename FaceView, typename VolumeView>
void gather_tags(const Kokkos::DefaultExecutionSpace& exec,
                 const FaceView& faces, const VolumeView& volume,
                 const VolumePoints& volume_points,
                 const Kokkos::View<size_t*>& slots) {
  static_assert(contiguous(CopiedTags{}, VolumeTags{}) and
                    contiguous(CopiedTags{}, FaceTags{}),
                "The copied tags must be contiguous in both batches");
  constexpr size_t volume_first =
      first_component<tmpl::front<CopiedTags>>(VolumeTags{});
  constexpr size_t face_first =
      first_component<tmpl::front<CopiedTags>>(FaceTags{});
  const bool points_as_elements =
      volume_points.several_meshes() and volume.extent(0) == 1;
  Kokkos::parallel_for(
      "grmhd::GhValenciaDivClean::dg_patch::BoundaryFaces::gather",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {faces.extent(0), number_of_components(CopiedTags{}),
           slots.extent(0)}),
      KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t k) {
        if (not volume_points.on_face(f, slots(k))) {
          return;
        }
        const auto [point, element] =
            volume_points(f, slots(k), points_as_elements);
        faces(f, face_first + c, k) = volume(point, volume_first + c, element);
      });
}
}  // namespace

BoundaryFaces::BoundaryFaces(
    const Kokkos::DefaultExecutionSpace& exec,
    const evolution::dg::dg_patch::DgPatchElements& elements,
    std::vector<std::unique_ptr<BoundaryCondition>> conditions)
    : face_directions_(elements.face_directions()),
      conditions_(std::move(conditions)) {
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
  if (conditions_.size() != elements.boundary_faces().size()) {
    ERROR("Got " << conditions_.size() << " boundary conditions for "
                 << elements.boundary_faces().size() << " boundary faces");
  }
  const size_t number_of_faces = face_directions_.size();
  slots_.resize(number_of_faces);
  masks_.resize(number_of_faces);
  conditions_in_direction_.resize(number_of_faces);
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
      if (conditions_[b] == nullptr) {
        ERROR("No boundary condition for the boundary face " << b);
      }
      conditions_in_direction_[face].push_back(conditions_[b].get());
      const size_t slot = elements.boundary_faces()[b].first;
      element_ids_[face].push_back(elements.elements()[slot].id());
      face_points_[face].push_back(
          meshes.face_points(face_directions_[face].dimension(), slot));
      host_mask(slot) = true;
    }
    Kokkos::deep_copy(exec, masks_[face], host_mask);
    exec.fence("BoundaryFaces");
    // Padded to the most points of a face in the dimension, as the patch's
    // faces (see `evolution::dg::dg_patch::PatchMeshes`)
    const size_t number_of_face_points =
        meshes.face_points(face_directions_[face].dimension());
    const size_t faces_in_direction = in_direction.faces.size();
    // The host applies the boundary conditions face by face, so the data of
    // each face is contiguous
    inputs_[face] = ElementMajorPatchVariables<input_tags, PinnedSpace>{
        exec, number_of_face_points, faces_in_direction};
    exterior_[face] = ElementMajorPatchVariables<packaged_data_tags, PinnedSpace>{
        exec, number_of_face_points, faces_in_direction};
    dt_corrections_[face] =
        ElementMajorPatchVariables<subcell::dt_tags_on_device, PinnedSpace>{
            exec, number_of_face_points, faces_in_direction};
  }
}

void BoundaryFaces::gather(
    const Kokkos::DefaultExecutionSpace& exec,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const VolumeTermsOnDevice& volume_terms,
    const PatchVariables<subcell::dt_tags_on_device>& volume_dt,
    const PatchVariables<domain::inertial_geometry_tags<3, true>>& geometry) {
  using geometry_tags = domain::inertial_geometry_tags<3, true>;
  gauge_gathered_ = volume_terms.gauge().has_value();
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    if (conditions_in_direction_[face].empty()) {
      continue;
    }
    const auto& faces = inputs_[face].view();
    const VolumePoints volume_points =
        make_volume_points(volume_extents_, element_extents_, offsets_,
                           face_points_of_slots_, face_directions_[face]);
    const auto& slots = slots_[face];
    gather_tags<subcell::gh_tags_on_device, subcell::evolved_tags_on_device,
                input_tags>(exec, faces, evolved_variables.view(),
                            volume_points, slots);
    gather_tags<hydro::grmhd_tags<DataVector>, hydro::grmhd_tags<DataVector>,
                input_tags>(exec, faces, primitives.view(), volume_points,
                            slots);
    gather_tags<
        tmpl::list<gh::Tags::ConstraintGamma1, gh::Tags::ConstraintGamma2>,
        VolumeTermsOnDevice::gamma_tags, input_tags>(
        exec, faces, volume_terms.gammas().view(), volume_points, slots);
    gather_tags<
        tmpl::list<gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
                   gr::Tags::InverseSpatialMetric<DataVector, 3>>,
        gh::TimeDerivativeOnDevice::cache_tags, input_tags>(
        exec, faces, volume_terms.gh_cache().view(), volume_points, slots);
    if (volume_terms.gauge().has_value()) {
      gather_tags<tmpl::list<gh::Tags::GaugeH<DataVector, 3>,
                             gh::Tags::SpacetimeDerivGaugeH<DataVector, 3>>,
                  gh::TimeDerivativeOnDevice::gauge_cache_tags, input_tags>(
          exec, faces, volume_terms.gh_gauge_cache().view(), volume_points,
          slots);
    }
    gather_tags<VolumeTermsOnDevice::deriv_tags,
                VolumeTermsOnDevice::deriv_tags, input_tags>(
        exec, faces, volume_terms.derivatives().view(), volume_points, slots);
    gather_tags<db::wrap_tags_in<::Tags::dt, subcell::gh_tags_on_device>,
                subcell::dt_tags_on_device, input_tags>(
        exec, faces, volume_dt.view(), volume_points, slots);
    gather_tags<tmpl::list<domain::Tags::Coordinates<3, Frame::Inertial>,
                           domain::Tags::InverseJacobian<
                               3, Frame::ElementLogical, Frame::Inertial>>,
                geometry_tags, input_tags>(exec, faces, geometry.view(),
                                           volume_points, slots);
    gather_tags<tmpl::list<domain::Tags::MeshVelocityTensor<3>>, geometry_tags,
                input_tags>(exec, faces, geometry.view(), volume_points, slots);
  }
}

void BoundaryFaces::add_dt_corrections(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& dt_vars) const {
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    if (conditions_in_direction_[face].empty()) {
      continue;
    }
    const auto corrections = dt_corrections_[face].view();
    const auto slots = slots_[face];
    const VolumePoints volume_points =
        make_volume_points(volume_extents_, element_extents_, offsets_,
                           face_points_of_slots_, face_directions_[face]);
    const bool points_as_elements =
        volume_points.several_meshes() and dt_vars.extent(0) == 1;
    ASSERT(dt_vars.extent(1) == corrections.extent(1),
           "The time derivatives have " << dt_vars.extent(1)
                                        << " components instead of "
                                        << corrections.extent(1));
    Kokkos::parallel_for(
        "grmhd::GhValenciaDivClean::dg_patch::BoundaryFaces::add_dt_"
        "corrections",
        Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
            exec, {0, 0, 0},
            {corrections.extent(0), corrections.extent(1), slots.extent(0)}),
        KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t k) {
          if (not volume_points.on_face(f, slots(k))) {
            return;
          }
          const auto [point, element] =
              volume_points(f, slots(k), points_as_elements);
          dt_vars(point, c, element) += corrections(f, c, k);
        });
  }
}

void BoundaryFaces::zero_corrections(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& corrections,
    const size_t face) const {
  if (conditions_in_direction_[face].empty()) {
    return;
  }
  const auto slots = slots_[face];
  Kokkos::parallel_for(
      "grmhd::GhValenciaDivClean::dg_patch::BoundaryFaces::zero_corrections",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {corrections.extent(0), corrections.extent(1), slots.extent(0)}),
      KOKKOS_LAMBDA(const size_t f, const size_t c, const size_t k) {
        corrections(f, c, slots(k)) = 0.0;
      });
}

void BoundaryFaces::apply(const BoundaryCorrectionOnDevice& boundary_correction,
                          const EquationOfState& equation_of_state,
                          const bool mesh_is_moving) {
  namespace detail = evolution::dg::Actions::detail;
  using System = patches::System;
  using variables_tags = typename System::variables_tag::tags_list;
  using flux_variables = typename System::flux_variables;
  using fluxes_tags = db::wrap_tags_in<::Tags::Flux, flux_variables,
                                       tmpl::size_t<3>, Frame::Inertial>;
  using inverse_spatial_metric_tag =
      typename System::inverse_spatial_metric_tag;
  static_assert(detail::has_inverse_spatial_metric_tag_v<System>);
  static_assert(std::is_same_v<subcell::evolved_tags_on_device, variables_tags>,
                "The time derivative corrections are written to a batch of "
                "the time derivatives of the system's variables");
  // As `apply_boundary_condition_on_face`
  using bcondition_interior_tags = tmpl::append<
      tmpl::list<detail::NormalVector<3>>,
      typename BoundaryCondition::dg_interior_evolved_variables_tags,
      detail::boundary_condition_primitive_tags<true, BoundaryCondition>,
      typename BoundaryCondition::dg_interior_temporary_tags,
      detail::get_dt_vars_from_boundary_condition<BoundaryCondition>,
      detail::get_deriv_vars_from_boundary_condition<BoundaryCondition>>;
  using interior_tags = tmpl::remove_duplicates<
      tmpl::append<bcondition_interior_tags,
                   tmpl::list<inverse_spatial_metric_tag,
                              detail::OneOverNormalVectorMagnitude>>>;
  using correction_temp_tags =
      typename BoundaryCorrectionOnDevice::dg_package_data_temporary_tags;
  using correction_prim_tags =
      detail::boundary_correction_primitive_tags<true,
                                                 BoundaryCorrectionOnDevice>;
  using exterior_tags = tmpl::remove_duplicates<tmpl::append<
      variables_tags, fluxes_tags, correction_temp_tags, correction_prim_tags,
      tmpl::list<inverse_spatial_metric_tag,
                 detail::OneOverNormalVectorMagnitude, detail::NormalVector<3>,
                 evolution::dg::Tags::NormalCovector<3>>>>;
  // As `ComputeTimeDerivative` passes them to
  // `apply_boundary_condition_on_face`
  using package_input_tags = tmpl::remove_duplicates<
      tmpl::append<variables_tags, fluxes_tags, correction_temp_tags,
                   typename detail::get_primitive_vars<true>::template f<
                       BoundaryCorrectionOnDevice>>>;
  using dg_package_data_projected_tags =
      tmpl::append<variables_tags, fluxes_tags, correction_temp_tags,
                   correction_prim_tags>;

  // The boundary conditions are pointwise, so the points of the faces are
  // processed in chunks, independently, on the PEs of the node that are idle
  // (a patch can have few faces on external boundaries, e.g. that of the
  // outermost spherical shell)
  std::vector<PointsChunk> chunks{};
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    for (size_t k = 0; k < conditions_in_direction_[face].size(); ++k) {
      const size_t number_of_points = face_points_[face][k];
      for (size_t first = 0; first < number_of_points;
           first += points_per_chunk) {
        chunks.push_back(
            {.face = face,
             .k = k,
             .first = first,
             .size = std::min(points_per_chunk, number_of_points - first)});
      }
    }
  }
  Parallel::parallel_for_on_node(chunks.size(), [&](const size_t c) {
    const size_t face = chunks[c].face;
    const size_t k = chunks[c].k;
    const size_t first = chunks[c].first;
    const size_t number_of_points = chunks[c].size;
    const BoundaryCondition& condition = *conditions_in_direction_[face][k];
    const Direction<3>& direction = face_directions_[face];
    Variables<input_tags> face_inputs{};
    Variables<subcell::dt_tags_on_device> face_dt_correction{};
    Variables<packaged_data_tags> face_exterior_packaged_data{};
    set_data_ref_to_element(make_not_null(&face_inputs), inputs_[face], k);
    set_data_ref_to_element(make_not_null(&face_dt_correction),
                            dt_corrections_[face], k);
    set_data_ref_to_element(make_not_null(&face_exterior_packaged_data),
                            exterior_[face], k);
    // The chunk's points
    Variables<input_tags> inputs{number_of_points};
    copy_points(make_not_null(&inputs), 0, face_inputs, first,
                number_of_points);
    Variables<interior_tags> interior{number_of_points};
    Variables<exterior_tags> exterior{number_of_points};
    Variables<subcell::dt_tags_on_device> dt_correction{number_of_points};
    Variables<packaged_data_tags> exterior_packaged_data{number_of_points};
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
    const auto& lapse = get<gr::Tags::Lapse<DataVector>>(inputs);
    const auto& shift = get<gr::Tags::Shift<DataVector, 3>>(inputs);
    gr::inverse_spacetime_metric(
        make_not_null(
            &get<gr::Tags::InverseSpacetimeMetric<DataVector, 3>>(interior)),
        lapse, shift,
        get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(inputs));
    gr::spacetime_normal_vector(
        make_not_null(
            &get<gr::Tags::SpacetimeNormalVector<DataVector, 3>>(interior)),
        lapse, shift);
    gh::three_index_constraint(
        make_not_null(
            &get<gh::Tags::ThreeIndexConstraint<DataVector, 3>>(interior)),
        get<::Tags::deriv<gr::Tags::SpacetimeMetric<DataVector, 3>,
                          tmpl::size_t<3>, Frame::Inertial>>(inputs),
        get<gh::Tags::Phi<DataVector, 3>>(inputs));
    // The harmonic gauge (otherwise they are gathered from the volume)
    if (not gauge_gathered_) {
      for (auto& component : get<gh::Tags::GaugeH<DataVector, 3>>(interior)) {
        component = 0.0;
      }
      for (auto& component :
           get<gh::Tags::SpacetimeDerivGaugeH<DataVector, 3>>(interior)) {
        component = 0.0;
      }
    }

    // The unit normal covector and normal vector, as the host normalizes
    // them
    const auto& inverse_jacobian =
        get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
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
      face_mesh_velocity = get<domain::Tags::MeshVelocityTensor<3>>(inputs);
    }

    // The corrections of the time derivatives
    const auto report = [this, &direction, face,
                         k](const std::optional<std::string>& message) {
      if (message.has_value()) {
        ERROR(*message << "\n\nIn element:" << element_ids_[face][k]
                       << "\nIn direction: " << direction);
      }
    };
    tmpl::as_pack<variables_tags>([&]<typename... EvolvedTags>(
                                      tmpl::type_<EvolvedTags>... /*meta*/) {
      const auto apply_bc = [&](const auto&... interior_face_and_volume_args) {
        return condition.dg_time_derivative(
            make_not_null(&get<::Tags::dt<EvolvedTags>>(dt_correction))...,
            face_mesh_velocity, normal_covector,
            interior_face_and_volume_args...);
      };
      report(detail::apply_boundary_condition_impl(apply_bc, interior,
                                                   bcondition_interior_tags{}));
    });

    // The ghost state
    tmpl::as_pack<package_input_tags>([&]<typename... InputTags>(
                                          tmpl::type_<InputTags>... /*meta*/) {
      const auto apply_bc = [&](const auto&... interior_face_and_volume_args) {
        return condition.dg_ghost(
            make_not_null(&get<InputTags>(exterior))...,
            make_not_null(&get<inverse_spatial_metric_tag>(exterior)),
            face_mesh_velocity, normal_covector,
            interior_face_and_volume_args...);
      };
      report(detail::apply_boundary_condition_impl(apply_bc, interior,
                                                   bcondition_interior_tags{}));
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
    detail::dg_package_data<System>(
        make_not_null(&exterior_packaged_data), boundary_correction, exterior,
        exterior_normal_covector, face_mesh_velocity,
        dg_package_data_projected_tags{}, equation_of_state);
    copy_points(make_not_null(&face_dt_correction), first, dt_correction, 0,
                number_of_points);
    copy_points(make_not_null(&face_exterior_packaged_data), first,
                exterior_packaged_data, 0, number_of_points);
  });
}
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
