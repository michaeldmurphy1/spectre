// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/NeighborPackagedData.hpp"

#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/Access.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Tensor/Slice.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Tags.hpp"
#include "Domain/TagsTimeDependent.hpp"
#include "Evolution/BoundaryCorrectionTags.hpp"
#include "Evolution/DgSubcell/GhostData.hpp"
#include "Evolution/DgSubcell/NeighborReconstructedFaceSolution.tpp"
#include "Evolution/DgSubcell/Projection.hpp"
#include "Evolution/DgSubcell/Reconstruction.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DgSubcell/SubcellOptions.hpp"
#include "Evolution/DgSubcell/Tags/GhostDataForReconstruction.hpp"
#include "Evolution/DgSubcell/Tags/Mesh.hpp"
#include "Evolution/DgSubcell/Tags/OnSubcellFaces.hpp"
#include "Evolution/DgSubcell/Tags/SubcellOptions.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/NormalCovectorAndMagnitude.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/PackageDataImpl.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/BoundaryCorrections/Factory.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Factory.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Reconstructor.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/Tag.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/NeutrinoSystems.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/System.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Tags.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Subcell/ComputeFluxes.hpp"
#include "Evolution/VariableFixing/FixToAtmosphere.hpp"
#include "Evolution/VariableFixing/Tags.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean::subcell {
template <typename System>
DirectionalIdMap<3, DataVector> NeighborPackagedData<System>::apply(
    const db::Access& box,
    const std::vector<DirectionalId<3>>& mortars_to_reconstruct_to) {
  using evolved_vars_tag = typename System::variables_tag;

  DirectionalIdMap<3, DataVector> neighbor_package_data{};
  if (mortars_to_reconstruct_to.empty()) {
    return neighbor_package_data;
  }

  const auto& ghost_subcell_data =
      db::get<evolution::dg::subcell::Tags::GhostDataForReconstruction<3>>(box);
  const Mesh<3>& subcell_mesh =
      db::get<evolution::dg::subcell::Tags::Mesh<3>>(box);
  const Mesh<3>& dg_mesh = db::get<domain::Tags::Mesh<3>>(box);
  const auto& subcell_options =
      db::get<evolution::dg::subcell::Tags::SubcellOptions<3>>(box);
  const auto& evolved_vars = db::get<evolved_vars_tag>(box);

  const Variables<Tags::spacetime_reconstruction_tags> volume_spacetime_vars =
      evolution::dg::subcell::fd::project(
          Variables<Tags::spacetime_reconstruction_tags>{
              // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
              const_cast<double*>(
                  get<tmpl::front<Tags::spacetime_reconstruction_tags>>(
                      evolved_vars)[0]
                      .data()),
              Variables<Tags::spacetime_reconstruction_tags>::
                      number_of_independent_components *
                  evolved_vars.number_of_grid_points()},
          dg_mesh, subcell_mesh.extents());

  // Note: we need to compare if projecting the entire mesh or only ghost
  // zones needed is faster. This probably depends on the number of neighbors
  // we have doing FD.
  const auto volume_prims = evolution::dg::subcell::fd::project(
      db::get<typename System::primitive_variables_tag>(box), dg_mesh,
      subcell_mesh.extents());

  const auto& element = db::get<domain::Tags::Element<3>>(box);
  const auto& mesh_velocity_dg = db::get<domain::Tags::MeshVelocity<3>>(box);
  for (const auto& mortar_id : mortars_to_reconstruct_to) {
    const Direction<3>& direction = mortar_id.direction();
    const size_t slice_index =
        direction.side() == Side::Lower
            ? 0
            : (dg_mesh.extents(direction.dimension()) - 1);
    std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>
        mesh_velocity_on_dg_face{};
    if (mesh_velocity_dg.has_value()) {
      mesh_velocity_on_dg_face =
          data_on_slice(mesh_velocity_dg.value(), dg_mesh.extents(),
                        direction.dimension(), slice_index);
    }
    // Future considerations for Gamma1 and Gamma2:
    // - For LTS do we instead just recompute it since the times might
    //   not be aligned?
    // - Instead of slicing, can we copy the data from the local
    //   packaged data?
    neighbor_package_data[mortar_id] = neighbor_packaged_data_on_face<System>(
        db::get<evolution::Tags::BoundaryCorrection>(box),
        db::get<grmhd::GhValenciaDivClean::fd::Tags::Reconstructor<System>>(
            box),
        get<hydro::Tags::GrmhdEquationOfState>(box),
        db::get<::Tags::VariableFixer<::VariableFixing::FixToAtmosphere<3>>>(
            box),
        element, ghost_subcell_data, dg_mesh, subcell_mesh,
        subcell_options.reconstruction_method(), volume_prims,
        volume_spacetime_vars, direction, mesh_velocity_on_dg_face,
        data_on_slice(get<gh::Tags::ConstraintGamma1>(box), dg_mesh.extents(),
                      direction.dimension(), slice_index),
        data_on_slice(get<gh::Tags::ConstraintGamma2>(box), dg_mesh.extents(),
                      direction.dimension(), slice_index),
        get<evolution::dg::Tags::NormalCovector<3>>(
            *db::get<evolution::dg::Tags::NormalCovectorAndMagnitude<3>>(box)
                 .at(direction)));
  }
  return neighbor_package_data;
}

template <typename System>
DataVector neighbor_packaged_data_on_face(
    const evolution::BoundaryCorrection& boundary_correction,
    const fd::Reconstructor<System>& reconstructor,
    const EquationsOfState::EquationOfState<true, 3>& eos,
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,
    const Element<3>& element,
    const DirectionalIdMap<3, evolution::dg::subcell::GhostData>& ghost_data,
    const Mesh<3>& dg_mesh, const Mesh<3>& subcell_mesh,
    const evolution::dg::subcell::fd::ReconstructionMethod
        reconstruction_method,
    const Variables<hydro::grmhd_tags<DataVector>>& subcell_volume_prims,
    const Variables<Tags::spacetime_reconstruction_tags>&
        subcell_volume_spacetime_vars,
    const Direction<3>& direction,
    const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>&
        mesh_velocity_on_dg_face,
    const Scalar<DataVector>& gamma1_on_dg_face,
    const Scalar<DataVector>& gamma2_on_dg_face,
    const tnsr::i<DataVector, 3, Frame::Inertial>&
        unit_normal_covector_on_dg_face) {
  using evolved_vars_tags = typename System::variables_tag::tags_list;
  using prim_tags = typename System::primitive_variables_tag::tags_list;
  using recons_prim_tags = tmpl::push_front<tmpl::push_back<
      prim_tags,
      hydro::Tags::LorentzFactorTimesSpatialVelocity<DataVector, 3>>>;
  using fluxes_tags =
      db::wrap_tags_in<::Tags::Flux, typename System::flux_variables,
                       tmpl::size_t<3>, Frame::Inertial>;
  using grmhd_evolved_vars_tag =
      typename grmhd::ValenciaDivClean::System::variables_tag;
  using grmhd_evolved_vars_tags = typename grmhd_evolved_vars_tag::tags_list;

  DataVector dg_data{};
  using derived_boundary_corrections = grmhd::GhValenciaDivClean::
      BoundaryCorrections::standard_boundary_corrections;
  call_with_dynamic_type<void, derived_boundary_corrections>(
      &boundary_correction, [&](const auto* gh_grmhd_correction) {
        using DerivedCorrection = std::decay_t<decltype(*gh_grmhd_correction)>;
        const auto& derived_correction =
            dynamic_cast<const DerivedCorrection&>(*gh_grmhd_correction);

        using dg_package_data_temporary_tags =
            typename DerivedCorrection::dg_package_data_temporary_tags;
        using dg_package_data_argument_tags =
            tmpl::append<evolved_vars_tags, recons_prim_tags, fluxes_tags,
                         tmpl::remove_duplicates<tmpl::push_back<
                             dg_package_data_temporary_tags,
                             gr::Tags::SpatialMetric<DataVector, 3>,
                             gr::Tags::SqrtDetSpatialMetric<DataVector>,
                             gr::Tags::InverseSpatialMetric<DataVector, 3>,
                             evolution::dg::Actions::detail::NormalVector<3>>>>;
        using dg_package_data_volume_tags =
            typename DerivedCorrection::dg_package_data_volume_tags;
        static_assert(
            std::is_same_v<dg_package_data_volume_tags, tmpl::list<>> or
                std::is_same_v<dg_package_data_volume_tags,
                               tmpl::list<hydro::Tags::GrmhdEquationOfState>>,
            "The packaged data of the boundary correction may only use the "
            "equation of state from the volume");

        using dg_package_field_tags =
            typename DerivedCorrection::dg_package_field_tags;

        const Mesh<2> dg_face_mesh = dg_mesh.slice_away(direction.dimension());
        Index<3> extents = subcell_mesh.extents();
        // Switch to face-centered instead of cell-centered points on the
        // FD. There are num_cell_centered+1 face-centered points.
        ++extents[direction.dimension()];
        const Index<2> subcell_face_extents =
            extents.slice_away(direction.dimension());

        // Computed prims and cons on face via reconstruction
        const size_t num_face_pts =
            subcell_mesh.extents().slice_away(direction.dimension()).product();
        Variables<dg_package_data_argument_tags> vars_on_face{num_face_pts};

        call_with_dynamic_type<
            void, typename grmhd::GhValenciaDivClean::fd::Reconstructor<
                      System>::creatable_classes>(
            &reconstructor, [&](const auto& derived_reconstructor) {
              derived_reconstructor->reconstruct_fd_neighbor(
                  make_not_null(&vars_on_face), subcell_volume_prims,
                  subcell_volume_spacetime_vars, eos, element, ghost_data,
                  subcell_mesh, fix_to_atmosphere, direction);
            });

        // Project the mesh velocity if needed
        std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>
            mesh_velocity_on_subcell_face = {};
        if (mesh_velocity_on_dg_face.has_value()) {
          mesh_velocity_on_subcell_face =
              tnsr::I<DataVector, 3, Frame::Inertial>{num_face_pts};

          for (size_t i = 0; i < 3; i++) {
            evolution::dg::subcell::fd::project(
                make_not_null(&mesh_velocity_on_subcell_face.value().get(i)),
                mesh_velocity_on_dg_face.value().get(i), dg_face_mesh,
                subcell_face_extents,
                i == 0 ? Spectral::Parity::Odd : Spectral::Parity::Even);
          }
        }

        grmhd::ValenciaDivClean::subcell::compute_fluxes(
            make_not_null(&vars_on_face));

        if (mesh_velocity_on_subcell_face.has_value()) {
          tmpl::for_each<grmhd_evolved_vars_tags>(
              [&vars_on_face, &mesh_velocity_on_subcell_face](auto tag_v) {
                using tag = tmpl::type_from<decltype(tag_v)>;
                using flux_tag =
                    ::Tags::Flux<tag, tmpl::size_t<3>, Frame::Inertial>;
                using FluxTensor = typename flux_tag::type;
                const auto& var = get<tag>(vars_on_face);
                auto& flux = get<flux_tag>(vars_on_face);
                for (size_t storage_index = 0; storage_index < var.size();
                     ++storage_index) {
                  const auto tensor_index = var.get_tensor_index(storage_index);
                  for (size_t j = 0; j < 3; j++) {
                    const auto flux_storage_index =
                        FluxTensor::get_storage_index(prepend(tensor_index, j));
                    flux[flux_storage_index] -=
                        mesh_velocity_on_subcell_face.value().get(j) *
                        var[storage_index];
                  }
                }
              });
        }

        // Project Gamma1 and Gamma2
        evolution::dg::subcell::fd::project(
            make_not_null(&get(get<gh::Tags::ConstraintGamma1>(vars_on_face))),
            get(gamma1_on_dg_face), dg_face_mesh, subcell_face_extents,
            Spectral::Parity::Even);
        evolution::dg::subcell::fd::project(
            make_not_null(&get(get<gh::Tags::ConstraintGamma2>(vars_on_face))),
            get(gamma2_on_dg_face), dg_face_mesh, subcell_face_extents,
            Spectral::Parity::Even);

        // Compute the neighbor's normal covector and normalize it.
        tnsr::i<DataVector, 3, Frame::Inertial> normal_covector =
            unit_normal_covector_on_dg_face;
        for (auto& t : normal_covector) {
          t *= -1.0;
        }
        // Note: Only need to do the projection in 2d and 3d, but GRMHD is
        // always 3d currently.
        for (size_t i = 0; i < 3; ++i) {
          normal_covector.get(i) = evolution::dg::subcell::fd::project(
              normal_covector.get(i), dg_face_mesh,
              subcell_mesh.extents().slice_away(direction.dimension()),
              i == 0 ? Spectral::Parity::Odd : Spectral::Parity::Even);
        }
        // Need to renormalize the normal vector with the neighbor's
        // inverse spatial metric.
        const auto& inverse_spatial_metric =
            get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(vars_on_face);
        const auto normal_magnitude =
            magnitude(normal_covector, inverse_spatial_metric);
        for (size_t i = 0; i < 3; ++i) {
          normal_covector.get(i) /= get(normal_magnitude);
        }

        auto& normal_vector =
            get<evolution::dg::Actions::detail::NormalVector<3>>(vars_on_face);
        for (size_t i = 0; i < 3; ++i) {
          normal_vector.get(i) =
              normal_covector.get(0) * inverse_spatial_metric.get(i, 0) +
              normal_covector.get(1) * inverse_spatial_metric.get(i, 1) +
              normal_covector.get(2) * inverse_spatial_metric.get(i, 2);
        }

        // Compute the packaged data
        Variables<dg_package_field_tags> packaged_data{num_face_pts};
        using dg_package_data_projected_tags = tmpl::append<
            evolved_vars_tags, fluxes_tags, dg_package_data_temporary_tags,
            typename DerivedCorrection::dg_package_data_primitive_tags>;
        if constexpr (std::is_same_v<dg_package_data_volume_tags,
                                     tmpl::list<>>) {
          evolution::dg::Actions::detail::dg_package_data<System>(
              make_not_null(&packaged_data), derived_correction, vars_on_face,
              normal_covector, mesh_velocity_on_subcell_face,
              dg_package_data_projected_tags{});
        } else {
          evolution::dg::Actions::detail::dg_package_data<System>(
              make_not_null(&packaged_data), derived_correction, vars_on_face,
              normal_covector, mesh_velocity_on_subcell_face,
              dg_package_data_projected_tags{}, eos);
        }

        // Reconstruct the DG solution.
        // Really we should be solving the boundary correction and
        // then reconstructing, but away from a shock this doesn't
        // matter.
        dg_data = DataVector{
            Variables<dg_package_field_tags>::number_of_independent_components *
            dg_face_mesh.number_of_grid_points()};
        Variables<dg_package_field_tags> dg_packaged_data{dg_data.data(),
                                                          dg_data.size()};
        evolution::dg::subcell::fd::reconstruct(
            make_not_null(&dg_packaged_data), packaged_data, dg_face_mesh,
            subcell_mesh.extents().slice_away(direction.dimension()),
            reconstruction_method);
      });
  return dg_data;
}

#define NEUTRINO(data) BOOST_PP_TUPLE_ELEM(0, data)
#define SYSTEM(data) grmhd::GhValenciaDivClean::System<NEUTRINO(data)>
#define INSTANTIATION(r, data)                                                \
  template struct NeighborPackagedData<SYSTEM(data)>;                         \
  template DataVector neighbor_packaged_data_on_face<SYSTEM(data)>(           \
      const evolution::BoundaryCorrection& boundary_correction,               \
      const fd::Reconstructor<SYSTEM(data)>& reconstructor,                   \
      const EquationsOfState::EquationOfState<true, 3>& eos,                  \
      const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere,            \
      const Element<3>& element,                                              \
      const DirectionalIdMap<3, evolution::dg::subcell::GhostData>&           \
          ghost_data,                                                         \
      const Mesh<3>& dg_mesh, const Mesh<3>& subcell_mesh,                    \
      evolution::dg::subcell::fd::ReconstructionMethod reconstruction_method, \
      const Variables<hydro::grmhd_tags<DataVector>>& subcell_volume_prims,   \
      const Variables<Tags::spacetime_reconstruction_tags>&                   \
          subcell_volume_spacetime_vars,                                      \
      const Direction<3>& direction,                                          \
      const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>&           \
          mesh_velocity_on_dg_face,                                           \
      const Scalar<DataVector>& gamma1_on_dg_face,                            \
      const Scalar<DataVector>& gamma2_on_dg_face,                            \
      const tnsr::i<DataVector, 3, Frame::Inertial>&                          \
          unit_normal_covector_on_dg_face);
GENERATE_INSTANTIATIONS(INSTANTIATION, GHMHD_NEUTRINOS)
#undef INSTANTIATION
#undef SYSTEM
#undef NEUTRINO
}  // namespace grmhd::GhValenciaDivClean::subcell

template void evolution::dg::subcell::neighbor_reconstructed_face_solution<
    3, grmhd::GhValenciaDivClean::subcell::NeighborPackagedData<
           grmhd::GhValenciaDivClean::System<
               RadiationTransport::NoNeutrinos::System>>>(
    gsl::not_null<db::Access*> box);

template void evolution::dg::subcell::neighbor_reconstructed_face_solution<
    3, grmhd::GhValenciaDivClean::subcell::NeighborPackagedData<
           grmhd::GhValenciaDivClean::System<Particles::MonteCarlo::System>>>(
    gsl::not_null<db::Access*> box);
