// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/MetavariablesTag.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/Tags.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/MinimumGridSpacing.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Tags.hpp"
#include "Domain/TagsTimeDependent.hpp"
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/Mesh.hpp"
#include "Evolution/DgSubcell/Tags/ObserverCoordinates.hpp"
#include "Evolution/DgSubcell/Tags/ReconstructionOrder.hpp"
#include "Evolution/DgSubcell/Tags/TciStatus.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/Tags/EqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Patches/ElementBoxItems.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/ParallelComponentHelpers.hpp"
#include "ParallelAlgorithms/Events/Tags.hpp"
#include "Time/StepChoosers/StepChooser.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::dg::dg_patch {
namespace ElementBox_detail {
// The coordinates for observations on the DG grid, which is the active grid of
// the elements of DG patches, as `subcell::Tags::ObserverCoordinatesCompute`
// gives them for an element on the DG grid. Unlike that compute tag, this
// doesn't need the coordinates of the subcell grid, which the DataBox doesn't
// hold. The events derive the other geometry for observations from these
// coordinates and the maps, as for an element of a `DgElementArray`.
template <size_t Dim, typename Fr>
struct ObserverCoordinatesCompute
    : evolution::dg::subcell::Tags::ObserverCoordinatesCompute<Dim, Fr> {
  using return_type =
      typename evolution::dg::subcell::Tags::ObserverCoordinatesCompute<
          Dim, Fr>::return_type;
  using argument_tags = tmpl::list<::domain::Tags::Coordinates<Dim, Fr>>;
  static void function(const gsl::not_null<return_type*> observer_coordinates,
                       const return_type& coordinates) {
    evolution::patches::refer_to(observer_coordinates, coordinates);
  }
};

template <size_t Dim>
using observer_geometry_tags =
    tmpl::list<ObserverCoordinatesCompute<Dim, Frame::ElementLogical>,
               ObserverCoordinatesCompute<Dim, Frame::Grid>,
               ObserverCoordinatesCompute<Dim, Frame::Inertial>>;

template <size_t Dim, typename Metavariables, typename VariablesTags>
using initialized_tags = tmpl::append<
    tmpl::list<Parallel::Tags::GlobalCache<Metavariables>,
               Parallel::Tags::MetavariablesImpl<Metavariables>, ::Tags::Time,
               ::Tags::TimeStepId, ::Tags::TimeStep, ::domain::Tags::Mesh<Dim>,
               ::domain::Tags::Element<Dim>,
               ::domain::Tags::ElementMap<Dim, Frame::Grid>,
               ::domain::CoordinateMaps::Tags::CoordinateMap<Dim, Frame::Grid,
                                                             Frame::Inertial>,
               evolution::dg::subcell::Tags::ActiveGrid,
               evolution::dg::subcell::Tags::TciDecision,
               evolution::dg::subcell::Tags::ReconstructionOrder<Dim>>,
    VariablesTags>;

template <size_t Dim, typename Metavariables, typename VariablesTags>
using simple_tags = tmpl::append<
    initialized_tags<Dim, Metavariables, VariablesTags>,
    evolution::patches::element_box_default_initialized_tags<Metavariables>>;

// The (unused) subcell mesh, which some observation compute tags take, if the
// executable has subcell options
template <size_t Dim, typename Metavariables>
using subcell_mesh_tags = tmpl::conditional_t<
    tmpl::list_contains_v<
        Parallel::get_const_global_cache_tags<Metavariables>,
        evolution::dg::Tags::NumberOfSubcellPointsCoefficients>,
    tmpl::list<evolution::dg::subcell::Tags::MeshCompute<Dim>>, tmpl::list<>>;

// As `evolution::dg::Initialization::Domain` for an element and the
// `SystemComputeTags` of the evolved system
template <size_t Dim, typename Metavariables, typename SystemComputeTags>
using compute_tags = tmpl::remove_duplicates<tmpl::flatten<tmpl::list<
    db::wrap_tags_in<
        Parallel::Tags::FromGlobalCache,
        tmpl::remove_duplicates<tmpl::append<
            Parallel::get_const_global_cache_tags<Metavariables>,
            Parallel::get_mutable_global_cache_tags<Metavariables>>>,
        Metavariables>,
    ::time_stepper_ref_tags<TimeStepper>,
    ::domain::Tags::LogicalCoordinates<Dim>,
    ::domain::Tags::MappedCoordinates<
        ::domain::Tags::ElementMap<Dim, Frame::Grid>,
        ::domain::Tags::Coordinates<Dim, Frame::ElementLogical>>,
    ::domain::Tags::InverseJacobianCompute<
        ::domain::Tags::ElementMap<Dim, Frame::Grid>,
        ::domain::Tags::Coordinates<Dim, Frame::ElementLogical>>,
    ::domain::Tags::CoordinatesMeshVelocityAndJacobiansCompute<
        ::domain::CoordinateMaps::Tags::CoordinateMap<Dim, Frame::Grid,
                                                      Frame::Inertial>>,
    ::domain::Tags::GridToInertialInverseJacobian<Dim>,
    ::domain::Tags::GridToInertialJacobian<Dim>,
    ::domain::Tags::InertialFromGridCoordinatesCompute<Dim>,
    ::domain::Tags::ElementToInertialInverseJacobian<Dim>,
    ::domain::Tags::DetInvJacobianCompute<Dim, Frame::ElementLogical,
                                          Frame::Inertial>,
    ::domain::Tags::InertialMeshVelocityCompute<Dim>,
    ::domain::Tags::MinimumGridSpacingCompute<Dim, Frame::Inertial>,
    subcell_mesh_tags<Dim, Metavariables>, observer_geometry_tags<Dim>,
    // As for an element of a `DgElementArray`
    evolution::dg::Tags::EqualRateRegionsRef<
        Dim, typename Metavariables::equal_rate_regions>,
    SystemComputeTags,
    // After the grid and system tags that they depend on
    ::StepChoosers::step_chooser_compute_tags<Metavariables>>>>;
}  // namespace ElementBox_detail

/// The type of the DataBox of `make_element_box`
template <size_t Dim, typename Metavariables, typename VariablesTags,
          typename SystemComputeTags>
using element_box_type = db::compute_databox_type<tmpl::append<
    ElementBox_detail::simple_tags<Dim, Metavariables, VariablesTags>,
    ElementBox_detail::compute_tags<Dim, Metavariables, SystemComputeTags>>>;

/*!
 * \brief A DataBox on the host for an element of a DG patch, with what the
 * DataBox of a DG element of a `DgElementArray` that can't use FD holds for
 * events and step choosers.
 *
 * \details As `evolution::dg::subcell::fd_patch::make_element_box` for the
 * elements of FD patches, but the element is on the DG grid
 * (`evolution::dg::subcell::ActiveGrid::Dg`, TCI decision 0), its `variables`
 * are on the DG grid, and its geometry is that of the compute tags of an
 * element. The coordinates for observations are those of the DG grid.
 *
 * The variables may refer to memory owned elsewhere (without copying), which
 * must outlive the DataBox.
 */
template <typename Metavariables, typename VariablesTags,
          typename SystemComputeTags, size_t Dim>
element_box_type<Dim, Metavariables, VariablesTags, SystemComputeTags>
make_element_box(
    Parallel::GlobalCache<Metavariables>& cache, Element<Dim> element,
    Mesh<Dim> dg_mesh, ElementMap<Dim, Frame::Grid> element_map,
    std::unique_ptr<
        ::domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, Dim>>
        grid_to_inertial_map,
    const double time, const TimeStepId& time_step_id, TimeDelta time_step,
    tuples::tagged_tuple_from_typelist<VariablesTags> variables) {
  return tmpl::as_pack<tmpl::append<
      VariablesTags,
      evolution::patches::element_box_default_initialized_tags<Metavariables>>>(
      [&]<typename... Tags>(tmpl::type_<Tags>... /*meta*/) {
        // The variables, then the default-initialized tags
        const auto value =
            [&variables]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
              if constexpr (tmpl::list_contains_v<VariablesTags, Tag>) {
                return std::move(get<Tag>(variables));
              } else {
                return typename Tag::type{};
              }
            };
        return db::create<
            ElementBox_detail::simple_tags<Dim, Metavariables, VariablesTags>,
            ElementBox_detail::compute_tags<Dim, Metavariables,
                                            SystemComputeTags>>(
            &cache, Metavariables{}, time, time_step_id, std::move(time_step),
            std::move(dg_mesh), std::move(element), std::move(element_map),
            std::move(grid_to_inertial_map),
            evolution::dg::subcell::ActiveGrid::Dg, 0,
            std::optional<tnsr::I<DataVector, Dim, Frame::ElementLogical>>{},
            value(tmpl::type_<Tags>{})...);
      });
}
}  // namespace evolution::dg::dg_patch
