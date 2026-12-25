// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <pup.h>
#include <string>

#include "DataStructures/DataVector.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Bbh/CompletionCriteria.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Bbh/CompletionSingleton.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Constraints.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Options/String.hpp"
#include "Parallel/ArrayCollection/IsDgElementCollection.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Reduction.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

namespace gh::bbh::Events {
/*!
 * \brief Computes per-element Linf norms of the generalized-harmonic
 * constraints, latching BBH completion criteria when thresholds are exceeded.
 *
 * \details This event is intended to run once common-horizon finding is
 * active (typically behind a separation-based trigger). It monitors the gauge
 * and three-index constraints, using a reduction to determine if their Linf
 * norms exceed completion thresholds.
 *
 * The maxima of an element are `element_value()`, and `contribute()`
 * contributes them to the reduction, so that the members of a parallel
 * component holding several elements (e.g. patches, see
 * `evolution::patches::ReducesOverElements`) can `combine()` the maxima of
 * their elements and contribute once.
 */
class CheckConstraintThresholds : public Event {
  using ReductionData = Parallel::ReductionData<
      Parallel::ReductionDatum<double, funcl::AssertEqual<>>,
      Parallel::ReductionDatum<double, funcl::Max<>>,
      Parallel::ReductionDatum<double, funcl::Max<>>>;

 public:
  /// \cond
  explicit CheckConstraintThresholds(CkMigrateMessage* /*unused*/) {}
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(CheckConstraintThresholds);  // NOLINT
  /// \endcond

  using compute_tags_for_observation_box =
      tmpl::list<gh::Tags::GaugeConstraintCompute<3, Frame::Inertial>,
                 gh::Tags::ThreeIndexConstraintCompute<3, Frame::Inertial>>;
  using options = tmpl::list<>;
  static constexpr Options::String help =
      "Checks local Linf norms of constraints against BBH completion "
      "thresholds and forwards reduced maxima to the BBH completion singleton "
      "reduction callback.";
  static std::string name() { return "BbhCheckConstraintThresholds"; }

  CheckConstraintThresholds() = default;

  using return_tags = tmpl::list<>;
  using argument_tags = tmpl::list<
      ::Tags::Time, gh::Tags::GaugeConstraint<DataVector, 3, Frame::Inertial>,
      gh::Tags::ThreeIndexConstraint<DataVector, 3, Frame::Inertial>>;

  template <typename Metavariables, typename ArrayIndex, typename Component>
  void operator()(
      const double time,
      const tnsr::a<DataVector, 3, Frame::Inertial>& gauge_constraint,
      const tnsr::iaa<DataVector, 3, Frame::Inertial>& three_index_constraint,
      Parallel::GlobalCache<Metavariables>& cache,
      const ArrayIndex& array_index, const Component* const /*component*/,
      const ObservationValue& /*observation_value*/) const {
    if constexpr (Parallel::is_dg_element_collection_v<Component>) {
      (void)time;
      (void)gauge_constraint;
      (void)three_index_constraint;
      (void)cache;
      (void)array_index;
      ERROR(
          "BbhCheckConstraintThresholds currently requires array components "
          "(not DgElementCollection).");
    } else {
      contribute(
          cache,
          Parallel::get_parallel_component<Component>(cache)[array_index], time,
          element_reduction_type{local_linf_norm(gauge_constraint),
                                 local_linf_norm(three_index_constraint)});
    }
  }

  /// The Linf norms of the gauge and three-index constraints
  using element_reduction_type = std::array<double, 2>;

  /// The Linf norms of the constraints on an element, from the
  /// `ObservationBox` of its DataBox
  template <typename ObservationBox>
  static element_reduction_type element_value(const ObservationBox& box) {
    return {
        local_linf_norm(
            get<gh::Tags::GaugeConstraint<DataVector, 3, Frame::Inertial>>(
                box)),
        local_linf_norm(
            get<gh::Tags::ThreeIndexConstraint<DataVector, 3, Frame::Inertial>>(
                box))};
  }

  /// Combines the Linf norms `value` of an element into the `result`
  static void combine(const gsl::not_null<element_reduction_type*> result,
                      const element_reduction_type& value) {
    (*result)[0] = std::max((*result)[0], value[0]);
    (*result)[1] = std::max((*result)[1], value[1]);
  }

  /// Contributes the Linf norms `maxima` at the `time` to the reduction to
  /// `gh::bbh::CompletionSingleton`, with the proxy `sender` of the member of
  /// the parallel component
  template <typename Metavariables, typename Sender>
  static void contribute(Parallel::GlobalCache<Metavariables>& cache,
                         const Sender& sender, const double time,
                         const element_reduction_type& maxima) {
    auto& reduction_target_proxy = Parallel::get_parallel_component<
        gh::bbh::CompletionSingleton<Metavariables>>(cache);
    Parallel::contribute_to_reduction<
        gh::bbh::Actions::ProcessConstraintMaxima>(
        ReductionData{time, maxima[0], maxima[1]}, sender,
        reduction_target_proxy);
  }

  using is_ready_argument_tags = tmpl::list<>;
  template <typename Metavariables, typename ArrayIndex, typename Component>
  bool is_ready(Parallel::GlobalCache<Metavariables>& /*cache*/,
                const ArrayIndex& /*array_index*/,
                const Component* const /*meta*/) const {
    return true;
  }

  bool needs_evolved_variables() const override { return true; }

 private:
  template <typename TensorType>
  static double local_linf_norm(const TensorType& tensor) {
    double result = 0.0;
    for (size_t storage_index = 0; storage_index < tensor.size();
         ++storage_index) {
      const auto& component = tensor[storage_index];
      result = std::max(result, max(abs(component)));
    }
    return result;
  }
};
}  // namespace gh::bbh::Events
