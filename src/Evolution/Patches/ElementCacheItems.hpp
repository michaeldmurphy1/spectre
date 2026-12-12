// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "ControlSystem/Tags/FunctionsOfTimeInitialize.hpp"
#include "Domain/Creators/Tags/FunctionsOfTime.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/Tags/EqualRateRegions.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::patches {
/*!
 * \brief Puts the items in the global cache that the patches and the
 * DataBoxes of their elements (see `Patch::make_element_box`) read, as the
 * initialization of the elements of a `DgElementArray` does, and makes the
 * functions of time a compute item of the DataBox of the patch, e.g. for
 * triggers.
 *
 * \details The items are
 * - the functions of time, as `evolution::dg::Initialization::Domain` puts
 *   them (with `UseControlSystems` as the control systems initialize them),
 *   e.g. to evaluate the maps of the elements;
 * - the equal-rate regions of `Metavariables::equal_rate_regions`, as
 *   `evolution::dg::Initialization::Actions::SetupEqualRateRegions` puts them,
 *   which the DataBoxes of the elements refer to.
 */
template <typename Metavariables, bool UseControlSystems = false>
struct InitializeElementCacheItems {
  static constexpr size_t volume_dim = Metavariables::volume_dim;
  using functions_of_time_tag =
      tmpl::conditional_t<UseControlSystems,
                          ::control_system::Tags::FunctionsOfTimeInitialize,
                          ::domain::Tags::FunctionsOfTimeInitialize>;

  using const_global_cache_tags =
      tmpl::list<evolution::dg::Tags::ConcreteEqualRateRegions<
          volume_dim, typename Metavariables::equal_rate_regions>>;
  using mutable_global_cache_tags = tmpl::list<functions_of_time_tag>;
  using simple_tags_from_options = tmpl::list<>;
  using simple_tags = tmpl::list<>;
  using compute_tags = tmpl::list<
      Parallel::Tags::FromGlobalCache<functions_of_time_tag, Metavariables>>;
  using return_tags = tmpl::list<>;
  using argument_tags = tmpl::list<>;

  static void apply() {}
};
}  // namespace evolution::patches
