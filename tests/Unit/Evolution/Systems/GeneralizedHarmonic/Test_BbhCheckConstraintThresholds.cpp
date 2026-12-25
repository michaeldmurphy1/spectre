// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Bbh/Events/CheckConstraintThresholds.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using GaugeConstraint = gh::Tags::GaugeConstraint<DataVector, 3>;
using ThreeIndexConstraint = gh::Tags::ThreeIndexConstraint<DataVector, 3>;
using CheckEvent = gh::bbh::Events::CheckConstraintThresholds;

// The constraints of an element whose largest absolute values are
// `gauge_max` and `three_index_max`, in single components
auto element_box(const double gauge_max, const double three_index_max) {
  tnsr::a<DataVector, 3> gauge_constraint{DataVector{3, 0.1}};
  get<2>(gauge_constraint)[1] = -gauge_max;
  tnsr::iaa<DataVector, 3> three_index_constraint{DataVector{3, -0.2}};
  get<1, 0, 3>(three_index_constraint)[2] = three_index_max;
  return db::create<db::AddSimpleTags<GaugeConstraint, ThreeIndexConstraint>>(
      std::move(gauge_constraint), std::move(three_index_constraint));
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.GeneralizedHarmonic.BbhCheckConstraintThresholds",
    "[Unit][Evolution]") {
  // The maxima of an element, from its DataBox
  CHECK(CheckEvent::element_value(element_box(2.0, 3.0)) ==
        std::array{2.0, 3.0});

  // A member holding several elements combines their maxima, starting from a
  // value-initialized value
  CheckEvent::element_reduction_type maxima{};
  CheckEvent::combine(make_not_null(&maxima),
                      CheckEvent::element_value(element_box(2.0, 0.5)));
  CHECK(maxima == std::array{2.0, 0.5});
  CheckEvent::combine(make_not_null(&maxima),
                      CheckEvent::element_value(element_box(1.0, 4.0)));
  CHECK(maxima == std::array{2.0, 4.0});
}
