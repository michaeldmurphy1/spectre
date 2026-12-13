// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/ElementsWithPoints.hpp"

#include <cstddef>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/BlockLogicalCoordinates.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementLogicalCoordinates.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"

namespace evolution::patches {
template <size_t Dim, typename Fr>
std::vector<size_t> elements_with_points(
    const Domain<Dim>& domain, const std::vector<ElementId<Dim>>& element_ids,
    const tnsr::I<DataVector, Dim, Fr>& points, const double time,
    const ::domain::FunctionsOfTimeMap& functions_of_time) {
  // The block order makes the search fast for nearby points
  std::vector<size_t> block_order{};
  const auto elements_with_any = element_logical_coordinates(
      element_ids,
      block_logical_coordinates(domain, points, time, functions_of_time,
                                make_not_null(&block_order)));
  std::vector<size_t> result{};
  for (size_t i = 0; i < element_ids.size(); ++i) {
    if (elements_with_any.contains(element_ids[i])) {
      result.push_back(i);
    }
  }
  return result;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)
#define FRAME(data) BOOST_PP_TUPLE_ELEM(1, data)

#define INSTANTIATE(_, data)                                                  \
  template std::vector<size_t> elements_with_points(                          \
      const Domain<DIM(data)>& domain,                                        \
      const std::vector<ElementId<DIM(data)>>& element_ids,                   \
      const tnsr::I<DataVector, DIM(data), FRAME(data)>& points, double time, \
      const ::domain::FunctionsOfTimeMap& functions_of_time);

GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3),
                        (Frame::Grid, Frame::Distorted, Frame::Inertial))

#undef INSTANTIATE
#undef FRAME
#undef DIM
}  // namespace evolution::patches
