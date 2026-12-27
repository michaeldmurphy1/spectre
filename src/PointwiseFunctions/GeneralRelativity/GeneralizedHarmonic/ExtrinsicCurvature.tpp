// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ExtrinsicCurvature.hpp"

#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/SetNumberOfGridPoints.hpp"

namespace gh {
template <typename DataType, size_t SpatialDim, typename Frame>
KOKKOS_FUNCTION void extrinsic_curvature(
    const gsl::not_null<tnsr::ii<DataType, SpatialDim, Frame>*> ex_curv,
    const tnsr::A<DataType, SpatialDim, Frame>& spacetime_normal_vector,
    const tnsr::aa<DataType, SpatialDim, Frame>& pi,
    const tnsr::iaa<DataType, SpatialDim, Frame>& phi) {
  set_number_of_grid_points(ex_curv, spacetime_normal_vector);
  for (auto& component : *ex_curv) {
    component = 0.0;
  }
  for (size_t i = 0; i < SpatialDim; ++i) {
    for (size_t j = i; j < SpatialDim; ++j) {
      for (size_t a = 0; a <= SpatialDim; ++a) {
        ex_curv->get(i, j) += 0.5 *
                              (phi.get(i, j + 1, a) + phi.get(j, i + 1, a)) *
                              spacetime_normal_vector.get(a);
      }
      ex_curv->get(i, j) += 0.5 * pi.get(i + 1, j + 1);
    }
  }
}

template <typename DataType, size_t SpatialDim, typename Frame>
tnsr::ii<DataType, SpatialDim, Frame> extrinsic_curvature(
    const tnsr::A<DataType, SpatialDim, Frame>& spacetime_normal_vector,
    const tnsr::aa<DataType, SpatialDim, Frame>& pi,
    const tnsr::iaa<DataType, SpatialDim, Frame>& phi) {
  tnsr::ii<DataType, SpatialDim, Frame> ex_curv{};
  extrinsic_curvature(make_not_null(&ex_curv), spacetime_normal_vector, pi,
                      phi);
  return ex_curv;
}
}  // namespace gh

// Files that include this for device code and also call the `DataVector`
// version (e.g. through compute tags) use the instantiation in
// ExtrinsicCurvature.cpp, so nvcc doesn't compile it for the device.
#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)
#define FRAME(data) BOOST_PP_TUPLE_ELEM(1, data)

#define INSTANTIATE(_, data)                                                \
  extern template void gh::extrinsic_curvature(                             \
      const gsl::not_null<tnsr::ii<DataVector, DIM(data), FRAME(data)>*>    \
          ex_curv,                                                          \
      const tnsr::A<DataVector, DIM(data), FRAME(data)>&                    \
          spacetime_normal_vector,                                          \
      const tnsr::aa<DataVector, DIM(data), FRAME(data)>& pi,               \
      const tnsr::iaa<DataVector, DIM(data), FRAME(data)>& phi);

GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3), (Frame::Grid, Frame::Inertial))

#undef DIM
#undef FRAME
#undef INSTANTIATE
