// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ExtrinsicCurvature.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeneralizedHarmonic/ExtrinsicCurvature.tpp"

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)
#define DTYPE(data) BOOST_PP_TUPLE_ELEM(1, data)
#define FRAME(data) BOOST_PP_TUPLE_ELEM(2, data)

#define INSTANTIATE(_, data)                                              \
  template void gh::extrinsic_curvature(                                  \
      const gsl::not_null<tnsr::ii<DTYPE(data), DIM(data), FRAME(data)>*> \
          ex_curv,                                                        \
      const tnsr::A<DTYPE(data), DIM(data), FRAME(data)>&                 \
          spacetime_normal_vector,                                        \
      const tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>& pi,            \
      const tnsr::iaa<DTYPE(data), DIM(data), FRAME(data)>& phi);         \
  template tnsr::ii<DTYPE(data), DIM(data), FRAME(data)>                  \
  gh::extrinsic_curvature(                                                \
      const tnsr::A<DTYPE(data), DIM(data), FRAME(data)>&                 \
          spacetime_normal_vector,                                        \
      const tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>& pi,            \
      const tnsr::iaa<DTYPE(data), DIM(data), FRAME(data)>& phi);

GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3),
                        SPECTRE_DEVICE_AND_HOST_TYPES((double),
                                                      (double, DataVector)),
                        (Frame::Grid, Frame::Inertial))

#undef DIM
#undef DTYPE
#undef FRAME
#undef INSTANTIATE
