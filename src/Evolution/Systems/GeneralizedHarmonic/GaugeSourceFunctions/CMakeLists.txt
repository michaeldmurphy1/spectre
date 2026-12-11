# Distributed under the MIT License.
# See LICENSE.txt for details.

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  AnalyticChristoffel.cpp
  DampedHarmonic.cpp
  DampedWaveHelpers.cpp
  DhGaugeParameters.cpp
  Dispatch.cpp
  GaugeOnDeviceKokkos.cpp
  Gauges.cpp
  HalfPiPhiTwoNormals.cpp
  Harmonic.cpp
  RegisterDerived.cpp
  SetPiAndPhiFromConstraints.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  AnalyticChristoffel.hpp
  DampedHarmonic.hpp
  DampedHarmonic.tpp
  DampedWaveHelpers.hpp
  DampedWaveHelpers.tpp
  DhGaugeParameters.hpp
  Dispatch.hpp
  Dispatch.tpp
  Factory.hpp
  GaugeOnDeviceKokkos.hpp
  GaugeOnDeviceKokkos.tpp
  Gauges.hpp
  HalfPiPhiTwoNormals.hpp
  HalfPiPhiTwoNormals.tpp
  Harmonic.hpp
  RegisterDerived.hpp
  SetPiAndPhiFromConstraints.hpp
  SetPiAndPhiFromConstraints.tpp
  )

add_subdirectory(Tags)
