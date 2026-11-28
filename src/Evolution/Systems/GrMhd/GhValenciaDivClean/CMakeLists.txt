# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY GhValenciaDivClean)

add_spectre_library(${LIBRARY})

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  ApplyTensorYlmFilter.cpp
  BoundaryTermsKokkos.cpp
  StressEnergy.cpp
  TimeDerivativeTerms.cpp
  VolumeTermsKokkos.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  AllSolutions.hpp
  ApplyTensorYlmFilter.hpp
  BoundaryTermsKokkos.hpp
  Characteristics.hpp
  Constraints.hpp
  NeutrinoSystems.hpp
  SetPiAndPhiFromConstraints.hpp
  System.hpp
  SystemM1.hpp
  StressEnergy.hpp
  StressEnergy.tpp
  Tags.hpp
  TimeDerivativeTerms.hpp
  VolumeTermsKokkos.hpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  DataStructures
  DgPatch
  DiscontinuousGalerkin
  DomainBoundaryConditions
  FiniteDifference
  GeneralRelativity
  GeneralizedHarmonic
  GhGrMhdAnalyticData
  GhGrMhdSolutions
  GhRelativisticEulerSolutions
  Hydro
  LinearOperators
  MonteCarloSolutions
  Serialization
  Utilities
  ValenciaDivClean
  INTERFACE
  Options
  Parallel
  )

add_subdirectory(Actions)
add_subdirectory(BoundaryConditions)
add_subdirectory(BoundaryCorrections)
add_subdirectory(DgPatch)
add_subdirectory(FdPatch)
add_subdirectory(FiniteDifference)
add_subdirectory(Instantiations)
add_subdirectory(Patches)
add_subdirectory(Subcell)
