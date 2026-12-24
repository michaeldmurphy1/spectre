# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY GeneralizedHarmonic)

add_spectre_library(${LIBRARY})

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  ApplyTensorYlmFilter.cpp
  BoundaryTermsKokkos.cpp
  Characteristics.cpp
  ConstraintGammasKokkos.cpp
  Constraints.cpp
  Equations.cpp
  FilledSpherePowerMonitor.cpp
  SpectralFilter.cpp
  SphericalShellPowerMonitor.cpp
  TensorYlmTransforms.cpp
  TimeDerivative.cpp
  TimeDerivativeKokkos.cpp
  VolumeTermsKokkos.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  ApplyTensorYlmFilter.hpp
  BoundaryTermsKokkos.hpp
  Characteristics.hpp
  ConstraintGammasKokkos.hpp
  Constraints.hpp
  Constraints.tpp
  DuDtTempTags.hpp
  Equations.hpp
  FilledSpherePowerMonitor.hpp
  Initialize.hpp
  SpectralFilter.hpp
  SphericalShellPowerMonitor.hpp
  System.hpp
  Tags.hpp
  TagsDeclarations.hpp
  TensorYlmTransforms.hpp
  TimeDerivative.hpp
  TimeDerivativeKernels.hpp
  TimeDerivativeKokkos.hpp
  TimeDerivative.tpp
  VolumeTermsKokkos.hpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  CoordinateMaps
  ConstraintDamping
  DataStructures
  DgPatch
  Domain
  DomainBoundaryConditions
  ErrorHandling
  Events
  Evolution
  FunctionsOfTime
  GeneralRelativity
  GeneralRelativitySolutions
  GhGrMhdAnalyticData
  GhGrMhdSolutions
  GhRelativisticEulerSolutions
  IO
  Importers
  Initialization
  LinearOperators
  Options
  Patches
  Serialization
  Spectral
  SphericalHarmonics
  Strahlkorper
  TensorYlm
  Utilities
  INTERFACE
  Initialization
  Parallel
  )

add_subdirectory(Actions)
add_subdirectory(AmrCriteria)
add_subdirectory(Bbh)
add_subdirectory(BoundaryConditions)
add_subdirectory(BoundaryCorrections)
add_subdirectory(DgPatch)
add_subdirectory(GaugeSourceFunctions)
add_subdirectory(Instantiations)
add_subdirectory(Patches)
add_subdirectory(Python)
