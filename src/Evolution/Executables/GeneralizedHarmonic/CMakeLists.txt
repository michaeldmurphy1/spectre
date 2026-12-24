# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBS_TO_LINK
  Actions
  AmrEvents
  Charmxx::main
  CoordinateMaps
  DiscontinuousGalerkin
  Domain
  DomainCreators
  EventsAndDenseTriggers
  EventsAndTriggers
  Evolution
  GeneralRelativity
  GeneralRelativityAnalyticData
  GeneralRelativitySolutions
  GeneralizedHarmonic
  Importers
  Informer
  Interpolation
  LinearOperators
  MathFunctions
  Observer
  Options
  Parallel
  ParallelAmr
  ParallelInterpolation
  PhaseControl
  Printf
  Serialization
  Time
  Utilities
  )

# GH without horizons
function(add_generalized_harmonic_executable_without_horizon DIM)
  set(EXECUTABLE "EvolveGhNoBlackHole${DIM}D")
  add_spectre_executable(
    ${EXECUTABLE}
    EXCLUDE_FROM_ALL
    EvolveGhNoBlackHole.cpp
    )
  target_compile_definitions(
    ${EXECUTABLE}
    PRIVATE
    DIM=${DIM}
    )
  target_link_libraries(${EXECUTABLE} PRIVATE ${LIBS_TO_LINK})
endfunction()

add_generalized_harmonic_executable_without_horizon(1)
add_generalized_harmonic_executable_without_horizon(2)
add_generalized_harmonic_executable_without_horizon(3)

# Single BH
set(SINGLE_BH_EXECUTABLE EvolveGhSingleBlackHole)
add_spectre_executable(
  ${SINGLE_BH_EXECUTABLE}
  EXCLUDE_FROM_ALL
  EvolveGhSingleBlackHole.cpp
  )
target_link_libraries(
  ${SINGLE_BH_EXECUTABLE}
  PRIVATE
  ${LIBS_TO_LINK}
  ApparentHorizonFinder
  ApparentHorizonFinderCriteria
  Cce
  ControlSystem
  Deadlock
  )


# BBH
set(BBH_EXECUTABLE EvolveGhBinaryBlackHole)
add_spectre_executable(
  ${BBH_EXECUTABLE}
  EXCLUDE_FROM_ALL
  EvolveGhBinaryBlackHole.cpp
)
target_link_libraries(
  ${BBH_EXECUTABLE}
  PRIVATE
  ${LIBS_TO_LINK}
  ApparentHorizonFinder
  ApparentHorizonFinderCriteria
  Cce
  ControlSystem
  Deadlock
  EvolutionTriggers
  )
if (TARGET SpEC::Exporter)
  target_compile_definitions(
    ${BBH_EXECUTABLE} PRIVATE HAS_SPEC_EXPORTER)
endif()

# GH without horizons in 3D, with all elements on the device in DG patches
if (SPECTRE_KOKKOS)
  set(PATCHES_EXECUTABLE EvolveGhNoBlackHolePatches)
  add_spectre_executable(
    ${PATCHES_EXECUTABLE}
    EXCLUDE_FROM_ALL
    DeviceObservablesKokkos.cpp
    EvolveGhNoBlackHolePatches.cpp
    )
  target_link_libraries(
    ${PATCHES_EXECUTABLE}
    PRIVATE
    ${LIBS_TO_LINK}
    DgPatch
    Patches
    SubcellPatches
    )

  # Single BH with all elements on the device in DG patches
  set(SINGLE_BH_PATCHES_EXECUTABLE EvolveGhSingleBlackHolePatches)
  add_spectre_executable(
    ${SINGLE_BH_PATCHES_EXECUTABLE}
    EXCLUDE_FROM_ALL
    DeviceObservablesKokkos.cpp
    EvolveGhSingleBlackHolePatches.cpp
    )
  target_compile_definitions(
    ${SINGLE_BH_PATCHES_EXECUTABLE}
    PRIVATE
    SINGLE_BLACK_HOLE=true
    )
  target_link_libraries(
    ${SINGLE_BH_PATCHES_EXECUTABLE}
    PRIVATE
    ${LIBS_TO_LINK}
    ApparentHorizonFinder
    ApparentHorizonFinderCriteria
    Cce
    ControlSystem
    Deadlock
    DgPatch
    Patches
    SubcellPatches
    )

  # BBH with all elements on the device in DG patches
  set(BBH_PATCHES_EXECUTABLE EvolveGhBinaryBlackHolePatches)
  add_spectre_executable(
    ${BBH_PATCHES_EXECUTABLE}
    EXCLUDE_FROM_ALL
    DeviceObservablesKokkos.cpp
    EvolveGhBinaryBlackHolePatches.cpp
    )
  target_compile_definitions(
    ${BBH_PATCHES_EXECUTABLE}
    PRIVATE
    BINARY_BLACK_HOLE=true
    )
  target_link_libraries(
    ${BBH_PATCHES_EXECUTABLE}
    PRIVATE
    ${LIBS_TO_LINK}
    ApparentHorizonFinder
    ApparentHorizonFinderCriteria
    Cce
    ControlSystem
    Deadlock
    DgPatch
    EvolutionTriggers
    Patches
    SubcellPatches
    )
  if (TARGET SpEC::Exporter)
    target_compile_definitions(
      ${BBH_PATCHES_EXECUTABLE} PRIVATE HAS_SPEC_EXPORTER)
  endif()
endif()
