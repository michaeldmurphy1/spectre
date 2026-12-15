# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY "Test_Patches")

set(LIBRARY_SOURCES
  Test_ElementsWithPoints.cpp
  Test_EventsOnElements.cpp
  Test_PatchTable.cpp
  Test_RunOnZerothElement.cpp
  )

if (SPECTRE_KOKKOS)
  list(APPEND LIBRARY_SOURCES
    Test_ActionsKokkos.cpp
    Test_DeviceObservationsKokkos.cpp
    Test_DeviceOutboxesKokkos.cpp
    Test_ElementStatesKokkos.cpp
    Test_HostCopyKokkos.cpp
    Test_PatchVariantKokkos.cpp
    Test_RemoteOutboxesKokkos.cpp
    Test_SavedBatchesKokkos.cpp
    )
  # Separate executables, so that the benchmarks build quickly
  add_subdirectory(BatchLayout)
  add_subdirectory(PatchExecution)
endif()

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  CoordinateMaps
  DataStructures
  DataStructuresHelpers
  DomainCreators
  Evolution
  Domain
  DomainStructure
  Events
  EventsAndTriggers
  Observer
  Parallel
  Patches
  Spectral
  Time
  Utilities
  )

set(EXECUTABLE "Test_PatchElementArray")
add_standalone_test(
  "Unit.Evolution.Patches.PatchElementArray"
  EXECUTABLE ${EXECUTABLE}
  INPUT_FILE "Test_PatchElementArray.yaml")
# Where the patches run can only be checked on several processors. Multicore
# Charm++ builds take the number of processors directly.
if (NOT CHARM_USE_MPI)
  foreach(INPUT_FILE PatchElementArray PatchElementArrayAvoidProc0)
    set(TEST_NAME "Unit.Evolution.Patches.${INPUT_FILE}FourProcs")
    add_test(
      NAME ${TEST_NAME}
      COMMAND
      ${SHELL_EXECUTABLE}
      -c
      "${SPECTRE_TEST_RUNNER} ${CMAKE_BINARY_DIR}/bin/${EXECUTABLE} \
--input-file ${CMAKE_CURRENT_SOURCE_DIR}/Test_${INPUT_FILE}.yaml +p4 2>&1"
      )
    set_standalone_test_properties(${TEST_NAME})
    set_tests_properties(
      ${TEST_NAME}
      PROPERTIES
      FAIL_REGULAR_EXPRESSION "ERROR")
  endforeach()
endif()
target_link_libraries(
  ${EXECUTABLE}
  PRIVATE
  Charmxx::main
  DataStructures
  Domain
  DomainCreators
  DomainStructure
  ErrorHandling
  Evolution
  Informer
  Options
  Parallel
  Patches
  Spectral
  Utilities
  )
