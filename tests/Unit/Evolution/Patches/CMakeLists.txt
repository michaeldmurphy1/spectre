# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY "Test_Patches")

set(LIBRARY_SOURCES
  Test_CombinedReduction.cpp
  Test_EventsOnElements.cpp
  Test_PatchTable.cpp
  Test_RunOnZerothElement.cpp
  Test_SendToPatch.cpp
  )

if (SPECTRE_KOKKOS)
  list(APPEND LIBRARY_SOURCES
    Test_ActionsKokkos.cpp
    Test_DeviceObservationsKokkos.cpp
    Test_DeviceOutboxesKokkos.cpp
    Test_ElementStatesKokkos.cpp
    Test_HostCopyKokkos.cpp
    Test_PatchVariantKokkos.cpp
    Test_SavedBatchesKokkos.cpp
    )
  # A separate executable, so that the benchmark builds quickly
  add_subdirectory(BatchLayout)
endif()

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  CoordinateMaps
  DataStructures
  DataStructuresHelpers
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
add_standalone_test(
  "Unit.Evolution.Patches.PatchElementArrayAllInPatches"
  EXECUTABLE ${EXECUTABLE}
  INPUT_FILE "Test_PatchElementArrayAllInPatches.yaml")
add_standalone_test(
  "Unit.Evolution.Patches.PatchElementArrayNoPatches"
  EXECUTABLE ${EXECUTABLE}
  INPUT_FILE "Test_PatchElementArrayNoPatches.yaml")
add_standalone_test(
  "Unit.Evolution.Patches.PatchElementArrayDedicatedProcs"
  EXECUTABLE ${EXECUTABLE}
  INPUT_FILE "Test_PatchElementArrayDedicatedProcs.yaml"
  REGEX_TO_MATCH "The patches have dedicated processors, so the elements of \
the DgElementArray need more processors")
# Where the patches and elements run can only be checked on several
# processors. Multicore Charm++ builds take the number of processors directly.
if (NOT CHARM_USE_MPI)
  foreach(INPUT_FILE PatchElementArray PatchElementArrayDedicatedProcs)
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
