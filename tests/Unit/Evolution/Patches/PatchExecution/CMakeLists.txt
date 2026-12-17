# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY "Test_PatchExecution")

set(LIBRARY_SOURCES
  Test_PatchExecutionKokkos.cpp
  )

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  DataStructures
  DataStructuresHelpers
  GeneralizedHarmonic
  GeneralRelativity
  GhValenciaDivClean
  Hydro
  LinearOperators
  Spectral
  Utilities
  ValenciaDivClean
  )
