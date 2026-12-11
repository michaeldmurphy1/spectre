# Distributed under the MIT License.
# See LICENSE.txt for details.

# The out-of-line variants of Test_StackTrafficKokkos.cpp, in their own
# library since test libraries only take files with test cases
set(LIBRARY "BatchLayoutHelpers")

add_spectre_library(${LIBRARY} StackTrafficOutOfLine.cpp)

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  DataStructures
  GeneralRelativity
  Hydro
  Utilities
  ValenciaDivClean
  )

set(LIBRARY "Test_BatchLayout")

set(LIBRARY_SOURCES
  Test_BatchLayoutKokkos.cpp
  Test_StackTrafficKokkos.cpp
  )

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  BatchLayoutHelpers
  DataStructures
  DataStructuresHelpers
  GeneralizedHarmonic
  GeneralRelativity
  Hydro
  LinearOperators
  Spectral
  Utilities
  ValenciaDivClean
  )
