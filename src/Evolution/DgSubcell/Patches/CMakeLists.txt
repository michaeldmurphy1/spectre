# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY SubcellPatches)

add_spectre_library(${LIBRARY})

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  CheckOptions.hpp
  ConvertElementStateKokkos.hpp
  PatchTable.hpp
  )

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  PatchTable.cpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  DataStructures
  DgSubcell
  Domain
  DomainCreators
  DomainStructure
  Evolution
  FiniteDifference
  Options
  Patches
  Spectral
  Time
  Utilities
  PRIVATE
  ErrorHandling
  Parallel
  )
