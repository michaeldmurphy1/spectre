# Distributed under the MIT License.
# See LICENSE.txt for details.

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  ObservablesKokkos.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  ElementVariablesKokkos.hpp
  InitializePatchKokkos.hpp
  ObservablesKokkos.hpp
  ReassignElementsKokkos.hpp
  )
