# Distributed under the MIT License.
# See LICENSE.txt for details.

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  BoundaryFacesKokkos.cpp
  FdNeighborFacesKokkos.cpp
  PatchKokkos.cpp
  ShellFilterKokkos.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  BoundaryFacesKokkos.hpp
  FdNeighborFacesKokkos.hpp
  PatchKokkos.hpp
  ShellFilterKokkos.hpp
  )
