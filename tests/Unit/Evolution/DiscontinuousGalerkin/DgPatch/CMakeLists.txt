# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY "Test_DgPatch")

set(LIBRARY_SOURCES
  Test_DgPatchKokkos.cpp
  Test_FaceProjectionsKokkos.cpp
  Test_PatchMeshesKokkos.cpp
  )

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  DataStructures
  DgPatch
  DiscontinuousGalerkin
  Domain
  DomainCreators
  DomainStructure
  Evolution
  Patches
  Spectral
  Time
  Utilities
  )
