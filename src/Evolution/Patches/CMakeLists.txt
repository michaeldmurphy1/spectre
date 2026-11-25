# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY Patches)

add_spectre_library(${LIBRARY})

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  ActionsKokkos.hpp
  CombinedReduction.hpp
  DeviceComputeTagsKokkos.hpp
  DeviceComputeTagsKokkos.tpp
  GridToInertial.hpp
  HostCopyKokkos.hpp
  InboxTags.hpp
  PatchElementArray.hpp
  PatchElementsKokkos.hpp
  PatchTable.hpp
  SavedBatchesKokkos.hpp
  SendToPatch.hpp
  SlabSize.hpp
  Tags.hpp
  TagsKokkos.hpp
  UsesPatches.hpp
  )

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  DeviceComputeTagsKokkos.cpp
  GridToInertial.cpp
  PatchElementsKokkos.cpp
  PatchTable.cpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  DataStructures
  DomainStructure
  ErrorHandling
  Parallel
  Spectral
  Utilities

  PRIVATE
  Domain
  )
