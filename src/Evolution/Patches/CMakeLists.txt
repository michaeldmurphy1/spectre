# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY Patches)

add_spectre_library(${LIBRARY})

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  ActionsKokkos.hpp
  CapturedWorkKokkos.hpp
  CurrentPatchTable.hpp
  DeviceComputeTagsKokkos.hpp
  DeviceComputeTagsKokkos.tpp
  DeviceObservationsKokkos.hpp
  DeviceOutboxesKokkos.hpp
  ElementBoxesKokkos.hpp
  ElementBoxItems.hpp
  ElementCacheItems.hpp
  ElementStatesKokkos.hpp
  ElementsWithPoints.hpp
  EventActionsKokkos.hpp
  EventsOnElements.hpp
  GridToInertial.hpp
  HostCopyKokkos.hpp
  InboxTags.hpp
  PatchElementArray.hpp
  PatchElementsKokkos.hpp
  PatchGroupKokkos.hpp
  PatchGroups.hpp
  PatchState.hpp
  PatchTable.hpp
  PatchVariantKokkos.hpp
  PrepareExchangeKokkos.hpp
  RemoteOutboxesKokkos.hpp
  RepatchKokkos.hpp
  RunOnZerothElement.hpp
  SavedBatchesKokkos.hpp
  SelfStartKokkos.hpp
  Tags.hpp
  TagsKokkos.hpp
  )

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  CapturedWorkKokkos.cpp
  DeviceComputeTagsKokkos.cpp
  DeviceObservationsKokkos.cpp
  DeviceOutboxesKokkos.cpp
  ElementsWithPoints.cpp
  GridToInertial.cpp
  PatchElementsKokkos.cpp
  PatchGroups.cpp
  PatchTable.cpp
  RemoteOutboxesKokkos.cpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  DataStructures
  DomainStructure
  Events
  EventsAndTriggers
  Observer
  ErrorHandling
  FunctionsOfTime
  Parallel
  Spectral
  Time
  Utilities
  PRIVATE
  Domain
  )
