# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY Patches)

add_spectre_library(${LIBRARY})

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  ActionsKokkos.hpp
  ChangeFixedLtsRatio.hpp
  CurrentPatchTable.hpp
  DeviceComputeTagsKokkos.hpp
  DeviceComputeTagsKokkos.tpp
  DeviceHorizonVariablesKokkos.hpp
  DeviceHorizonVariablesKokkos.tpp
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
  InitializePatchHelpers.hpp
  InboxTags.hpp
  LocalTimeStepping.hpp
  PatchElementArray.hpp
  PatchElementsKokkos.hpp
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
  DeviceComputeTagsKokkos.cpp
  DeviceObservationsKokkos.cpp
  DeviceOutboxesKokkos.cpp
  ElementsWithPoints.cpp
  GridToInertial.cpp
  LocalTimeStepping.cpp
  PatchElementsKokkos.cpp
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
  LinearOperators
  Parallel
  Spectral
  Time
  Utilities
  PRIVATE
  Domain
  )
