# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY DgPatch)

add_spectre_library(${LIBRARY})

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  BoundaryFacesKokkos.hpp
  BoundaryFacesKokkos.tpp
  DgPatchCoreKokkos.hpp
  DgPatchCoreKokkos.tpp
  DgPatchElementsKokkos.hpp
  DgPatchFacesKokkos.hpp
  DgPatchFacesKokkos.tpp
  ElementBox.hpp
  ElementDataKokkos.hpp
  ElementFilters.hpp
  FaceExchangeKokkos.hpp
  FaceProjectionsKokkos.hpp
  FilterKokkos.hpp
  FilterKokkos.tpp
  GeometryKokkos.hpp
  InterpolatedFacesKokkos.hpp
  LtsFacesKokkos.hpp
  LtsFacesKokkos.tpp
  MatrixProductsKokkos.hpp
  NonconformingAndFdFaces.hpp
  NonconformingFacesKokkos.hpp
  PatchMeshesKokkos.hpp
  PointwiseOnFacesKokkos.hpp
  ShellFilterKokkos.hpp
  ShellFilterKokkos.tpp
  TensorYlmFilterKokkos.hpp
  )

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  BoundaryFacesKokkos.cpp
  DgPatchElementsKokkos.cpp
  ElementDataKokkos.cpp
  FaceExchangeKokkos.cpp
  FaceProjectionsKokkos.cpp
  FilterKokkos.cpp
  GeometryKokkos.cpp
  InterpolatedFacesKokkos.cpp
  NonconformingAndFdFaces.cpp
  NonconformingFacesKokkos.cpp
  PatchMeshesKokkos.cpp
  ShellFilterKokkos.cpp
  TensorYlmFilterKokkos.cpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  CoordinateMaps
  DataStructures
  DgSubcell
  DiscontinuousGalerkin
  Domain
  DomainStructure
  Evolution
  FdPatch
  FunctionsOfTime
  LinearOperators
  Parallel
  Patches
  Spectral
  Utilities

  PRIVATE
  ErrorHandling
  SphericalHarmonics
  TensorYlm
  )
