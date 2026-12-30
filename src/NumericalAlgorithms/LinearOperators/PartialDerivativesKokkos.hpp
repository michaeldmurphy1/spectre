// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "NumericalAlgorithms/LinearOperators/Divergence.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
/// Where the device derivatives keep the buffers of each team of threads (see
/// `DeviceLogicalDerivatives`): in the GPU's shared memory if they fit
/// (`Automatic`), or always in global memory (`Global`, e.g. to test that
/// path with small meshes)
enum class DerivativeScratch { Automatic, Global };

namespace PartialDerivativesKokkos_detail {
// One stage of a logical derivative (see `DeviceMatrixStages::Stage`): its
// `number_of_matrices` matrices of `rows` x `columns` and its scale are at
// `matrix_offset` and `scale_offset` (-1 for none) in a flat array
struct StageDescription {
  uint32_t dimension = 0;
  uint32_t mode_dimension = 0;
  uint32_t scale_dimension = 0;
  uint32_t rows = 0;
  uint32_t columns = 0;
  uint32_t number_of_matrices = 0;
  uint32_t matrix_offset = 0;
  int32_t scale_offset = -1;
};

// The stages of the logical derivatives in the three directions on a mesh
// with `extents`, at most 3 per direction, whose matrices and scales are in
// some array (e.g. one array for the stages of several meshes).
// `buffer_points` is the largest number of points of the intermediate results
// of the stages.
struct MeshStages {
  Kokkos::Array<StageDescription, 9> stages{};
  Kokkos::Array<uint32_t, 3> first_stage{};
  Kokkos::Array<uint32_t, 3> number_of_stages{};
  Kokkos::Array<uint32_t, 3> extents{};
  uint32_t number_of_points = 0;
  uint32_t buffer_points = 0;
};

// The stages of a mesh with their matrices and scales in `data`
struct DerivativeStages : MeshStages {
  Kokkos::View<const double*> data{};
  DerivativeScratch scratch = DerivativeScratch::Automatic;
};
}  // namespace PartialDerivativesKokkos_detail

/*!
 * \ingroup NumericalAlgorithmsGroup
 * \brief The logical partial derivatives of many components of a batch of
 * elements with the same 3D mesh in device memory, as
 * `logical_partial_derivatives` computes them on the host.
 *
 * \details The data is indexed by grid point, component and element, as the
 * storage of a `PatchVariables`. The derivative in logical direction
 * \f$d\f$ of component \f$c\f$ of \f$n\f$ components is component
 * \f$d n + c\f$ of the result.
 *
 * Each derivative is a sequence of stages of 1D matrices (as a
 * `DeviceMatrixStages` operator), built from the host's spectral operators:
 * - Dimensions with a Legendre, Chebyshev, Fourier or FiniteDifference basis
 *   are differentiated with their differentiation matrix.
 * - Filled cylinders (`Spectral::Basis::ZernikeB2` in the first two
 *   dimensions): the radial derivative transforms to Fourier modes in
 *   \f$\phi\f$, applies the even or odd ZernikeB2 differentiation matrix by
 *   the parity of the mode, and transforms back, as the host does.
 * - Spherical shells (`Spectral::Basis::SphericalHarmonic` in the last two
 *   dimensions): the angular derivatives are the Pfaffian derivatives
 *   \f$(\partial_\theta f, \csc\theta\,\partial_\phi f)\f$ that SPHEREPACK
 *   computes on the host (see `ylm::Spherepack::gradient`). Instead of
 *   SPHEREPACK, the device transforms to Fourier modes in \f$\phi\f$,
 *   applies a matrix in \f$\theta\f$ for each mode, and transforms back. The
 *   derivative in \f$\theta\f$ keeps each mode, and the one in \f$\phi\f$
 *   takes the cosine of a mode to its sine and vice versa. The matrices are
 *   extracted from SPHEREPACK on the host, by applying it to each mode at each
 *   \f$\theta\f$ point, so the device applies the same linear operator as
 *   the host, in a different order, and the results agree to roundoff. The
 *   extraction checks that SPHEREPACK doesn't mix modes otherwise.
 *
 * Other meshes are an error.
 *
 * One team of threads computes the derivatives of one component of one
 * element: it loads the component into team scratch memory once and applies
 * all stages there, so that intermediate results don't go through global
 * memory. The scratch memory is in the GPU's shared memory if it fits
 * (small elements, e.g. hexahedra), otherwise in global memory per team
 * (Kokkos' level 1 scratch), e.g. for spherical shells.
 */
class DeviceLogicalDerivatives {
 public:
  using View = DeviceMatrixStages::View;
  using ConstView = DeviceMatrixStages::ConstView;

  DeviceLogicalDerivatives() = default;
  /// Set up the derivatives on the `mesh`, copying the matrices to the device
  explicit DeviceLogicalDerivatives(
      const Mesh<3>& mesh,
      DerivativeScratch scratch = DerivativeScratch::Automatic);

  const Mesh<3>& mesh() const { return mesh_; }

  /// Compute the logical derivatives of all components of `u` and write them
  /// to `logical_derivatives` (see the class documentation), enqueued on
  /// `exec`. The result must not overlap `u`.
  void apply(const Kokkos::DefaultExecutionSpace& exec,
             const View& logical_derivatives, const ConstView& u);

  /// The stages of the derivatives, for `DevicePartialDerivatives` and
  /// `DeviceDivergence`
  const PartialDerivativesKokkos_detail::DerivativeStages& stages() const {
    return stages_;
  }

 private:
  Mesh<3> mesh_{};
  PartialDerivativesKokkos_detail::DerivativeStages stages_{};
};

/*!
 * \ingroup NumericalAlgorithmsGroup
 * \brief The partial derivatives of many components of a batch of elements
 * with the same 3D mesh in device memory, as `partial_derivatives` computes
 * them on the host.
 *
 * \details The data is laid out as for `DeviceLogicalDerivatives`. Component
 * \f$c\f$ of the result is the derivative \f$\partial_i u_k\f$ with
 * \f$(i, k)\f$ the entry \f$c\f$ of the `components` (see
 * `partial_derivative_components()` for the layout of a host `Variables` of
 * derivatives). The inverse Jacobian has the components of an
 * `InverseJacobian` from the element logical frame, in its storage order.
 * The logical derivatives of each component stay in team scratch memory (see
 * `DeviceLogicalDerivatives`), and the partial derivatives are written once.
 */
class DevicePartialDerivatives {
 public:
  using View = DeviceMatrixStages::View;
  using ConstView = DeviceMatrixStages::ConstView;

  DevicePartialDerivatives() = default;
  DevicePartialDerivatives(
      const Mesh<3>& mesh, const std::vector<std::array<size_t, 2>>& components,
      DerivativeScratch scratch = DerivativeScratch::Automatic);

  /// Compute the derivatives of the components of `u` (which may have more
  /// components than are differentiated) with the `inverse_jacobian`, and
  /// write them to `derivatives`, enqueued on `exec`.
  void apply(const Kokkos::DefaultExecutionSpace& exec, const View& derivatives,
             const ConstView& u, const ConstView& inverse_jacobian);

 private:
  DeviceLogicalDerivatives logical_derivatives_{};
  // The number of differentiated components of `u`
  size_t number_of_source_components_ = 0;
  size_t number_of_results_ = 0;
  // For each differentiated component of `u`, the result components of its
  // derivatives in each direction, or -1
  Kokkos::View<int**> results_of_source_{};
};

/*!
 * \ingroup NumericalAlgorithmsGroup
 * \brief The strong divergence of fluxes of a batch of elements with the same
 * 3D mesh in device memory, as `divergence` computes it on the host.
 *
 * \details The data is laid out as for `DeviceLogicalDerivatives`. Component
 * \f$c\f$ of the result is \f$\partial_i F^i\f$, with the components of
 * \f$F^0, F^1, F^2\f$ the entry \f$c\f$ of the `components` (see
 * `divergence_components()` for the layout of host `Variables` of fluxes and
 * of their divergences). The terms are summed in the order of the host. The
 * inverse Jacobian is as for `DevicePartialDerivatives`. One team of threads
 * computes one component of the divergence of one element in scratch memory
 * (see `DeviceLogicalDerivatives`). If the buffers of an element don't fit in
 * shared memory (large elements, e.g. of filled cylinders or spherical
 * shells), one team computes one of the nine terms
 * \f$(\partial \xi^d / \partial x^i)\, \partial_d F^i\f$ of a component
 * instead, for more teams in parallel, and a second kernel sums them in the
 * same order.
 */
class DeviceDivergence {
 public:
  using View = DeviceMatrixStages::View;
  using ConstView = DeviceMatrixStages::ConstView;

  DeviceDivergence() = default;
  DeviceDivergence(const Mesh<3>& mesh,
                   const std::vector<std::array<size_t, 3>>& components,
                   DerivativeScratch scratch = DerivativeScratch::Automatic);

  /// Compute the divergence of the `fluxes` (which may have more components
  /// than are used) with the `inverse_jacobian`, and write it to
  /// `divergence`, enqueued on `exec`.
  void apply(const Kokkos::DefaultExecutionSpace& exec, const View& divergence,
             const ConstView& fluxes, const ConstView& inverse_jacobian);

 private:
  DeviceLogicalDerivatives logical_derivatives_{};
  Kokkos::View<size_t**> components_{};
  size_t number_of_source_components_ = 0;
  // For meshes whose buffers don't fit in shared memory: the terms of the
  // divergence, each computed by its own team
  Kokkos::View<double***, Kokkos::LayoutLeft> terms_{};
};

/*!
 * \ingroup NumericalAlgorithmsGroup
 * \brief The partial derivatives and divergences of elements with different
 * meshes in device memory (a prototype of DG patches with several meshes, see
 * `evolution::dg::dg_patch::PatchMeshes`).
 *
 * \details The data are batches of the grid points of all elements (one
 * "element" of all grid points): the elements in slot order with their
 * `slot_meshes` (those of each mesh consecutive), each element's grid points
 * after those of the previous one. Each team of threads computes a component
 * of an element as `DevicePartialDerivatives` and `DeviceDivergence` do
 * (with the `derivative_components` and `divergence_components` as theirs),
 * reading the stages of its element's mesh from a table, so the results are
 * the same. There is one launch per bin of elements whose meshes' numbers of
 * grid points round up to the same power of two, so that each launch's
 * scratch memory per team fits its meshes.
 */
class DeviceDerivativesOfSeveralMeshes {
 public:
  using View = DeviceMatrixStages::View;
  using ConstView = DeviceMatrixStages::ConstView;

  DeviceDerivativesOfSeveralMeshes() = default;
  DeviceDerivativesOfSeveralMeshes(
      const Kokkos::DefaultExecutionSpace& exec,
      const std::vector<Mesh<3>>& slot_meshes,
      const std::vector<std::array<size_t, 2>>& derivative_components,
      const std::vector<std::array<size_t, 3>>& divergence_components);

  /// As `DevicePartialDerivatives::apply()`, on the batches of all grid
  /// points
  void partial_derivatives(const Kokkos::DefaultExecutionSpace& exec,
                           const View& derivatives, const ConstView& u,
                           const ConstView& inverse_jacobian) const;

  /// As `DeviceDivergence::apply()`, on the batches of all grid points
  void divergence(const Kokkos::DefaultExecutionSpace& exec,
                  const View& divergence, const ConstView& fluxes,
                  const ConstView& inverse_jacobian) const;

 private:
  // The slots of a launch and the largest buffer of their meshes
  struct Bin {
    size_t first_slot = 0;
    size_t end_slot = 0;
    uint32_t buffer_points = 0;
  };
  std::vector<Bin> bins_{};
  // The stages of each distinct mesh, with their matrices in `data_`, the
  // mesh of each slot and the first grid point of each slot
  Kokkos::View<const PartialDerivativesKokkos_detail::MeshStages*> meshes_{};
  Kokkos::View<const double*> data_{};
  Kokkos::View<const uint32_t*> slot_meshes_{};
  Kokkos::View<const size_t*> offsets_{};
  // As those of `DevicePartialDerivatives` and `DeviceDivergence`
  size_t number_of_derivative_sources_ = 0;
  size_t number_of_derivative_results_ = 0;
  Kokkos::View<const int**> results_of_source_{};
  size_t number_of_divergence_sources_ = 0;
  Kokkos::View<const size_t**> divergence_components_{};
};

/// The `components` of `DevicePartialDerivatives` that compute the
/// derivatives of the `DerivativeTags`, which are the first tags of the
/// differentiated variables, in the layout of the host `Variables` of the
/// `Tags::deriv` of the `DerivativeTags` (e.g. as `partial_derivatives`
/// returns them).
template <typename DerivativeTags, typename DerivativeFrame = Frame::Inertial>
std::vector<std::array<size_t, 2>> partial_derivative_components() {
  std::vector<std::array<size_t, 2>> result{};
  size_t offset = 0;
  tmpl::for_each<DerivativeTags>([&result,
                                  &offset]<typename Tag>(tmpl::type_<Tag>) {
    using Derivative =
        typename ::Tags::deriv<Tag, tmpl::size_t<3>, DerivativeFrame>::type;
    for (size_t c = 0; c < Derivative::size(); ++c) {
      const auto index = Derivative::structure::get_canonical_tensor_index(c);
      std::array<size_t, Tag::type::rank()> u_index{};
      for (size_t r = 0; r < u_index.size(); ++r) {
        gsl::at(u_index, r) = gsl::at(index, r + 1);
      }
      result.push_back(
          {{index[0], offset + Tag::type::get_storage_index(u_index)}});
    }
    offset += Tag::type::size();
  });
  return result;
}

/// The `components` of `DeviceDivergence` that compute the divergences of the
/// `FluxTags`, which are the first tags of the fluxes, in the layout of the
/// host `Variables` of the `Tags::div` of the `FluxTags` (e.g. as
/// `divergence` returns them).
template <typename FluxTags>
std::vector<std::array<size_t, 3>> divergence_components() {
  std::vector<std::array<size_t, 3>> result{};
  size_t offset = 0;
  tmpl::for_each<FluxTags>([&result, &offset]<typename Tag>(tmpl::type_<Tag>) {
    using Divergence = typename ::Tags::div<Tag>::type;
    for (size_t c = 0; c < Divergence::size(); ++c) {
      const auto index = Divergence::structure::get_canonical_tensor_index(c);
      std::array<size_t, 3> flux_components{};
      for (size_t i = 0; i < 3; ++i) {
        std::array<size_t, Tag::type::rank()> flux_index{};
        flux_index[0] = i;
        for (size_t r = 0; r < index.size(); ++r) {
          gsl::at(flux_index, r + 1) = gsl::at(index, r);
        }
        gsl::at(flux_components, i) =
            offset + Tag::type::get_storage_index(flux_index);
      }
      result.push_back(flux_components);
    }
    offset += Tag::type::size();
  });
  return result;
}
#endif  // SPECTRE_KOKKOS
