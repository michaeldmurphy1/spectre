// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "NumericalAlgorithms/DiscontinuousGalerkin/LiftFluxKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <cstddef>

#include "DataStructures/Index.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace dg {
double lift_flux_factor(const Mesh<3>& mesh, const Direction<3>& direction) {
  const size_t dimension = direction.dimension();
  const Spectral::Quadrature quadrature = mesh.quadrature(dimension);
  if (quadrature != Spectral::Quadrature::GaussLobatto and
      (quadrature != Spectral::Quadrature::GaussRadauUpper or
       direction.side() != Side::Upper)) {
    ERROR(
        "Lifting on the device needs a quadrature that includes the "
        "boundary, but the face in direction "
        << direction << " of the mesh " << mesh << " doesn't.");
  }
  const auto extent = static_cast<double>(mesh.extents(dimension));
  // As `lift_flux`
  switch (mesh.basis(dimension)) {
    case Spectral::Basis::Legendre:
      return -0.5 * (extent * (extent - 1.0));
    case Spectral::Basis::Chebyshev:
      return -static_cast<double>((mesh.extents(dimension) - 1) *
                                      (mesh.extents(dimension) - 1) -
                                  mesh.extents(dimension) % 2);
    case Spectral::Basis::ZernikeB1:
      return -1.0 * (extent * (2.0 * extent - 1.0));
    case Spectral::Basis::ZernikeB2:
      return -1.0 * (2.0 * extent * extent);
    case Spectral::Basis::ZernikeB3:
      return -1.0 * (extent * (2.0 * extent + 1.0));
    default:
      ERROR("Lifting on the device doesn't support the basis "
            << mesh.basis(dimension) << " of the mesh " << mesh);
  }
}

void lift_flux_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& dt_vars,
    const size_t first_dt_component, const Mesh<3>& mesh,
    const Direction<3>& direction,
    const Kokkos::View<const double***, Kokkos::LayoutStride>&
        boundary_corrections,
    const Kokkos::View<const double**, Kokkos::LayoutStride>&
        magnitude_of_normal,
    const Kokkos::View<const bool*>& elements) {
  const double factor = lift_flux_factor(mesh, direction);
  const size_t number_of_face_points = boundary_corrections.extent(0);
  const size_t number_of_components = boundary_corrections.extent(1);
  const size_t number_of_elements = boundary_corrections.extent(2);
  ASSERT(
      number_of_face_points ==
              mesh.slice_away(direction.dimension()).number_of_grid_points() and
          dt_vars.extent(0) == mesh.number_of_grid_points() and
          dt_vars.extent(1) >= first_dt_component + number_of_components and
          dt_vars.extent(2) == number_of_elements and
          magnitude_of_normal.extent(0) == number_of_face_points and
          magnitude_of_normal.extent(1) == number_of_elements,
      "The sizes of the time derivatives ("
          << dt_vars.extent(0) << ", " << dt_vars.extent(1) << ", "
          << dt_vars.extent(2) << "), the boundary corrections ("
          << number_of_face_points << ", " << number_of_components << ", "
          << number_of_elements << ") and the normal magnitudes ("
          << magnitude_of_normal.extent(0) << ", "
          << magnitude_of_normal.extent(1) << ") don't match the mesh "
          << mesh);
  const Index<3> extents = mesh.extents();
  const size_t dimension = direction.dimension();
  const bool upper = direction.side() == Side::Upper;
  const bool all_elements = elements.extent(0) == 0;
  Kokkos::parallel_for(
      "dg::lift_flux_on_device",
      Kokkos::RangePolicy<>(exec, 0,
                            number_of_face_points * number_of_elements),
      KOKKOS_LAMBDA(const size_t k) {
        const size_t f = k % number_of_face_points;
        const size_t e = k / number_of_face_points;
        if (not all_elements and not elements(e)) {
          return;
        }
        const size_t i = volume_point_on_face(extents, dimension, upper, f);
        // As `lift_flux`, which multiplies the factor and the magnitude first
        const double scale = factor * magnitude_of_normal(f, e);
        for (size_t c = 0; c < number_of_components; ++c) {
          dt_vars(i, first_dt_component + c, e) +=
              boundary_corrections(f, c, e) * scale;
        }
      });
}

void lift_flux_on_device(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutStride>& dt_vars,
    const size_t first_dt_component,
    const Kokkos::View<const Kokkos::Array<size_t, 3>*>& extents,
    const Kokkos::View<const size_t*>& offsets,
    const Kokkos::View<const double*>& factors, const Direction<3>& direction,
    const Kokkos::View<const double***, Kokkos::LayoutStride>&
        boundary_corrections,
    const Kokkos::View<const double**, Kokkos::LayoutStride>&
        magnitude_of_normal) {
  const size_t number_of_face_points = boundary_corrections.extent(0);
  const size_t number_of_components = boundary_corrections.extent(1);
  const size_t number_of_elements = boundary_corrections.extent(2);
  ASSERT(extents.extent(0) == number_of_elements and
             offsets.extent(0) == number_of_elements + 1 and
             factors.extent(0) == number_of_elements and
             dt_vars.extent(2) == 1 and
             dt_vars.extent(1) >= first_dt_component + number_of_components and
             magnitude_of_normal.extent(0) == number_of_face_points and
             magnitude_of_normal.extent(1) == number_of_elements,
         "The sizes of the time derivatives, the boundary corrections ("
             << number_of_face_points << ", " << number_of_components << ", "
             << number_of_elements
             << ") and the tables of the elements don't match");
  const size_t dimension = direction.dimension();
  const bool upper = direction.side() == Side::Upper;
  Kokkos::parallel_for(
      "dg::lift_flux_on_device (several meshes)",
      Kokkos::RangePolicy<>(exec, 0,
                            number_of_face_points * number_of_elements),
      KOKKOS_LAMBDA(const size_t k) {
        const size_t f = k % number_of_face_points;
        const size_t e = k / number_of_face_points;
        const Kokkos::Array<size_t, 3>& element_extents = extents(e);
        if (f * element_extents[dimension] >=
            element_extents[0] * element_extents[1] * element_extents[2]) {
          // Padding of the face
          return;
        }
        const size_t i = offsets(e) + volume_point_on_face(element_extents,
                                                           dimension, upper, f);
        // As `lift_flux`, which multiplies the factor and the magnitude first
        const double scale = factors(e) * magnitude_of_normal(f, e);
        for (size_t c = 0; c < number_of_components; ++c) {
          dt_vars(i, first_dt_component + c, 0) +=
              boundary_corrections(f, c, e) * scale;
        }
      });
}
}  // namespace dg
#endif  // SPECTRE_KOKKOS
