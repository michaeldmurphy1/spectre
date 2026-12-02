// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/FdNeighborFacesKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/AtIndex.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Evolution/DgSubcell/Matrices.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DiscontinuousGalerkin/NormalVectorTags.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/BoundaryCorrections/UpwindPenalty.tpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/FiniteDifference/SpacetimeOnFacesKokkos.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/PrimitiveGhostData.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Tags.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/OnDeviceKokkos.hpp"
#include "NumericalAlgorithms/FiniteDifference/UnlimitedKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Parity.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/NodeLoopKokkos.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
using ghost_variables_tags =
    subcell::PrimitiveGhostVariables::ghost_variables_tag_list;
constexpr size_t number_of_ghost_variables =
    Variables<ghost_variables_tags>::number_of_independent_components;
constexpr size_t number_of_hydro_ghost_variables =
    Variables<ValenciaDivClean::fd::reconstructed_face_tags>::
        number_of_independent_components;
static_assert(
    std::is_same_v<ghost_variables_tags,
                   tmpl::append<ValenciaDivClean::fd::reconstructed_face_tags,
                                subcell::gh_tags_on_device>>,
    "The ghost variables are the hydro variables and then the GH variables");
static_assert(std::is_same_v<tmpl::front<subcell::evolved_tags_on_device>,
                             tmpl::front<subcell::gh_tags_on_device>>,
              "The GH variables come first in the evolved variables");

// The index of the first component of `Tag` in the `Tags`
template <typename Tag, typename... Tags>
constexpr size_t first_component(tmpl::list<Tags...> /*meta*/) {
  static_assert((std::is_same_v<Tag, Tags> or ...), "The tag isn't listed");
  size_t result = 0;
  bool found = false;
  ((found = found or std::is_same_v<Tag, Tags>,
    result += found ? 0 : Tags::type::size()),
   ...);
  return result;
}

// The components of the primitive variables that the hydro ghost variables
// are made of
using primitive_tags = hydro::grmhd_tags<DataVector>;
constexpr size_t rest_mass_density_component =
    first_component<hydro::Tags::RestMassDensity<DataVector>>(primitive_tags{});
constexpr size_t electron_fraction_component =
    first_component<hydro::Tags::ElectronFraction<DataVector>>(
        primitive_tags{});
constexpr size_t temperature_component =
    first_component<hydro::Tags::Temperature<DataVector>>(primitive_tags{});
constexpr size_t spatial_velocity_component =
    first_component<hydro::Tags::SpatialVelocity<DataVector, 3>>(
        primitive_tags{});
constexpr size_t lorentz_factor_component =
    first_component<hydro::Tags::LorentzFactor<DataVector>>(primitive_tags{});
constexpr size_t magnetic_field_component =
    first_component<hydro::Tags::MagneticField<DataVector, 3>>(
        primitive_tags{});
constexpr size_t divergence_cleaning_field_component =
    first_component<hydro::Tags::DivergenceCleaningField<DataVector>>(
        primitive_tags{});
static_assert(
    std::is_same_v<
        ValenciaDivClean::fd::reconstructed_face_tags,
        tmpl::list<
            hydro::Tags::RestMassDensity<DataVector>,
            hydro::Tags::ElectronFraction<DataVector>,
            hydro::Tags::Temperature<DataVector>,
            hydro::Tags::LorentzFactorTimesSpatialVelocity<DataVector, 3>,
            hydro::Tags::MagneticField<DataVector, 3>,
            hydro::Tags::DivergenceCleaningField<DataVector>>>,
    "Update the hydro ghost variables of the lines");

template <typename Tag>
using Batch = typename ::Tags::PatchView<Tag>::type;

Kokkos::View<size_t*> to_device(const Kokkos::DefaultExecutionSpace& exec,
                                const std::vector<size_t>& values,
                                const std::string& name) {
  const Kokkos::View<size_t*> result{
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, name),
      values.size()};
  const Kokkos::View<const size_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
      host{values.data(), values.size()};
  Kokkos::deep_copy(exec, result, host);
  return result;
}

// The points of data with `extents` next to the faces in the direction with
// `dimension`: the point with index `index` in the `dimension` at the face
// point `p` (whose dimensions are the other two in order)
struct FacePoints {
  Kokkos::Array<size_t, 3> extents{};
  size_t dimension = 0;
  // The first and second dimensions of the faces
  size_t first = 0;
  size_t second = 0;

  KOKKOS_FUNCTION size_t operator()(const size_t p, const size_t index) const {
    Kokkos::Array<size_t, 3> point{};
    point[dimension] = index;
    point[first] = p % extents[first];
    point[second] = p / extents[first];
    return point[0] + extents[0] * (point[1] + extents[1] * point[2]);
  }
};

FacePoints face_points(const Index<3>& extents, const size_t dimension) {
  return {.extents = {extents[0], extents[1], extents[2]},
          .dimension = dimension,
          .first = dimension == 0 ? 1_st : 0_st,
          .second = dimension == 2 ? 1_st : 2_st};
}

// Fill the lines of cells through the faces: the neighbor's cell next to the
// face is the cell of the line, and the ghost zones of the line are the
// element's subcells (the slab) on one side and the neighbor's other cells (the
// `ghost_cells`, the farthest one repeated, which isn't read for the values on
// the face) on the other, as `fd::reconstruction::reconstruct_neighbor` reads
// them
void fill_lines(
    const Kokkos::DefaultExecutionSpace& exec,
    const ::fd::device::VolumeView& padded_lines,
    const ::fd::device::VolumeView& line_cells,
    const Kokkos::View<const double***, Kokkos::LayoutLeft>& slab_spacetime,
    const Kokkos::View<const double***, Kokkos::LayoutLeft>& slab_primitives,
    const Kokkos::View<const double*>& ghost_cells,
    const FacePoints& slab_points, const size_t face_points,
    const size_t ghost_zone_size, const bool upper) {
  const size_t width = padded_lines.extent(4);
  const auto padding = static_cast<int>(ghost_zone_size);
  const size_t ghost_points = slab_spacetime.extent(0);
  Kokkos::parallel_for(
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::fill_lines",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {padded_lines.extent(0), number_of_ghost_variables, width}),
      KOKKOS_LAMBDA(const size_t line, const size_t variable,
                    const size_t cell) {
        const size_t k = line / face_points;
        const size_t p = line % face_points;
        // The position along the line, 0 at the neighbor's cell next to the
        // face
        const int position = static_cast<int>(cell) - padding;
        const bool in_element = upper ? position < 0 : position > 0;
        double value = 0.0;
        if (in_element) {
          // The subcells next to the face are the last or the first of the
          // slab
          const auto index =
              static_cast<size_t>(upper ? padding + position : position - 1);
          const size_t i = slab_points(p, index);
          if (variable >= number_of_hydro_ghost_variables) {
            value = slab_spacetime(
                i, variable - number_of_hydro_ghost_variables, k);
          } else if (variable == 0) {
            value = slab_primitives(i, rest_mass_density_component, k);
          } else if (variable == 1) {
            value = slab_primitives(i, electron_fraction_component, k);
          } else if (variable == 2) {
            value = slab_primitives(i, temperature_component, k);
          } else if (variable < 6) {
            // W v^i, as `PrimitiveGhostVariables`
            value = slab_primitives(
                        i, spatial_velocity_component + variable - 3, k) *
                    slab_primitives(i, lorentz_factor_component, k);
          } else if (variable < 9) {
            value =
                slab_primitives(i, magnetic_field_component + variable - 6, k);
          } else {
            value = slab_primitives(i, divergence_cleaning_field_component, k);
          }
        } else {
          // The neighbor's cells, in the frame of the element
          const int last = padding - 1;
          const int index = upper ? Kokkos::min(position, last)
                                  : Kokkos::max(last + position, 0);
          value = ghost_cells(k * number_of_ghost_variables * ghost_points +
                              variable * ghost_points +
                              slab_points(p, static_cast<size_t>(index)));
        }
        if (position == 0) {
          line_cells(line, variable, 0, 0, 0) = value;
        } else {
          padded_lines(line, variable, 0, 0, cell) = value;
        }
      });
}

// The ghost variables of the elements in the `slots` on the DG grid, as
// `subcell::PrimitiveGhostVariables` computes them, one element after the
// other in the `outbox`
void write_ghost_variables(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double*>& outbox,
    const Kokkos::View<const double***, Kokkos::LayoutLeft>& evolved,
    const Kokkos::View<const double***, Kokkos::LayoutLeft>& primitives,
    const Kokkos::View<const size_t*>& slots) {
  const size_t number_of_points = evolved.extent(0);
  Kokkos::parallel_for(
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::write_ghost_variables",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<3>>(
          exec, {0, 0, 0},
          {number_of_points, number_of_ghost_variables, slots.extent(0)}),
      KOKKOS_LAMBDA(const size_t i, const size_t variable, const size_t k) {
        const size_t slot = slots(k);
        double value = 0.0;
        if (variable >= number_of_hydro_ghost_variables) {
          value = evolved(i, variable - number_of_hydro_ghost_variables, slot);
        } else if (variable == 0) {
          value = primitives(i, rest_mass_density_component, slot);
        } else if (variable == 1) {
          value = primitives(i, electron_fraction_component, slot);
        } else if (variable == 2) {
          value = primitives(i, temperature_component, slot);
        } else if (variable < 6) {
          value =
              primitives(i, spatial_velocity_component + variable - 3, slot) *
              primitives(i, lorentz_factor_component, slot);
        } else if (variable < 9) {
          value = primitives(i, magnetic_field_component + variable - 6, slot);
        } else {
          value = primitives(i, divergence_cleaning_field_component, slot);
        }
        outbox((k * number_of_ghost_variables + variable) * number_of_points +
               i) = value;
      });
}

// Copy the values on the neighbor's side of the faces from the faces of the
// lines into the batches on the subcell faces
void extract_neighbor_side(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<double***, Kokkos::LayoutLeft>& reconstructed,
    const Kokkos::View<double***, Kokkos::LayoutLeft>& reconstructed_spacetime,
    const ::fd::device::VolumeView& upper_side_of_line_faces,
    const ::fd::device::VolumeView& lower_side_of_line_faces,
    const size_t face_points, const bool upper) {
  Kokkos::parallel_for(
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::extract_neighbor_side",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<2>>(
          exec, {0, 0},
          {upper_side_of_line_faces.extent(0), number_of_ghost_variables}),
      KOKKOS_LAMBDA(const size_t line, const size_t variable) {
        const size_t k = line / face_points;
        const size_t p = line % face_points;
        // The neighbor is above an upper face, so its side is the upper side
        // of the lower face of its cell, and vice versa
        const double value =
            upper ? upper_side_of_line_faces(line, variable, 0, 0, 0)
                  : lower_side_of_line_faces(line, variable, 0, 0, 1);
        if (variable < number_of_hydro_ghost_variables) {
          reconstructed(p, variable, k) = value;
        } else {
          reconstructed_spacetime(p, variable - number_of_hydro_ghost_variables,
                                  k) = value;
        }
      });
}

// The unlimited reconstruction of the GH variables along the `lines`, of the
// `degree` of the spacetime reconstruction of the reconstructor
void reconstruct_spacetime(const Kokkos::DefaultExecutionSpace& exec,
                           const size_t degree,
                           const ::fd::device::StridedVolumeView& upper,
                           const ::fd::device::StridedVolumeView& lower,
                           const ::fd::device::SplitVolumeView& lines) {
  const std::array<::fd::device::StridedVolumeView, 1> upper_faces{{upper}};
  const std::array<::fd::device::StridedVolumeView, 1> lower_faces{{lower}};
  const Index<1> extents{1};
  switch (degree) {
    case 2:
      ::fd::device::unlimited<2>(exec, upper_faces, lower_faces, lines,
                                 extents);
      break;
    case 4:
      ::fd::device::unlimited<4>(exec, upper_faces, lower_faces, lines,
                                 extents);
      break;
    case 6:
      ::fd::device::unlimited<6>(exec, upper_faces, lower_faces, lines,
                                 extents);
      break;
    case 8:
      ::fd::device::unlimited<8>(exec, upper_faces, lower_faces, lines,
                                 extents);
      break;
    default:
      ERROR("Unsupported degree of the spacetime reconstruction: " << degree);
  }
}

// The tensors at a point of the batch views of the `Tags`, in a tuple
template <typename... Tags, typename Views>
KOKKOS_FUNCTION auto tensors_at(tmpl::list<Tags...> /*meta*/,
                                const Views& views, const size_t i,
                                const size_t e) {
  return [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
    return std::tuple{make_at_index(std::get<Is>(views), i, e)...};
  }(std::make_index_sequence<sizeof...(Tags)>{});
}

// The `UpwindPenalty` packaged data on the subcell faces, with the normal of
// the neighbor's side as `subcell::NeighborPackagedData` computes it on the
// host: the negated `conormal` (the projected unit normal of the element)
// normalized with the reconstructed inverse spatial metric
void gh_package_data(
    const Kokkos::DefaultExecutionSpace& exec,
    const gsl::not_null<PatchVariables<FdNeighborFaces::gh_packaged_data_tags>*>
        packaged_data,
    const PatchVariables<subcell::gh_tags_on_device>& spacetime,
    const PatchVariables<ValenciaDivClean::fd::reconstruction_face_tags>& faces,
    const PatchVariables<FdNeighborFaces::face_gamma_tags>& gammas,
    const Batch<evolution::dg::Tags::NormalCovector<3>>& conormal,
    const std::optional<Batch<domain::Tags::MeshVelocityTensor<3>>>&
        mesh_velocity) {
  using UpwindPenalty = gh::BoundaryCorrections::UpwindPenalty<3>;
  using packaged_tags = FdNeighborFaces::gh_packaged_data_tags;
  const auto spacetime_metric =
      get<::Tags::PatchView<gr::Tags::SpacetimeMetric<DataVector, 3>>>(
          spacetime);
  const auto pi =
      get<::Tags::PatchView<gh::Tags::Pi<DataVector, 3>>>(spacetime);
  const auto phi =
      get<::Tags::PatchView<gh::Tags::Phi<DataVector, 3>>>(spacetime);
  const auto gamma1 =
      get<::Tags::PatchView<gh::Tags::ConstraintGamma1>>(gammas);
  const auto gamma2 =
      get<::Tags::PatchView<gh::Tags::ConstraintGamma2>>(gammas);
  const auto lapse = get<::Tags::PatchView<gr::Tags::Lapse<DataVector>>>(faces);
  const auto shift =
      get<::Tags::PatchView<gr::Tags::Shift<DataVector, 3>>>(faces);
  const auto inverse_spatial_metric =
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
          faces);
  const bool moving = mesh_velocity.has_value();
  // Not read if the mesh doesn't move
  const auto velocity_of_mesh =
      moving ? *mesh_velocity : Batch<domain::Tags::MeshVelocityTensor<3>>{};
  const auto packaged = [&]<typename... Tags>(tmpl::list<Tags...> /*meta*/) {
    return std::tuple{get<::Tags::PatchView<Tags>>(*packaged_data)...};
  }(packaged_tags{});
  Kokkos::parallel_for(
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::gh_package_data",
      Kokkos::MDRangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::Rank<2>>(
          exec, {0, 0},
          {packaged_data->number_of_grid_points(),
           packaged_data->number_of_elements()}),
      KOKKOS_LAMBDA(const size_t f, const size_t e) {
        // As `NeighborPackagedData`
        tnsr::i<double, 3> covector = make_at_index(conormal, f, e);
        for (size_t i = 0; i < 3; ++i) {
          covector.get(i) *= -1.0;
        }
        const auto inverse_metric = make_at_index(inverse_spatial_metric, f, e);
        double magnitude_squared = 0.0;
        for (size_t i = 0; i < 3; ++i) {
          for (size_t j = 0; j < 3; ++j) {
            magnitude_squared +=
                inverse_metric.get(i, j) * covector.get(i) * covector.get(j);
          }
        }
        const double magnitude = sqrt(magnitude_squared);
        for (size_t i = 0; i < 3; ++i) {
          covector.get(i) /= magnitude;
        }
        tnsr::I<double, 3> vector{};
        for (size_t i = 0; i < 3; ++i) {
          vector.get(i) = covector.get(0) * inverse_metric.get(i, 0) +
                          covector.get(1) * inverse_metric.get(i, 1) +
                          covector.get(2) * inverse_metric.get(i, 2);
        }
        Scalar<double> normal_dot_mesh_velocity{};
        if (moving) {
          const auto velocity = make_at_index(velocity_of_mesh, f, e);
          get(normal_dot_mesh_velocity) = get<0>(velocity) * get<0>(covector);
          for (size_t i = 1; i < 3; ++i) {
            get(normal_dot_mesh_velocity) += velocity.get(i) * covector.get(i);
          }
        }
        auto fields = tensors_at(packaged_tags{}, packaged, f, e);
        std::apply(
            [&](auto&... field) {
              UpwindPenalty::dg_package_data_impl(
                  make_not_null(&field)...,
                  make_at_index(spacetime_metric, f, e),
                  make_at_index(pi, f, e), make_at_index(phi, f, e),
                  make_at_index(gamma1, f, e), make_at_index(gamma2, f, e),
                  make_at_index(lapse, f, e), make_at_index(shift, f, e),
                  covector, vector,
                  moving ? &normal_dot_mesh_velocity : nullptr);
            },
            fields);
        [&]<size_t... Is>(std::index_sequence<Is...> /*meta*/) {
          const auto write = [f, e](const auto& batch, const auto& value) {
            for (size_t c = 0; c < value.size(); ++c) {
              batch[c](f, e) = value[c];
            }
          };
          (write(std::get<Is>(packaged), std::get<Is>(fields)), ...);
        }(std::make_index_sequence<tmpl::size<packaged_tags>::value>{});
      });
}

// The 1D projection from a DG mesh to all its subcells, or to the
// `ghost_zone_size` subcells next to the `side`
Matrix projection_to_subcells(const Mesh<1>& dg_mesh,
                              const size_t number_of_subcells,
                              const std::optional<size_t>& ghost_zone_size = {},
                              const Side side = Side::Lower) {
  const Matrix& full = evolution::dg::subcell::fd::projection_matrix(
      dg_mesh, number_of_subcells, Spectral::Quadrature::CellCentered,
      Spectral::Parity::Even);
  if (not ghost_zone_size.has_value()) {
    return full;
  }
  const size_t first_row =
      side == Side::Lower ? 0 : number_of_subcells - *ghost_zone_size;
  Matrix result(*ghost_zone_size, full.columns());
  for (size_t row = 0; row < *ghost_zone_size; ++row) {
    for (size_t column = 0; column < full.columns(); ++column) {
      result(row, column) = full(first_row + row, column);
    }
  }
  return result;
}

// The matrix that slices data with `number_of_points` points in one dimension
// to the point on the `side`
Matrix slice_to_face(const size_t number_of_points, const Side side) {
  Matrix result(1, number_of_points, 0.0);
  result(0, side == Side::Lower ? 0 : number_of_points - 1) = 1.0;
  return result;
}

// The components [`first`, `first + count`)
std::vector<size_t> components(const size_t first, const size_t count) {
  std::vector<size_t> result(count);
  for (size_t i = 0; i < count; ++i) {
    result[i] = first + i;
  }
  return result;
}

template <typename Tags>
constexpr size_t number_of_components() {
  return Variables<Tags>::number_of_independent_components;
}
}  // namespace

FdNeighborFaces::FdNeighborFaces(
    const Kokkos::DefaultExecutionSpace& exec, const size_t patch,
    const Mesh<3>& dg_mesh, const std::vector<Element<3>>& elements,
    const std::vector<Direction<3>>& face_directions,
    const std::vector<Face>& faces, const size_t number_of_rdmp_values,
    const Reconstructor& reconstructor,
    const evolution::dg::subcell::fd::ReconstructionMethod
        reconstruction_method,
    const VariableFixing::FixToAtmosphere<3>& fix_to_atmosphere)
    : dg_mesh_(dg_mesh),
      subcell_extents_(
          evolution::dg::subcell::fd::mesh(
              dg_mesh_,
              evolution::dg::auto_number_of_subcell_points_coefficients)
              .extents()),
      elements_(elements),
      face_directions_(face_directions),
      number_of_rdmp_values_(number_of_rdmp_values),
      faces_(faces) {
  if (faces_.empty()) {
    return;
  }
  if (reconstruction_method !=
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim) {
    ERROR(
        "DG patches with FD neighbors only support the DimByDim "
        "reconstruction from the subcells to the DG grid, but got "
        << reconstruction_method);
  }
  ghost_zone_size_ = reconstructor.ghost_zone_size();
  spacetime_reconstruction_degree_ =
      subcell::spacetime_reconstruction_degree(reconstructor);
  hydro_reconstructor_ = subcell::hydro_reconstructor_on_device(reconstructor);
  if (subcell::fix_neighbor_states_to_atmosphere(reconstructor)) {
    fix_to_atmosphere_ = fix_to_atmosphere.device_view();
  }
  status_ = decltype(status_){exec};
  const size_t number_of_points = dg_mesh_.number_of_grid_points();
  std::vector<std::optional<size_t>> index_of_slot(elements_.size());
  std::vector<std::optional<size_t>> index_of_device_slot(elements_.size());
  std::vector<size_t> device_slots{};
  std::vector<std::vector<size_t>> slots_in_direction(face_directions_.size());
  in_direction_.resize(face_directions_.size());
  for (size_t i = 0; i < faces_.size(); ++i) {
    const Face& face = faces_[i];
    if (face.slot >= elements_.size() or face.face >= face_directions_.size()) {
      ERROR("The face " << i << " with an FD neighbor is in slot " << face.slot
                        << " and direction " << face.face << ", but the patch "
                        << "has " << elements_.size() << " elements and "
                        << face_directions_.size() << " face directions");
    }
    if (face.on_device) {
      if (not index_of_device_slot[face.slot].has_value()) {
        index_of_device_slot[face.slot] = device_slots.size();
        device_slots.push_back(face.slot);
      }
      if (not alg::found(device_neighbor_patches_, face.neighbor_patch)) {
        device_neighbor_patches_.push_back(face.neighbor_patch);
      }
    } else {
      if (not index_of_slot[face.slot].has_value()) {
        index_of_slot[face.slot] = host_slots_.size();
        host_slots_.push_back(face.slot);
      }
      in_direction_[face.face].has_host_faces = true;
    }
    in_direction_[face.face].faces.push_back(i);
    slots_in_direction[face.face].push_back(face.slot);
  }
  slots_ = to_device(exec, host_slots_, "DG patch FD neighbor slots");
  evolved_ = PatchVariables<subcell::evolved_tags_on_device, PinnedSpace>{
      exec, number_of_points, host_slots_.size()};
  primitives_ = PatchVariables<hydro::grmhd_tags<DataVector>, PinnedSpace>{
      exec, number_of_points, host_slots_.size()};
  ghost_data_.resize(host_slots_.size());
  ghost_data_by_slot_.resize(elements_.size());
  std::ranges::sort(device_neighbor_patches_);

  // The outboxes for the FD patches of this process: the ghost variables of
  // the elements (as `PrimitiveGhostVariables`, on the DG grid) and the
  // packaged data on the faces
  const size_t ghost_variables_size =
      number_of_ghost_variables * number_of_points;
  constexpr size_t number_of_packaged_components =
      number_of_components<packaged_data_tags>();
  evolution::patches::DeviceOutbox ghost_variables_outbox{};
  evolution::patches::DeviceOutbox packaged_outbox{};
  std::vector<std::vector<evolution::patches::DeviceBlockCopies::Block>>
      packaged_writes(face_directions_.size());
  size_t packaged_total = 0;
  for (const Face& face : faces_) {
    if (not face.on_device) {
      continue;
    }
    const DirectionalId<3> key{face_directions_[face.face],
                               elements_[face.slot].id()};
    ghost_variables_outbox.faces.emplace(
        key, std::pair{*index_of_device_slot[face.slot] * ghost_variables_size,
                       ghost_variables_size});
    const size_t packaged_size =
        number_of_packaged_components *
        dg_mesh_.slice_away(face_directions_[face.face].dimension())
            .number_of_grid_points();
    const size_t packaged_offset = packaged_total;
    packaged_total += packaged_size;
    packaged_outbox.faces.emplace(key,
                                  std::pair{packaged_offset, packaged_size});
    // From the batch of the packaged data on the faces in the direction
    packaged_writes[face.face].push_back({.source = face.slot * packaged_size,
                                          .destination = packaged_offset,
                                          .size = packaged_size});
  }
  if (not device_slots.empty()) {
    device_slots_ = to_device(exec, device_slots, "DG patch FD neighbor slots");
    const auto allocate = [&exec](const size_t size) {
      return Kokkos::View<double*>{
          Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                             "DG patch outbox for FD patches"),
          size};
    };
    for (size_t buffer = 0; buffer < 2; ++buffer) {
      gsl::at(ghost_variables_outbox_, buffer) =
          allocate(device_slots.size() * ghost_variables_size);
      gsl::at(packaged_outbox_, buffer) = allocate(packaged_total);
    }
    for (size_t face = 0; face < face_directions_.size(); ++face) {
      if (not packaged_writes[face].empty()) {
        in_direction_[face].packaged_writes =
            evolution::patches::DeviceBlockCopies{exec, packaged_writes[face]};
      }
    }
    ghost_variables_outbox.buffers = ghost_variables_outbox_;
    packaged_outbox.buffers = packaged_outbox_;
    evolution::patches::publish_device_outbox(
        patch, "dg_ghost_variables", std::move(ghost_variables_outbox));
    evolution::patches::publish_device_outbox(patch, "dg_packaged",
                                              std::move(packaged_outbox));
  }

  constexpr size_t mesh_velocity_component =
      first_component<domain::Tags::MeshVelocityTensor<3>>(geometry_tags{});
  constexpr size_t normal_covector_component =
      first_component<evolution::dg::Tags::NormalCovector<3>>(
          face_normal_tags{});
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    InDirection& in_direction = in_direction_[face];
    const size_t number_of_faces = in_direction.faces.size();
    if (number_of_faces == 0) {
      continue;
    }
    const Direction<3>& direction = face_directions_[face];
    const size_t dimension = direction.dimension();
    in_direction.slots =
        to_device(exec, slots_in_direction[face], "DG patch FD neighbor faces");
    // The operators, with the dimensions of the faces in order
    std::array<Matrix, 3> to_slab{};
    std::array<Matrix, 3> to_face{};
    std::array<Matrix, 3> face_to_face{};
    std::array<Matrix, 3> to_dg_face{};
    Index<3> dg_face_extents{};
    Index<3> subcell_face_extents{};
    size_t face_dimension = 0;
    for (size_t d = 0; d < 3; ++d) {
      if (d == dimension) {
        gsl::at(to_slab, d) = projection_to_subcells(
            dg_mesh_.slice_through(d), subcell_extents_[d], ghost_zone_size_,
            direction.side());
        gsl::at(to_face, d) =
            slice_to_face(dg_mesh_.extents(d), direction.side());
        continue;
      }
      gsl::at(to_slab, d) = projection_to_subcells(dg_mesh_.slice_through(d),
                                                   subcell_extents_[d]);
      gsl::at(to_face, d) = gsl::at(to_slab, d);
      gsl::at(face_to_face, face_dimension) = gsl::at(to_slab, d);
      gsl::at(to_dg_face, face_dimension) =
          evolution::dg::subcell::fd::reconstruction_matrix(
              dg_mesh_.slice_through(d), Index<1>{subcell_extents_[d]});
      dg_face_extents[face_dimension] = dg_mesh_.extents(d);
      subcell_face_extents[face_dimension] = subcell_extents_[d];
      ++face_dimension;
    }
    dg_face_extents[2] = 1;
    subcell_face_extents[2] = 1;
    in_direction.slab_spacetime = DeviceApplyMatrices{
        to_slab, dg_mesh_.extents(),
        components(0, number_of_components<subcell::gh_tags_on_device>())};
    in_direction.slab_primitives =
        DeviceApplyMatrices{to_slab, dg_mesh_.extents()};
    in_direction.face_gammas =
        DeviceApplyMatrices{to_face,
                            dg_mesh_.extents(),
                            {first_component<gh::Tags::ConstraintGamma1>(
                                 VolumeTermsOnDevice::gamma_tags{}),
                             first_component<gh::Tags::ConstraintGamma2>(
                                 VolumeTermsOnDevice::gamma_tags{})}};
    in_direction.face_mesh_velocity = DeviceApplyMatrices{
        to_face, dg_mesh_.extents(), components(mesh_velocity_component, 3)};
    in_direction.face_normals =
        DeviceApplyMatrices{face_to_face, dg_face_extents,
                            components(normal_covector_component, 3)};
    in_direction.to_dg_face =
        DeviceApplyMatrices{to_dg_face, subcell_face_extents};
    in_direction.hydro_reconstructor = hydro_reconstructor_;

    const size_t slab_points =
        in_direction.slab_spacetime.destination_extents().product();
    const size_t dg_face_points = dg_face_extents.product();
    const size_t subcell_face_points = subcell_face_extents.product();
    in_direction.evolved = PatchVariables<subcell::evolved_tags_on_device>{
        exec, number_of_points, number_of_faces};
    in_direction.primitives = PatchVariables<hydro::grmhd_tags<DataVector>>{
        exec, number_of_points, number_of_faces};
    in_direction.gammas = PatchVariables<VolumeTermsOnDevice::gamma_tags>{
        exec, number_of_points, number_of_faces};
    in_direction.geometry =
        PatchVariables<geometry_tags>{exec, number_of_points, number_of_faces};
    in_direction.normals =
        PatchVariables<face_normal_tags>{exec, dg_face_points, number_of_faces};
    in_direction.slab_spacetime_vars =
        PatchVariables<subcell::gh_tags_on_device>{exec, slab_points,
                                                   number_of_faces};
    in_direction.slab_primitive_vars =
        PatchVariables<hydro::grmhd_tags<DataVector>>{exec, slab_points,
                                                      number_of_faces};
    in_direction.gammas_on_faces = PatchVariables<face_gamma_tags>{
        exec, subcell_face_points, number_of_faces};
    in_direction.mesh_velocity_on_faces =
        PatchVariables<face_mesh_velocity_tags>{exec, subcell_face_points,
                                                number_of_faces};
    in_direction.conormal_on_faces = PatchVariables<face_conormal_tags>{
        exec, subcell_face_points, number_of_faces};
    const size_t ghost_cells_size =
        number_of_faces * number_of_ghost_variables * slab_points;
    in_direction.host_ghost_cells = Kokkos::View<double*, PinnedSpace>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "DG patch FD neighbors' ghost cells"),
        ghost_cells_size};
    in_direction.ghost_cells = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "DG patch FD neighbors' ghost cells"),
        ghost_cells_size};
    const size_t number_of_lines = number_of_faces * subcell_face_points;
    in_direction.padded_lines = ::fd::device::make_volume_view(
        exec, "DG patch FD neighbor lines", number_of_lines,
        number_of_ghost_variables, Index<1>{1}, ghost_zone_size_);
    in_direction.line_cells = ::fd::device::make_volume_view(
        exec, "DG patch FD neighbor line cells", number_of_lines,
        number_of_ghost_variables, Index<1>{1});
    in_direction.upper_side_of_line_faces = ::fd::device::make_volume_view(
        exec, "DG patch FD neighbor line faces", number_of_lines,
        number_of_ghost_variables, Index<1>{2});
    in_direction.lower_side_of_line_faces = ::fd::device::make_volume_view(
        exec, "DG patch FD neighbor line faces", number_of_lines,
        number_of_ghost_variables, Index<1>{2});
    in_direction.reconstructed =
        PatchVariables<ValenciaDivClean::fd::reconstruction_face_tags>{
            exec, subcell_face_points, number_of_faces};
    in_direction.reconstructed_spacetime =
        PatchVariables<subcell::gh_tags_on_device>{exec, subcell_face_points,
                                                   number_of_faces};
    in_direction.gh_packaged = PatchVariables<gh_packaged_data_tags>{
        exec, subcell_face_points, number_of_faces};
    in_direction.hll_packaged = PatchVariables<hll_packaged_data_tags>{
        exec, subcell_face_points, number_of_faces};
    in_direction.dg_packaged = PatchVariables<packaged_data_tags>{
        exec, dg_face_points, number_of_faces};
  }
  exec.fence("DG patch FD neighbor faces");
}

void FdNeighborFaces::gather(
    const Kokkos::DefaultExecutionSpace& exec,
    const PatchVariables<subcell::evolved_tags_on_device>& evolved_variables,
    const PatchVariables<hydro::grmhd_tags<DataVector>>& primitives,
    const PatchVariables<VolumeTermsOnDevice::gamma_tags>& gammas,
    const PatchVariables<geometry_tags>& geometry, const bool mesh_is_moving,
    const std::vector<PatchVariables<face_normal_tags>>& normals,
    const std::vector<PatchVariables<packaged_data_tags>>& packaged_data,
    const size_t buffer) {
  if (faces_.empty()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::gather"};
  using evolution::dg::dg_patch::gather_device_elements;
  using evolution::dg::dg_patch::gather_elements;
  // For the ghost data sent in messages
  if (not host_slots_.empty()) {
    gather_elements(exec, evolved_.view(), evolved_variables.view(), slots_);
    gather_elements(exec, primitives_.view(), primitives.view(), slots_);
  }
  // The outboxes for the FD patches of this process
  if (device_slots_.extent(0) > 0) {
    if (buffer > 1) {
      ERROR("There is no buffer " << buffer << " of the outboxes");
    }
    write_ghost_variables(exec, gsl::at(ghost_variables_outbox_, buffer),
                          evolved_variables.view(), primitives.view(),
                          device_slots_);
    for (size_t face = 0; face < face_directions_.size(); ++face) {
      const auto& writes = in_direction_[face].packaged_writes;
      if (not writes.empty()) {
        const auto& source = packaged_data[face].view();
        writes.apply(exec, gsl::at(packaged_outbox_, buffer),
                     Kokkos::View<const double*>{source.data(), source.span()});
      }
    }
  }
  // The projections of the data of the elements
  mesh_is_moving_ = mesh_is_moving;
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    InDirection& in_direction = in_direction_[face];
    if (in_direction.faces.empty()) {
      continue;
    }
    const auto& slots = in_direction.slots;
    gather_device_elements(exec, in_direction.evolved.view(),
                           evolved_variables.view(), slots);
    gather_device_elements(exec, in_direction.primitives.view(),
                           primitives.view(), slots);
    gather_device_elements(exec, in_direction.gammas.view(), gammas.view(),
                           slots);
    gather_device_elements(exec, in_direction.normals.view(),
                           normals[face].view(), slots);
    in_direction.slab_spacetime.apply(exec,
                                      in_direction.slab_spacetime_vars.view(),
                                      in_direction.evolved.view());
    in_direction.slab_primitives.apply(exec,
                                       in_direction.slab_primitive_vars.view(),
                                       in_direction.primitives.view());
    in_direction.face_gammas.apply(exec, in_direction.gammas_on_faces.view(),
                                   in_direction.gammas.view());
    in_direction.face_normals.apply(exec, in_direction.conormal_on_faces.view(),
                                    in_direction.normals.view());
    if (mesh_is_moving_) {
      gather_device_elements(exec, in_direction.geometry.view(),
                             geometry.view(), slots);
      in_direction.face_mesh_velocity.apply(
          exec, in_direction.mesh_velocity_on_faces.view(),
          in_direction.geometry.view());
    }
  }
}

const std::vector<gsl::span<const double>>& FdNeighborFaces::ghost_data() {
  if (faces_.empty()) {
    return ghost_data_by_slot_;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::ghost_data"};
  Parallel::parallel_for_on_node(host_slots_.size(), [this](const size_t i) {
    Variables<hydro::grmhd_tags<DataVector>> primitives{};
    set_data_ref_to_element(make_not_null(&primitives), primitives_, i);
    Variables<subcell::evolved_tags_on_device> evolved{};
    set_data_ref_to_element(make_not_null(&evolved), evolved_, i);
    // As `prepare_neighbor_data` with the ghost data on the DG grid
    ghost_data_[i] = subcell::PrimitiveGhostVariables::apply(
        primitives, get<gr::Tags::SpacetimeMetric<DataVector, 3>>(evolved),
        get<gh::Tags::Phi<DataVector, 3>>(evolved),
        get<gh::Tags::Pi<DataVector, 3>>(evolved), number_of_rdmp_values_);
    std::fill(ghost_data_[i].end() -
                  static_cast<std::ptrdiff_t>(number_of_rdmp_values_),
              ghost_data_[i].end(), 0.0);
    ghost_data_by_slot_[host_slots_[i]] = {ghost_data_[i].data(),
                                           ghost_data_[i].size()};
  });
  return ghost_data_by_slot_;
}

void FdNeighborFaces::reconstruct(
    const Kokkos::DefaultExecutionSpace& exec,
    const std::function<const DataVector&(size_t)>& neighbor_data,
    const std::vector<std::pair<size_t, size_t>>& notices, const Hll& hll,
    const EquationOfState& equation_of_state) {
  if (faces_.empty()) {
    return;
  }
  const Kokkos::Profiling::ScopedRegion region{
      "GhValenciaDivClean::dg_patch::FdNeighborFaces::reconstruct"};
  if (not ghost_cell_reads_built_) {
    build_ghost_cell_reads(exec);
  }
  // The ghost cells of the neighbors whose data isn't exchanged in device
  // memory, without their RDMP data, into pinned memory, on the PEs of the
  // node that are idle
  Parallel::parallel_for_on_node(
      face_directions_.size(), [&](const size_t face) {
        InDirection& in_direction = in_direction_[face];
        if (not in_direction.has_host_faces) {
          return;
        }
        const size_t size =
            in_direction.host_ghost_cells.extent(0) / in_direction.faces.size();
        for (size_t k = 0; k < in_direction.faces.size(); ++k) {
          const Face& neighbor_face = faces_[in_direction.faces[k]];
          if (neighbor_face.on_device) {
            continue;
          }
          const DataVector& data = neighbor_data(neighbor_face.host_face);
          if (data.size() != size + number_of_rdmp_values_) {
            ERROR("Got " << data.size()
                         << " values from the FD neighbor of element "
                         << elements_[neighbor_face.slot].id()
                         << " in direction " << face_directions_[face]
                         << " instead of " << size << " ghost values and "
                         << number_of_rdmp_values_ << " RDMP values");
          }
          std::copy_n(data.begin(), size,
                      &in_direction.host_ghost_cells(k * size));
        }
      });
  status_.reset(exec);
  for (size_t face = 0; face < face_directions_.size(); ++face) {
    if (not in_direction_[face].faces.empty()) {
      reconstruct_in_direction(exec, face, notices, hll, equation_of_state);
    }
  }
  status_.copy_to_host(exec);
}

void FdNeighborFaces::build_ghost_cell_reads(
    const Kokkos::DefaultExecutionSpace& exec) {
  for (InDirection& in_direction : in_direction_) {
    const size_t number_of_faces = in_direction.faces.size();
    if (number_of_faces == 0) {
      continue;
    }
    const size_t size = in_direction.ghost_cells.extent(0) / number_of_faces;
    // The faces of each FD patch
    std::vector<std::vector<evolution::patches::DeviceBlockCopies::Block>>
        blocks{};
    for (size_t k = 0; k < number_of_faces; ++k) {
      const Face& face = faces_[in_direction.faces[k]];
      if (not face.on_device) {
        continue;
      }
      auto it =
          std::ranges::find(in_direction.neighbor_patches, face.neighbor_patch);
      if (it == in_direction.neighbor_patches.end()) {
        in_direction.neighbor_patches.push_back(face.neighbor_patch);
        in_direction.neighbor_outboxes.push_back(
            evolution::patches::published_device_outbox(face.neighbor_patch,
                                                        "fd_ghost_cells")
                .buffers);
        blocks.emplace_back();
        it = std::prev(in_direction.neighbor_patches.end());
      }
      const auto index = static_cast<size_t>(
          std::distance(in_direction.neighbor_patches.begin(), it));
      const auto outbox = evolution::patches::published_device_outbox(
          face.neighbor_patch, "fd_ghost_cells");
      const auto published = outbox.faces.find(face.neighbor_face);
      if (published == outbox.faces.end() or published->second.second != size) {
        ERROR("The FD patch " << face.neighbor_patch << " doesn't publish "
                              << size << " ghost values of its face "
                              << face.neighbor_face << " with the element "
                              << elements_[face.slot].id());
      }
      blocks[index].push_back({.source = published->second.first,
                               .destination = k * size,
                               .size = size});
    }
    for (const auto& patch_blocks : blocks) {
      in_direction.ghost_cell_reads.emplace_back(exec, patch_blocks);
    }
  }
  ghost_cell_reads_built_ = true;
}

void FdNeighborFaces::reconstruct_in_direction(
    const Kokkos::DefaultExecutionSpace& exec, const size_t face,
    const std::vector<std::pair<size_t, size_t>>& notices, const Hll& hll,
    const EquationOfState& equation_of_state) {
  InDirection& in_direction = in_direction_[face];
  const Direction<3>& direction = face_directions_[face];
  const bool upper = direction.side() == Side::Upper;
  // The ghost cells from the host, and then those in the outboxes of the FD
  // patches of this process, which the copy from the host overwrites
  if (in_direction.has_host_faces) {
    Kokkos::deep_copy(exec, in_direction.ghost_cells,
                      in_direction.host_ghost_cells);
  }
  for (size_t i = 0; i < in_direction.neighbor_patches.size(); ++i) {
    const size_t neighbor_patch = in_direction.neighbor_patches[i];
    const auto notice = std::ranges::find_if(
        notices, [neighbor_patch](const std::pair<size_t, size_t>& entry) {
          return entry.first == neighbor_patch;
        });
    if (notice == notices.end() or notice->second > 1) {
      ERROR("No notice of the data of the FD patch " << neighbor_patch
                                                     << " in device memory");
    }
    in_direction.ghost_cell_reads[i].apply(
        exec, in_direction.ghost_cells,
        gsl::at(in_direction.neighbor_outboxes[i], notice->second));
  }
  const size_t subcell_face_points =
      in_direction.reconstructed.number_of_grid_points();

  // 1. The lines of cells through the faces
  fill_lines(exec, in_direction.padded_lines, in_direction.line_cells,
             in_direction.slab_spacetime_vars.view(),
             in_direction.slab_primitive_vars.view(), in_direction.ghost_cells,
             face_points(in_direction.slab_spacetime.destination_extents(),
                         direction.dimension()),
             subcell_face_points, ghost_zone_size_, upper);

  // 2. The reconstruction along the lines: the hydro variables as the FD
  // patches reconstruct them and the GH variables unlimited, as the
  // reconstructors on the host do
  const ::fd::device::SplitVolumeView lines{
      .interior = in_direction.line_cells, .padded = in_direction.padded_lines};
  const auto variables = [](const ::fd::device::VolumeView& view,
                            const size_t begin, const size_t end) {
    return ::fd::device::StridedVolumeView{
        Kokkos::subview(view, Kokkos::ALL(), Kokkos::make_pair(begin, end),
                        Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL())};
  };
  in_direction.hydro_reconstructor.reconstruct<1>(
      exec,
      {{variables(in_direction.upper_side_of_line_faces, 0,
                  number_of_hydro_ghost_variables)}},
      {{variables(in_direction.lower_side_of_line_faces, 0,
                  number_of_hydro_ghost_variables)}},
      ::fd::device::variable_range(lines, 0, number_of_hydro_ghost_variables),
      Index<1>{1});
  reconstruct_spacetime(
      exec, spacetime_reconstruction_degree_,
      variables(in_direction.upper_side_of_line_faces,
                number_of_hydro_ghost_variables, number_of_ghost_variables),
      variables(in_direction.lower_side_of_line_faces,
                number_of_hydro_ghost_variables, number_of_ghost_variables),
      ::fd::device::variable_range(lines, number_of_hydro_ghost_variables,
                                   number_of_ghost_variables));
  extract_neighbor_side(exec, in_direction.reconstructed.view(),
                        in_direction.reconstructed_spacetime.view(),
                        in_direction.upper_side_of_line_faces,
                        in_direction.lower_side_of_line_faces,
                        subcell_face_points, upper);

  // 3. The spacetime variables on the faces
  auto& reconstructed = in_direction.reconstructed;
  fd::spacetime_on_faces_on_device(
      exec, get<::Tags::PatchView<gr::Tags::Lapse<DataVector>>>(reconstructed),
      get<::Tags::PatchView<gr::Tags::Shift<DataVector, 3>>>(reconstructed),
      get<::Tags::PatchView<gr::Tags::SpatialMetric<DataVector, 3>>>(
          reconstructed),
      get<::Tags::PatchView<gr::Tags::SqrtDetSpatialMetric<DataVector>>>(
          reconstructed),
      get<::Tags::PatchView<gr::Tags::InverseSpatialMetric<DataVector, 3>>>(
          reconstructed),
      get<::Tags::PatchView<gr::Tags::SpacetimeMetric<DataVector, 3>>>(
          in_direction.reconstructed_spacetime));

  // 4. The packaged data on the subcell faces
  const auto conormal =
      get<::Tags::PatchView<evolution::dg::Tags::NormalCovector<3>>>(
          in_direction.conormal_on_faces);
  const auto mesh_velocity =
      get<::Tags::PatchView<domain::Tags::MeshVelocityTensor<3>>>(
          in_direction.mesh_velocity_on_faces);
  ValenciaDivClean::BoundaryCorrections::
      package_data_from_reconstruction_on_device(
          exec, make_not_null(&in_direction.hll_packaged),
          make_not_null(&status_), reconstructed, conormal, -1.0,
          mesh_is_moving_ ? &mesh_velocity : nullptr, hll, equation_of_state,
          fix_to_atmosphere_.has_value() ? &*fix_to_atmosphere_ : nullptr,
          nullptr, &in_direction.use_hydro_speeds);
  gh_package_data(
      exec, make_not_null(&in_direction.gh_packaged),
      in_direction.reconstructed_spacetime, reconstructed,
      in_direction.gammas_on_faces, conormal,
      mesh_is_moving_
          ? std::optional<
                Batch<domain::Tags::MeshVelocityTensor<3>>>{mesh_velocity}
          : std::nullopt);

  // 5. The packaged data on the DG faces
  constexpr size_t number_of_gh_packaged =
      number_of_components<gh_packaged_data_tags>();
  constexpr size_t number_of_packaged =
      number_of_components<packaged_data_tags>();
  const auto& dg_packaged = in_direction.dg_packaged.view();
  in_direction.to_dg_face.apply(
      exec,
      Kokkos::subview(dg_packaged, Kokkos::ALL(),
                      Kokkos::make_pair(0_st, number_of_gh_packaged),
                      Kokkos::ALL()),
      in_direction.gh_packaged.view());
  in_direction.to_dg_face.apply(
      exec,
      Kokkos::subview(
          dg_packaged, Kokkos::ALL(),
          Kokkos::make_pair(number_of_gh_packaged, number_of_packaged),
          Kokkos::ALL()),
      in_direction.hll_packaged.view());
}

void FdNeighborFaces::scatter_exterior(
    const Kokkos::DefaultExecutionSpace& exec, const size_t face,
    const Kokkos::View<double***, Kokkos::LayoutLeft>& exterior) const {
  if (face >= in_direction_.size() or in_direction_[face].faces.empty()) {
    return;
  }
  const InDirection& in_direction = in_direction_[face];
  evolution::dg::dg_patch::scatter_device_elements(
      exec, exterior, in_direction.dg_packaged.view(), in_direction.slots);
}

void FdNeighborFaces::check_last_step() const {
  if (faces_.empty() or not status_.failed()) {
    return;
  }
  ::VariableFixing::error_fixing_to_atmosphere_on_device(
      status_, subcell_extents_.slice_away(0).product(),
      "a face of a DG patch element with an FD neighbor (reconstructing the "
      "neighbor's data)");
}
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
