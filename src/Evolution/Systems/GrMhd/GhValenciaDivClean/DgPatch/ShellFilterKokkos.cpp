// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/GhValenciaDivClean/DgPatch/ShellFilterKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/FilterKokkos.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/TensorYlmFilterKokkos.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Tags.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/Subcell/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/SphericalShell.hpp"
#include "NumericalAlgorithms/Spectral/Filtering.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/TensorYlm/Filter.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeString.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::GhValenciaDivClean::dg_patch {
namespace {
using evolution::dg::dg_patch::DeviceShellFilter;
using evolution::dg::dg_patch::DeviceTensorYlmFilter;
using MatrixKind = DeviceTensorYlmFilter::MatrixKind;
using Transform = DeviceTensorYlmFilter::Transform;
using FilterTags = typename fd_patch::System::variables_tag::tags_list;
static_assert(std::is_same_v<FilterTags, subcell::evolved_tags_on_device>,
              "The filter acts on the evolved variables on the device, which "
              "must be the variables of the system.");

// The index of the first component of `Tag` in `FilterTags`
template <typename Tag>
uint32_t first_component() {
  uint32_t result = 0;
  bool found = false;
  tmpl::for_each<FilterTags>(
      [&result, &found]<typename T>(const tmpl::type_<T> /*meta*/) {
        if (std::is_same_v<T, Tag>) {
          found = true;
        }
        if (not found) {
          result += static_cast<uint32_t>(T::type::size());
        }
      });
  return result;
}

// The flat index of source indices (i0, i1, i2) in `Transform::sources`
constexpr size_t flat(const size_t i0, const size_t i1 = 0,
                      const size_t i2 = 0) {
  return i0 + 3 * (i1 + 3 * i2);
}

Transform transform(const uint32_t rank, const bool upper_indices,
                    const std::array<size_t, 3>& free_indices) {
  Transform result{};
  result.rank = rank;
  result.upper_indices = upper_indices;
  for (size_t i = 0; i < 3; ++i) {
    result.free_indices[i] = static_cast<uint32_t>(gsl::at(free_indices, i));
  }
  return result;
}
}  // namespace

ShellFilterPieces shell_filter_pieces() {
  using metric_tag = gr::Tags::SpacetimeMetric<DataVector, 3>;
  using pi_tag = gh::Tags::Pi<DataVector, 3>;
  using phi_tag = gh::Tags::Phi<DataVector, 3>;
  using Spacetime = tnsr::aa<double, 3>;
  using SpacetimePhi = tnsr::iaa<double, 3>;
  using Vector = tnsr::i<double, 3>;
  using Symmetric = tnsr::ii<double, 3>;
  using General = tnsr::ij<double, 3>;
  using ThirdRank = tnsr::ijj<double, 3>;

  ShellFilterPieces result{};
  auto& pieces = result.pieces;
  auto& to_pieces = result.to_pieces;
  const auto add_piece = [&pieces, &to_pieces](const size_t components,
                                               const MatrixKind kind) {
    pieces.push_back({to_pieces.size(), components, kind});
    return to_pieces.size();
  };

  // The GH pieces, in the order of `gh_spatial_vars_list`: g_00, g_k0, g_kj,
  // Pi_00, Pi_k0, Pi_kj, Phi_k00, Phi_ki0, Phi_kij
  std::array<size_t, 9> gh_pieces{};
  for (size_t tensor = 0; tensor < 2; ++tensor) {
    const uint32_t source =
        tensor == 0 ? first_component<metric_tag>() : first_component<pi_tag>();
    const auto component = [source](const size_t a, const size_t b) {
      return source + static_cast<uint32_t>(Spacetime::get_storage_index(a, b));
    };
    gsl::at(gh_pieces, 3 * tensor) = add_piece(1, MatrixKind::Scalar);
    to_pieces.push_back(transform(0, false, {}));
    to_pieces.back().sources[0] = component(0, 0);
    gsl::at(gh_pieces, 3 * tensor + 1) = add_piece(3, MatrixKind::I);
    for (size_t k = 0; k < 3; ++k) {
      to_pieces.push_back(transform(1, false, {k, 0, 0}));
      for (size_t i = 0; i < 3; ++i) {
        to_pieces.back().sources[flat(i)] = component(i + 1, 0);
      }
    }
    gsl::at(gh_pieces, 3 * tensor + 2) = add_piece(6, MatrixKind::Ii);
    for (size_t c = 0; c < Symmetric::size(); ++c) {
      const auto index = Symmetric::structure::get_canonical_tensor_index(c);
      to_pieces.push_back(transform(2, false, {index[0], index[1], 0}));
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
          to_pieces.back().sources[flat(i, j)] = component(i + 1, j + 1);
        }
      }
    }
  }
  const uint32_t phi_source = first_component<phi_tag>();
  const auto phi_component = [phi_source](const size_t k, const size_t a,
                                          const size_t b) {
    return phi_source +
           static_cast<uint32_t>(SpacetimePhi::get_storage_index(k, a, b));
  };
  gsl::at(gh_pieces, 6) = add_piece(3, MatrixKind::I);
  for (size_t k = 0; k < 3; ++k) {
    to_pieces.push_back(transform(1, false, {k, 0, 0}));
    for (size_t a = 0; a < 3; ++a) {
      to_pieces.back().sources[flat(a)] = phi_component(a, 0, 0);
    }
  }
  gsl::at(gh_pieces, 7) = add_piece(9, MatrixKind::Ij);
  for (size_t c = 0; c < General::size(); ++c) {
    const auto index = General::structure::get_canonical_tensor_index(c);
    to_pieces.push_back(transform(2, false, {index[0], index[1], 0}));
    for (size_t a = 0; a < 3; ++a) {
      for (size_t b = 0; b < 3; ++b) {
        to_pieces.back().sources[flat(a, b)] = phi_component(a, b + 1, 0);
      }
    }
  }
  gsl::at(gh_pieces, 8) = add_piece(18, MatrixKind::Kii);
  for (size_t c = 0; c < ThirdRank::size(); ++c) {
    const auto index = ThirdRank::structure::get_canonical_tensor_index(c);
    to_pieces.push_back(transform(3, false, {index[0], index[1], index[2]}));
    for (size_t a = 0; a < 3; ++a) {
      for (size_t b = 0; b < 3; ++b) {
        for (size_t d = 0; d < 3; ++d) {
          to_pieces.back().sources[flat(a, b, d)] =
              phi_component(a, b + 1, d + 1);
        }
      }
    }
  }

  // The ValenciaDivClean variables: scalars, and the lower and upper vectors
  // TildeS and TildeB, which are both filtered by the vector matrix
  std::vector<std::pair<uint32_t, size_t>> valencia_pieces{};
  const auto add_scalar = [&](const uint32_t source) {
    valencia_pieces.emplace_back(source, add_piece(1, MatrixKind::Scalar));
    to_pieces.push_back(transform(0, false, {}));
    to_pieces.back().sources[0] = source;
  };
  const auto add_vector = [&](const uint32_t source, const bool upper) {
    valencia_pieces.emplace_back(source, add_piece(3, MatrixKind::I));
    for (size_t k = 0; k < 3; ++k) {
      to_pieces.push_back(transform(1, upper, {k, 0, 0}));
      for (size_t i = 0; i < 3; ++i) {
        to_pieces.back().sources[flat(i)] =
            source + static_cast<uint32_t>(Vector::get_storage_index(i));
      }
    }
  };
  add_scalar(first_component<ValenciaDivClean::Tags::TildeD>());
  add_scalar(first_component<ValenciaDivClean::Tags::TildeYe>());
  add_scalar(first_component<ValenciaDivClean::Tags::TildeTau>());
  add_vector(first_component<ValenciaDivClean::Tags::TildeS<>>(), false);
  add_vector(first_component<ValenciaDivClean::Tags::TildeB<>>(), true);
  add_scalar(first_component<ValenciaDivClean::Tags::TildePhi>());

  // The variables from the pieces
  auto& from_pieces = result.from_pieces;
  from_pieces.resize(Variables<FilterTags>::number_of_independent_components);
  for (size_t tensor = 0; tensor < 2; ++tensor) {
    const uint32_t first =
        tensor == 0 ? first_component<metric_tag>() : first_component<pi_tag>();
    for (size_t c = 0; c < Spacetime::size(); ++c) {
      const auto index = Spacetime::structure::get_canonical_tensor_index(c);
      // Spatial index i of the component (a, b) = (i + 1, 0) or (0, i + 1)
      Transform& t = from_pieces[first + c];
      if (index[0] == 0 and index[1] == 0) {
        t = transform(0, false, {});
        t.sources[0] = static_cast<uint32_t>(gsl::at(gh_pieces, 3 * tensor));
      } else if (index[0] == 0 or index[1] == 0) {
        t = transform(1, false, {std::max(index[0], index[1]) - 1, 0, 0});
        for (size_t s = 0; s < 3; ++s) {
          t.sources[flat(s)] =
              static_cast<uint32_t>(gsl::at(gh_pieces, 3 * tensor + 1) + s);
        }
      } else {
        t = transform(2, false, {index[0] - 1, index[1] - 1, 0});
        for (size_t s = 0; s < 3; ++s) {
          for (size_t u = 0; u < 3; ++u) {
            t.sources[flat(s, u)] =
                static_cast<uint32_t>(gsl::at(gh_pieces, 3 * tensor + 2) +
                                      Symmetric::get_storage_index(s, u));
          }
        }
      }
    }
  }
  for (size_t c = 0; c < SpacetimePhi::size(); ++c) {
    const auto index = SpacetimePhi::structure::get_canonical_tensor_index(c);
    const size_t a = std::max(index[1], index[2]);
    const size_t b = std::min(index[1], index[2]);
    Transform& t = from_pieces[phi_source + c];
    if (a == 0) {
      t = transform(1, false, {index[0], 0, 0});
      for (size_t s = 0; s < 3; ++s) {
        t.sources[flat(s)] = static_cast<uint32_t>(gsl::at(gh_pieces, 6) + s);
      }
    } else if (b == 0) {
      t = transform(2, false, {index[0], a - 1, 0});
      for (size_t s = 0; s < 3; ++s) {
        for (size_t u = 0; u < 3; ++u) {
          t.sources[flat(s, u)] = static_cast<uint32_t>(
              gsl::at(gh_pieces, 7) + General::get_storage_index(s, u));
        }
      }
    } else {
      t = transform(3, false, {index[0], a - 1, b - 1});
      for (size_t s = 0; s < 3; ++s) {
        for (size_t u = 0; u < 3; ++u) {
          for (size_t v = 0; v < 3; ++v) {
            t.sources[flat(s, u, v)] = static_cast<uint32_t>(
                gsl::at(gh_pieces, 8) + ThirdRank::get_storage_index(s, u, v));
          }
        }
      }
    }
  }
  for (const auto& [source, first_piece_component] : valencia_pieces) {
    const auto piece_it = std::ranges::find_if(pieces, [&](const auto& piece) {
      return piece.first_component == first_piece_component;
    });
    const bool upper =
        source == first_component<ValenciaDivClean::Tags::TildeB<>>();
    for (size_t k = 0; k < piece_it->number_of_components; ++k) {
      Transform& t = from_pieces[source + k];
      if (piece_it->number_of_components == 1) {
        t = transform(0, false, {});
        t.sources[0] = static_cast<uint32_t>(first_piece_component);
      } else {
        t = transform(1, upper, {k, 0, 0});
        for (size_t s = 0; s < 3; ++s) {
          t.sources[flat(s)] = static_cast<uint32_t>(first_piece_component + s);
        }
      }
    }
  }
  return result;
}

evolution::dg::dg_patch::DeviceShellFilter make_device_shell_filter(
    const Kokkos::DefaultExecutionSpace& exec,
    const Filters::SphericalShell<FilterTags>& filter, const Mesh<3>& mesh,
    const std::vector<Direction<3>>& face_directions, std::vector<size_t> slots,
    const size_t number_of_elements) {
  const evolution::dg::dg_patch::DeviceFilter::Schedule schedule{
      .volume_on_substep = filter.apply_volume_filter_on_substep(),
      .volume_on_step = filter.apply_volume_filter_on_this_step(0),
      .boundary_on_substep = filter.apply_boundary_filter_on_substep(),
      .boundary_on_step = filter.apply_boundary_filter_on_this_step(0)};
  const bool filters_volume =
      schedule.volume_on_substep or schedule.volume_on_step;
  const bool filters_faces =
      schedule.boundary_on_substep or schedule.boundary_on_step;
  const size_t l_max = mesh.extents(1) - 1;
  ylm::TensorYlm::FilterMatrixHolder matrices{};
  ylm::TensorYlm::fill_tensor_ylm_filters<FilterTags>(
      make_not_null(&matrices), l_max, filter.num_modes_to_kill(),
      filter.angular_half_power(),
      ylm::TensorYlm::CoefficientNormalization::Spherepack);
  std::optional<Matrix> radial_filter{};
  if (filter.radial_half_power().has_value()) {
    radial_filter = Spectral::filtering::exponential_filter(
        mesh.slice_through(0), 36.0,
        static_cast<unsigned>(*filter.radial_half_power()));
  }
  const ShellFilterPieces pieces = shell_filter_pieces();

  // The filter of the volume or a face (`direction`) for the `slots`, checked
  // against the host filter on one element with random values and the
  // Jacobians of a static mesh
  const auto make = [&](const std::optional<Direction<3>>& direction) {
    DeviceTensorYlmFilter checked{mesh,
                                  direction,
                                  pieces.pieces,
                                  pieces.to_pieces,
                                  pieces.from_pieces,
                                  matrices,
                                  radial_filter,
                                  {0},
                                  1};
    const size_t number_of_points =
        direction.has_value()
            ? mesh.slice_away(direction->dimension()).number_of_grid_points()
            : mesh.number_of_grid_points();
    Variables<FilterTags> values{number_of_points};
    std::mt19937 generator{1};
    std::uniform_real_distribution<double> distribution{-1.0, 1.0};
    const gsl::span<double> data{values.data(), values.size()};
    for (double& value : data) {
      value = distribution(generator);
    }
    const Kokkos::View<double***, Kokkos::LayoutLeft> device_values{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "make_device_shell_filter values"),
        number_of_points,
        Variables<FilterTags>::number_of_independent_components, 1};
    const auto host_values = Kokkos::create_mirror_view(device_values);
    for (size_t i = 0; i < data.size(); ++i) {
      host_values(i % number_of_points, i / number_of_points, 0) = data[i];
    }
    Kokkos::deep_copy(exec, device_values, host_values);
    checked.apply(exec, device_values, std::nullopt);
    Kokkos::deep_copy(exec, host_values, device_values);
    exec.fence("make_device_shell_filter");

    InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>
        inverse_jacobian{number_of_points, 0.0};
    Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial> jacobian{
        number_of_points, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      inverse_jacobian.get(i, i) = 1.0;
      jacobian.get(i, i) = 1.0;
    }
    if (direction.has_value()) {
      filter.apply_on_boundary(make_not_null(&values),
                               mesh.on_interface(direction->dimension()),
                               inverse_jacobian, jacobian);
    } else {
      filter.apply_in_volume(make_not_null(&values), mesh, inverse_jacobian,
                             jacobian);
    }
    // The host filter may have replaced the storage of `values`
    const gsl::span<const double> expected{values.data(), values.size()};
    double difference = 0.0;
    double scale = 1.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      difference = std::max(
          difference,
          std::abs(host_values(i % number_of_points, i / number_of_points, 0) -
                   expected[i]));
      scale = std::max(scale, std::abs(expected[i]));
    }
    if (difference > 1.0e-11 * scale) {
      ERROR("The SphericalShell filter on the device differs from the host "
            << (direction.has_value()
                    ? std::string{MakeString{} << "on the face " << *direction}
                    : std::string{"in the volume"})
            << " of the mesh " << mesh << " by " << difference
            << " on random data.");
    }
    return DeviceTensorYlmFilter{mesh,
                                 direction,
                                 pieces.pieces,
                                 pieces.to_pieces,
                                 pieces.from_pieces,
                                 matrices,
                                 radial_filter,
                                 slots,
                                 number_of_elements};
  };

  std::optional<DeviceTensorYlmFilter> volume{};
  if (filters_volume) {
    volume = make(std::nullopt);
  }
  std::optional<std::vector<std::optional<DeviceTensorYlmFilter>>> faces{};
  if (filters_faces) {
    faces.emplace();
    for (const Direction<3>& direction : face_directions) {
      faces->emplace_back(make(direction));
    }
  }
  return DeviceShellFilter{std::move(volume), std::move(faces), schedule,
                           std::move(slots)};
}
}  // namespace grmhd::GhValenciaDivClean::dg_patch
#endif  // SPECTRE_KOKKOS
