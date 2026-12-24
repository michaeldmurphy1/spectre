// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/DgPatch/ShellFilterKokkos.hpp"

#ifdef SPECTRE_KOKKOS
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/DiscontinuousGalerkin/DgPatch/ShellFilterKokkos.hpp"
#include "Utilities/Gsl.hpp"

namespace gh {
void add_shell_filter_pieces(
    const gsl::not_null<evolution::dg::dg_patch::ShellFilterPieces*> pieces,
    const uint32_t spacetime_metric, const uint32_t pi, const uint32_t phi) {
  using MatrixKind = evolution::dg::dg_patch::ShellFilterPieces::MatrixKind;
  using Transform = evolution::dg::dg_patch::ShellFilterPieces::Transform;
  using Spacetime = tnsr::aa<double, 3>;
  using SpacetimePhi = tnsr::iaa<double, 3>;
  using Symmetric = tnsr::ii<double, 3>;
  using General = tnsr::ij<double, 3>;
  using ThirdRank = tnsr::ijj<double, 3>;
  using Pieces = evolution::dg::dg_patch::ShellFilterPieces;
  const auto transform = [](const uint32_t rank, const bool upper_indices,
                            const std::array<size_t, 3>& free_indices) {
    return Pieces::transform(rank, upper_indices, free_indices);
  };
  const auto flat = [](const size_t i0, const size_t i1 = 0,
                       const size_t i2 = 0) {
    return Pieces::flat(i0, i1, i2);
  };
  auto& result = *pieces;
  auto& to_pieces = result.to_pieces;
  const auto add_piece = [&result](const size_t components,
                                   const MatrixKind kind) {
    return result.add_piece(components, kind);
  };

  // The GH pieces, in the order of `gh_spatial_vars_list`: g_00, g_k0, g_kj,
  // Pi_00, Pi_k0, Pi_kj, Phi_k00, Phi_ki0, Phi_kij
  std::array<size_t, 9> gh_pieces{};
  for (size_t tensor = 0; tensor < 2; ++tensor) {
    const uint32_t source = tensor == 0 ? spacetime_metric : pi;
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
  const uint32_t phi_source = phi;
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

  // The variables from the pieces
  auto& from_pieces = result.from_pieces;
  for (size_t tensor = 0; tensor < 2; ++tensor) {
    const uint32_t first = tensor == 0 ? spacetime_metric : pi;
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
}
}  // namespace gh
#endif  // SPECTRE_KOKKOS
