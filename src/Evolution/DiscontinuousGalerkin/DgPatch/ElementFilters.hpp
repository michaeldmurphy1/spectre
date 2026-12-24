// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Domain.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/SpectralFilters.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Tag.hpp"
#include "Utilities/Gsl.hpp"

namespace evolution::dg::dg_patch {
/// The spectral filter of each element of the DG patch `patch` of the
/// `patch_table` (in slot order) for the variables `FilterTags`, as
/// `evolution::dg::Initialization::SpectralFilters` chooses it for an element
template <typename FilterTags, typename DbTagsList>
std::vector<std::unique_ptr<Filters::Filter<3, FilterTags>>> element_filters(
    const db::DataBox<DbTagsList>& box,
    const evolution::patches::PatchTable<3>& patch_table, const size_t patch) {
  const auto& domain = db::get<::domain::Tags::Domain<3>>(box);
  std::vector<std::unique_ptr<Filters::Filter<3, FilterTags>>> result{};
  const auto& element_ids = patch_table.element_ids(patch);
  for (size_t slot = 0; slot < element_ids.size(); ++slot) {
    evolution::dg::Initialization::SpectralFilters<3, FilterTags>::apply(
        make_not_null(&result.emplace_back()),
        db::get<Filters::Tags::SpectralFilters<3, FilterTags>>(box),
        ::domain::create_initial_element(
            element_ids[slot], domain.blocks(),
            db::get<::domain::Tags::InitialRefinementLevels<3>>(box)),
        patch_table.dg_mesh(patch, slot));
  }
  return result;
}
}  // namespace evolution::dg::dg_patch
