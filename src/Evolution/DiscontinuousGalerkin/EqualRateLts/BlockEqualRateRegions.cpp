// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/EqualRateLts/BlockEqualRateRegions.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Structure/BlockGroups.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.tpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/NonconformingEqualRateRegions.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace evolution::dg {
template <size_t Dim>
BlockEqualRateRegions<Dim>::BlockEqualRateRegions(
    const std::unique_ptr<DomainCreator<Dim>>& domain_creator,
    const std::optional<BlockRegions>& regions) {
  if (not regions.has_value()) {
    return;
  }
  const auto block_names = domain_creator->block_names();
  const auto block_groups = domain_creator->block_groups();
  std::vector<std::string> region_of_block(block_names.size());
  const auto add_blocks = [&](const std::string& name,
                              const std::vector<std::string>& blocks) {
    std::vector<size_t> block_ids =
        domain::block_ids_from_names(blocks, block_names, block_groups);
    for (const size_t block : block_ids) {
      if (not region_of_block[block].empty()) {
        ERROR_NO_TRACE("The block " << block_names[block]
                                    << " is in the equal-rate regions "
                                    << region_of_block[block] << " and "
                                    << name << ".");
      }
      region_of_block[block] = name;
    }
    return block_ids;
  };
  for (const auto& [name, region] : *regions) {
    if (const auto* const blocks =
            std::get_if<std::vector<std::string>>(&region)) {
      region_names_.push_back(name);
      regions_.push_back(add_blocks(name, *blocks));
      segments_.emplace_back();
      continue;
    }
    const auto& segmented = std::get<SegmentedBlocks>(region);
    const size_t dim = segmented.split_along;
    if (dim >= Dim) {
      ERROR_NO_TRACE("The equal-rate region "
                     << name << " is split along the logical dimension " << dim
                     << ", but the domain has only " << Dim << " dimensions.");
    }
    const std::vector<size_t> block_ids = add_blocks(name, segmented.blocks);
    const auto initial_levels = domain_creator->initial_refinement_levels();
    std::optional<size_t> level{};
    for (const size_t block : block_ids) {
      if (level.has_value() and gsl::at(initial_levels[block], dim) != *level) {
        ERROR_NO_TRACE("The blocks of the equal-rate region "
                       << name << " have different initial refinement levels ("
                       << *level << " and "
                       << gsl::at(initial_levels[block], dim)
                       << ") along the logical dimension " << dim << ".");
      }
      level = gsl::at(initial_levels[block], dim);
    }
    for (size_t segment = 0; segment < two_to_the(level.value_or(0));
         ++segment) {
      region_names_.push_back(name + "/" + std::to_string(segment));
      regions_.push_back(block_ids);
      segments_.emplace_back(
          std::array<size_t, 3>{dim, segment, level.value_or(0)});
    }
  }
}

template <size_t Dim>
std::unordered_map<std::string, size_t> BlockEqualRateRegions<Dim>::regions()
    const {
  std::unordered_map<std::string, size_t> result{};
  for (size_t i = 0; i < region_names_.size(); ++i) {
    result.emplace(region_names_[i], i);
  }
  return result;
}

template <size_t Dim>
bool BlockEqualRateRegions<Dim>::is_in_region(
    const size_t region, const ElementId<Dim>& element_id) const {
  if (not alg::found(regions_[region], element_id.block_id())) {
    return false;
  }
  if (not segments_[region].has_value()) {
    return true;
  }
  const auto& [dim, segment, initial_level] = *segments_[region];
  const SegmentId& segment_id = element_id.segment_id(dim);
  if (segment_id.refinement_level() < initial_level) {
    ERROR("The element " << element_id
                         << " is coarser than the initial refinement level "
                         << initial_level << " along the logical dimension "
                         << dim << " of the equal-rate region "
                         << region_names_[region] << ".");
  }
  // The segment of the initial refinement that holds the element
  return (segment_id.index() >>
          (segment_id.refinement_level() - initial_level)) == segment;
}

template <size_t Dim>
void BlockEqualRateRegions<Dim>::pup(PUP::er& p) {
  p | region_names_;
  p | regions_;
  p | segments_;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATE(_, data)                                              \
  template class BlockEqualRateRegions<DIM(data)>;                       \
  template class EqualRateRegions<                                        \
      DIM(data), tmpl::list<NonconformingEqualRateRegions<DIM(data)>,     \
                            BlockEqualRateRegions<DIM(data)>>>;

GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3))

#undef INSTANTIATE
#undef DIM
}  // namespace evolution::dg
