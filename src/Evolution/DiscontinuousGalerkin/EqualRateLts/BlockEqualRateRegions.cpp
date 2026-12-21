// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/DiscontinuousGalerkin/EqualRateLts/BlockEqualRateRegions.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <unordered_map>
#include <vector>

#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Structure/BlockGroups.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.hpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/EqualRateRegions.tpp"
#include "Evolution/DiscontinuousGalerkin/EqualRateLts/NonconformingEqualRateRegions.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"

namespace evolution::dg {
template <size_t Dim>
BlockEqualRateRegions<Dim>::BlockEqualRateRegions(
    const std::unique_ptr<DomainCreator<Dim>>& domain_creator,
    const std::optional<std::map<std::string, std::vector<std::string>>>&
        regions) {
  if (not regions.has_value()) {
    return;
  }
  const auto block_names = domain_creator->block_names();
  const auto block_groups = domain_creator->block_groups();
  std::vector<std::string> region_of_block(block_names.size());
  for (const auto& [name, blocks_and_groups] : *regions) {
    region_names_.push_back(name);
    regions_.push_back(
        domain::block_ids_from_names(blocks_and_groups, block_names,
                                     block_groups));
    for (const size_t block : regions_.back()) {
      if (not region_of_block[block].empty()) {
        ERROR_NO_TRACE("The block " << block_names[block]
                                    << " is in the equal-rate regions "
                                    << region_of_block[block] << " and "
                                    << name << ".");
      }
      region_of_block[block] = name;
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
  return alg::found(regions_[region], element_id.block_id());
}

template <size_t Dim>
void BlockEqualRateRegions<Dim>::pup(PUP::er& p) {
  p | region_names_;
  p | regions_;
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
