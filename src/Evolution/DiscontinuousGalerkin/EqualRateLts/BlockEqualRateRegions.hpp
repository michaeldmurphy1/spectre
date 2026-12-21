// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "Domain/Creators/OptionTags.hpp"
#include "Evolution/Tags.hpp"
#include "Options/Auto.hpp"
#include "Options/String.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
template <size_t Dim>
class DomainCreator;
template <size_t Dim>
class ElementId;
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace evolution::dg {
namespace OptionTags {
/// \ingroup OptionTagsGroup
/// The equal-rate regions of whole blocks (see `BlockEqualRateRegions`)
struct EqualRateRegions {
  using type =
      Options::Auto<std::map<std::string, std::vector<std::string>>,
                    Options::AutoLabel::None>;
  static constexpr Options::String help{
      "With local time stepping, equal-rate regions of whole blocks: each "
      "region (by name) is the elements of the blocks and block groups "
      "listed. The elements of a region step together, and their step can "
      "change with ChangeFixedLtsRatio. The regions mustn't overlap those "
      "that the evolution system makes itself (e.g. of elements that may use "
      "subcell). 'None' for none."};
  using group = evolution::OptionTags::Group;
};
}  // namespace OptionTags

/*!
 * \brief Equal-rate region generator for regions of whole blocks that the
 * input file lists (`OptionTags::EqualRateRegions`).
 *
 * \details The elements of each region step together (see
 * `EqualRateRegions`), e.g. so that local time stepping only changes the step
 * between groups of blocks with very different grid spacings.
 */
template <size_t Dim>
class BlockEqualRateRegions {
 public:
  BlockEqualRateRegions() = default;

  using creation_tags = tmpl::list<domain::OptionTags::DomainCreator<Dim>,
                                   OptionTags::EqualRateRegions>;

  BlockEqualRateRegions(
      const std::unique_ptr<DomainCreator<Dim>>& domain_creator,
      const std::optional<std::map<std::string, std::vector<std::string>>>&
          regions);

  std::unordered_map<std::string, size_t> regions() const;

  bool is_in_region(size_t region, const ElementId<Dim>& element_id) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

 private:
  std::vector<std::string> region_names_{};
  // The blocks of each region
  std::vector<std::vector<size_t>> regions_{};
};
}  // namespace evolution::dg
