// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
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
/*!
 * \brief Blocks that form one equal-rate region per segment of their initial
 * refinement along a logical dimension (see `BlockEqualRateRegions`).
 *
 * \details E.g. the radial layers of elements of a shell whose grid spacing
 * grows with the radius, so that each layer can take its own step. The
 * regions are named `<name>/<segment index>`. The elements of a segment
 * (also when h-refined beyond the initial refinement) are in its region.
 */
struct SegmentedBlocks {
  struct Blocks {
    using type = std::vector<std::string>;
    static constexpr Options::String help{
        "The blocks and block groups. They must have the same initial "
        "refinement along SplitAlong."};
  };
  struct SplitAlong {
    using type = size_t;
    static constexpr Options::String help{
        "The logical dimension along which each segment of the initial "
        "refinement is a region."};
  };
  using options = tmpl::list<Blocks, SplitAlong>;
  static constexpr Options::String help{
      "Blocks that form one region per segment of their initial refinement "
      "along a logical dimension, named <name>/<segment index>."};

  std::vector<std::string> blocks{};
  size_t split_along{};

  bool operator==(const SegmentedBlocks& rhs) const = default;
};

/// The equal-rate regions of whole blocks by name: the blocks and block groups
/// of each, or `SegmentedBlocks`
using BlockRegions =
    std::map<std::string,
             std::variant<std::vector<std::string>, SegmentedBlocks>>;

namespace OptionTags {
/// \ingroup OptionTagsGroup
/// The equal-rate regions of whole blocks (see `BlockEqualRateRegions`)
struct EqualRateRegions {
  using type = Options::Auto<BlockRegions, Options::AutoLabel::None>;
  static constexpr Options::String help{
      "With local time stepping, equal-rate regions of whole blocks: each "
      "region (by name) is the elements of the blocks and block groups "
      "listed, or one region per segment of their initial refinement along a "
      "logical dimension (Blocks and SplitAlong). The elements of a region "
      "step together, and their step can change with ChangeFixedLtsRatio. The "
      "regions mustn't overlap those that the evolution system makes itself "
      "(e.g. of elements that may use subcell). 'None' for none."};
  using group = evolution::OptionTags::Group;
};
}  // namespace OptionTags

/*!
 * \brief Equal-rate region generator for regions of whole blocks that the
 * input file lists (`OptionTags::EqualRateRegions`).
 *
 * \details The elements of each region step together (see
 * `EqualRateRegions`), e.g. so that local time stepping only changes the step
 * between groups of blocks with very different grid spacings. A region can
 * also be split into one region per segment of its blocks' initial refinement
 * along a logical dimension (see `SegmentedBlocks`).
 */
template <size_t Dim>
class BlockEqualRateRegions {
 public:
  BlockEqualRateRegions() = default;

  using creation_tags = tmpl::list<domain::OptionTags::DomainCreator<Dim>,
                                   OptionTags::EqualRateRegions>;

  BlockEqualRateRegions(
      const std::unique_ptr<DomainCreator<Dim>>& domain_creator,
      const std::optional<BlockRegions>& regions);

  std::unordered_map<std::string, size_t> regions() const;

  bool is_in_region(size_t region, const ElementId<Dim>& element_id) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

 private:
  std::vector<std::string> region_names_{};
  // The blocks of each region
  std::vector<std::vector<size_t>> regions_{};
  // For the regions of a segment of their blocks: the logical dimension, the
  // segment's index and the blocks' initial refinement level along it
  std::vector<std::optional<std::array<size_t, 3>>> segments_{};
};
}  // namespace evolution::dg
