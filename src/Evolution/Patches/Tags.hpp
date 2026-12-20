// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <map>
#include <string>

#include "DataStructures/DataBox/Tag.hpp"
#include "Options/Auto.hpp"
#include "Options/String.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::patches::OptionTags {
/// \ingroup OptionGroupsGroup
/// Options for running elements in patches on the device
struct PatchesGroup {
  static std::string name() { return "Patches"; }
  static constexpr Options::String help{
      "Options for running elements in patches on the device"};
};

/// \ingroup OptionTagsGroup
/// The largest number of elements in a patch (see
/// `evolution::patches::PatchTable`)
struct MaxElementsPerPatch {
  using type = Options::Auto<size_t>;
  static constexpr Options::String help{
      "The largest number of elements in a patch. The elements with the same "
      "method (FD or DG) and DG mesh, ordered by block and along the Z-curve "
      "of each "
      "block, are split into the fewest patches of about equal size. 'Auto' "
      "splits them into patches of about equal cost, about four per "
      "partition (GPU) in all, each kind into about its share of them and "
      "at least one, so that the work of the patches on the host overlaps "
      "that of the others on the device."};
  using group = PatchesGroup;
};

/// \ingroup OptionTagsGroup
/// The largest number of elements in a DG patch, if different from
/// `MaxElementsPerPatch`
struct MaxElementsPerDgPatch {
  using type = Options::Auto<size_t>;
  static constexpr Options::String help{
      "The largest number of elements in a DG patch, split "
      "as for MaxElementsPerPatch. 'Auto' uses MaxElementsPerPatch."};
  using group = PatchesGroup;
};

/// \ingroup OptionTagsGroup
/// Whether patches compute the observations they support on the device (see
/// `evolution::patches::Tags::ObserveOnDevice`)
struct ObserveOnDevice {
  using type = bool;
  static constexpr Options::String help{
      "Whether patches compute the observations they support (the norms of "
      "ObserveNorms and the volume data of ObserveFields, for the tensors the "
      "patch can compute on the device) on the device, copying only their "
      "results to the host. Otherwise all "
      "observations copy the variables of the elements to the host and "
      "evaluate the events on DataBoxes of the elements there."};
  using group = PatchesGroup;
};

/// \ingroup OptionTagsGroup
/// The number of partitions of the elements in patches (see
/// `evolution::patches::PatchTable`)
struct Partitions {
  using type = Options::Auto<size_t>;
  static constexpr Options::String help{
      "The number of spatially compact parts of about equal cost that the "
      "elements are divided into before they form patches. "
      "Partition p runs on node (process, i.e. GPU) p modulo the number of "
      "nodes. 'Auto' uses one partition per node. More partitions than "
      "nodes, e.g. on one node, split patches as for that many nodes. Fewer "
      "partitions than nodes (that may hold patches) are an error, since "
      "some nodes would hold no patches."};
  using group = PatchesGroup;
};

/// \ingroup OptionTagsGroup
/// Whether patches exchange data with all other patches through messages, as
/// with patches in other processes (see
/// `evolution::patches::Tags::TreatAllPatchesAsRemote`)
struct TreatAllPatchesAsRemote {
  using type = bool;
  static constexpr Options::String help{
      "Whether patches exchange the data of their faces with all other "
      "patches through messages, as with patches in other processes, instead "
      "of reading the data of the patches of their process in device memory. "
      "For testing the exchange between processes in one process."};
  using group = PatchesGroup;
};
/// \ingroup OptionTagsGroup
/// The ratio of the slab size to the step size of the elements of each block
/// with local time stepping (see `evolution::patches::PatchTable`)
struct StepRatios {
  using type =
      Options::Auto<std::map<std::string, size_t>, Options::AutoLabel::None>;
  static constexpr Options::String help{
      "With local time stepping (LocalTimeStepping: Conservative), the ratio "
      "of the slab size to the step size of the elements of each block or "
      "block group, a power of 2 (1 for the blocks not listed). Patches hold "
      "elements of one ratio and step at the slab size over it. 'None' for "
      "global time stepping."};
  using group = PatchesGroup;
};

}  // namespace evolution::patches::OptionTags

namespace evolution::patches::Tags {
/// Whether patches compute the observations they support on the device (see
/// `OptionTags::ObserveOnDevice`)
struct ObserveOnDevice : db::SimpleTag {
  using type = bool;
  using option_tags = tmpl::list<OptionTags::ObserveOnDevice>;
  static constexpr bool pass_metavariables = false;
  static bool create_from_options(const bool observe_on_device) {
    return observe_on_device;
  }
};

/// Whether patches exchange data with all other patches through messages, as
/// with patches in other processes (see
/// `evolution::patches::set_remote_patches()`)
struct TreatAllPatchesAsRemote : db::SimpleTag {
  using type = bool;
  using option_tags = tmpl::list<OptionTags::TreatAllPatchesAsRemote>;
  static constexpr bool pass_metavariables = false;
  static bool create_from_options(const bool treat_all_patches_as_remote) {
    return treat_all_patches_as_remote;
  }
};
}  // namespace evolution::patches::Tags
