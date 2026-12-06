// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Domain/Structure/ElementId.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/Info.hpp"

/// \cond
template <size_t VolumeDim>
class Block;
template <size_t VolumeDim>
class Element;
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

/// Running elements as patches: one parallel component member stepping many
/// elements of the same mesh together on the device.
namespace evolution::patches {
/// How the elements of a patch are evolved: with FD (on their subcell grid)
/// or with DG
enum class Method : uint8_t { FiniteDifference, DiscontinuousGalerkin };

std::ostream& operator<<(std::ostream& os, Method method);

/*!
 * \brief Which elements belong to which patch.
 *
 * \details A function decides which elements go into patches and how they
 * are evolved there (their `Kind`, e.g. FD elements, see
 * `evolution::dg::subcell::fd_patch::patch_table()`); the other elements stay
 * in the `DgElementArray`. The elements of a patch may be in several blocks.
 *
 * All elements of a patch have the same kind, i.e. method and DG mesh, so
 * that the patch can step them with batched kernels.
 *
 * First, the elements in patches are divided into `number_of_partitions`
 * spatially compact partitions of about equal cost, one for each node
 * (process, i.e. GPU), by recursive coordinate bisection: the elements are
 * cut into two groups of costs proportional to their numbers of partitions
 * along the axis in which their centers (in the grid frame) spread the most,
 * and each group again until each is one partition. A cut through a layer
 * of elements with the same center coordinate moves to the nearest plane
 * between elements if that changes the costs by at most 2% of the total. The
 * cost of an element
 * is its number of points, i.e. FD cells or DG grid points, times the cost of
 * a point of its kind (see `cost()`). So the faces between nodes are
 * mostly those between the partitions, e.g. the plane between the stars of a
 * binary for two nodes.
 *
 * Then the elements of each kind in each partition, ordered by block and
 * along the Z-curve of each block (see `domain::z_curve_index()`), form one
 * patch. With `max_elements_per_patch` (or `max_elements_per_dg_patch` for DG
 * patches, if given), they are split into the fewest patches that hold at
 * most that many elements, with sizes that differ by at most one, by cutting
 * this order into consecutive pieces, so that each patch is spatially compact
 * and has few faces with other patches.
 *
 * Patches are numbered by kind (in order of the first element of the kind),
 * then by partition, and then in this order. The elements of a patch (its
 * slots) are in the order of the blocks and of `initial_element_ids()`.
 *
 * The table is computed from the domain and options alone (with the number of
 * nodes for the number of partitions by default), so every process computes
 * the same table. It doesn't change during the evolution because patches
 * don't support AMR.
 *
 * The table also decides where the patches run (`procs()`), and whether the
 * elements outside patches avoid those processors (`dedicated_procs()`).
 */
template <size_t Dim>
class PatchTable {
 public:
  /// The patch of an element and its index within the patch.
  struct Location {
    size_t patch;
    size_t slot;

    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);

    bool operator==(const Location& rhs) const = default;
  };

  /// How the elements of a patch are evolved and their DG mesh
  struct Kind {
    Method method = Method::FiniteDifference;
    Mesh<Dim> dg_mesh{};

    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);

    bool operator==(const Kind& rhs) const = default;
  };

  PatchTable() = default;

  /// The kind of the patch of an element if it goes into a patch, or
  /// `std::nullopt` if it stays in the `DgElementArray`
  using PatchKind =
      std::function<std::optional<Kind>(const Element<Dim>& element)>;

  /// The patches of the elements of the domain with `blocks` and initial
  /// refinement levels for which `patch_kind` gives a kind. With a `layout`
  /// (another table with the same elements in patches), the elements keep
  /// their partitions there and the patches are those of the layout, in its
  /// order: the elements of each kind and partition are split into as many
  /// patches as the layout has of that kind and partition, which may be
  /// empty, and every element must have a kind of the layout in its
  /// partition. Patches can then keep their number and place while elements
  /// change kind.
  PatchTable(
      const std::vector<Block<Dim>>& blocks,
      const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
      const PatchKind& patch_kind,
      const std::optional<size_t>& max_elements_per_patch = std::nullopt,
      bool dedicated_procs = false,
      const std::optional<size_t>& max_elements_per_dg_patch = std::nullopt,
      size_t number_of_partitions = 1, const PatchTable* layout = nullptr);

  /// The number of points of an element of the `kind`: FD cells (on the
  /// subcell grid) or DG grid points
  static size_t number_of_points(const Kind& kind);

  /// The relative cost of an element of the `kind` on the device: its number
  /// of points (see `number_of_points()`) times the cost of a point relative
  /// to an FD cell, as measured for the elements of binary neutron star
  /// domains on a GH200 (each patch's share of the busy GPU per point): 2.6
  /// for DG elements with Legendre or Chebyshev bases (7^3 cubes, whose face
  /// operations cost about as much as their volume), 4.5 for those with a
  /// spherical harmonic or Fourier basis (spherical shells, hollow
  /// cylinders), and 9 for those with a Zernike basis (filled cylinders).
  static double cost(const Kind& kind);

  size_t number_of_patches() const { return element_ids_.size(); }

  /// The number of partitions of the elements (see the class description)
  size_t number_of_partitions() const { return partition_costs_.size(); }

  /// The partition of the `patch`
  size_t partition(size_t patch) const;

  /// The total cost of the elements of each partition (see `cost()`)
  const std::vector<double>& partition_costs() const {
    return partition_costs_;
  }

  /// The number of pairs of an element in a patch and a neighbor in a patch,
  /// counted from both sides, and of those in different partitions
  std::array<size_t, 2> neighbor_pairs() const { return neighbor_pairs_; }

  /// The elements of the `patch`, in slot order.
  const std::vector<ElementId<Dim>>& element_ids(size_t patch) const;

  /// The DG mesh shared by all elements of the `patch`.
  const Mesh<Dim>& dg_mesh(size_t patch) const;

  /// How the elements of the `patch` are evolved.
  Method method(size_t patch) const;

  /// The patch and slot of `element_id`, or `std::nullopt` if the element is
  /// not in any patch (i.e. it is in the `DgElementArray`).
  std::optional<Location> location(const ElementId<Dim>& element_id) const;

  /// Total number of elements in all patches.
  size_t number_of_elements() const { return locations_.size(); }

  /// Total number of elements that aren't in a patch, i.e. that are in the
  /// `DgElementArray`
  size_t number_of_elements_outside_patches() const {
    return number_of_elements_outside_patches_;
  }

  /// Whether the elements outside patches avoid the processors of the patches,
  /// so that a patch's actions never wait behind those of other elements on
  /// its processor
  bool dedicated_procs() const { return dedicated_procs_; }

  /// The options of the splitting into patches the table was built with
  /// (see the constructor), e.g. to build a table with other kinds
  /// @{
  const std::optional<size_t>& max_elements_per_patch() const {
    return max_elements_per_patch_;
  }
  const std::optional<size_t>& max_elements_per_dg_patch() const {
    return max_elements_per_dg_patch_;
  }
  /// @}

  /// The processor (PE) of each patch, avoiding the `procs_to_ignore`: the
  /// partition `p` runs on the `p % n`th of the `n` nodes with processors
  /// that may hold patches (see `patch_procs()`)
  template <typename DistribObject>
  std::vector<size_t> procs(
      const DistribObject& distributed_object,
      const std::unordered_set<size_t>& procs_to_ignore) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

 private:
  template <size_t LocalDim>
  friend bool operator==(const PatchTable<LocalDim>& lhs,
                         const PatchTable<LocalDim>& rhs);

  std::vector<std::vector<ElementId<Dim>>> element_ids_{};
  std::vector<Kind> kinds_{};
  std::vector<size_t> partitions_{};
  std::unordered_map<ElementId<Dim>, Location> locations_{};
  size_t number_of_elements_outside_patches_ = 0;
  bool dedicated_procs_ = false;
  std::optional<size_t> max_elements_per_patch_{};
  std::optional<size_t> max_elements_per_dg_patch_{};
  std::vector<double> partition_costs_{};
  std::array<size_t, 2> neighbor_pairs_{};
};

template <size_t Dim>
bool operator==(const PatchTable<Dim>& lhs, const PatchTable<Dim>& rhs);

/*!
 * \brief The processor (PE) of each patch, given the partition of each patch.
 *
 * \details `procs_on_nodes[n]` are the processors of node (process) `n` that
 * may hold patches. The patches of partition `p` run on the `p % m`th of the
 * `m` nodes that have such processors, and the patches of a node round-robin
 * over its processors. With one partition per node (and one process per GPU)
 * the patches of each node are a compact part of the domain, and patches on
 * the same GPU get different processors, i.e. different device execution
 * space instances (see `Parallel::device_execution_space()`) as long as there
 * are enough.
 */
std::vector<size_t> patch_procs(
    const std::vector<size_t>& partitions,
    const std::vector<std::vector<size_t>>& procs_on_nodes);

template <size_t Dim>
template <typename DistribObject>
std::vector<size_t> PatchTable<Dim>::procs(
    const DistribObject& distributed_object,
    const std::unordered_set<size_t>& procs_to_ignore) const {
  const auto number_of_nodes =
      Parallel::number_of_nodes<size_t>(distributed_object);
  std::vector<std::vector<size_t>> procs_on_nodes(number_of_nodes);
  for (size_t node = 0; node < number_of_nodes; ++node) {
    const auto first_proc =
        Parallel::first_proc_on_node<size_t>(node, distributed_object);
    const auto number_of_procs =
        Parallel::procs_on_node<size_t>(node, distributed_object);
    for (size_t proc = first_proc; proc < first_proc + number_of_procs;
         ++proc) {
      if (not procs_to_ignore.contains(proc)) {
        procs_on_nodes[node].push_back(proc);
      }
    }
  }
  return patch_procs(partitions_, procs_on_nodes);
}

template <size_t Dim>
bool operator!=(const PatchTable<Dim>& lhs, const PatchTable<Dim>& rhs);

/// A one-line summary of the patches and their partitions: the numbers of
/// patches and partitions, the cost of each partition relative to their mean,
/// and the fraction of the neighbor pairs between partitions
template <size_t Dim>
std::string partition_summary(const PatchTable<Dim>& patch_table);
}  // namespace evolution::patches
