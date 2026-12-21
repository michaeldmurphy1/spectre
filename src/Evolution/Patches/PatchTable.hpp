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

/// Evolving elements in patches: one member of a parallel component evolves
/// many elements of the same kind together, e.g. with batched kernels on a
/// device.
namespace evolution::patches {
/// How the elements of a patch are evolved: with FD (on their subcell grid)
/// or with DG
enum class Method : uint8_t {
  Uninitialized = 0,
  FiniteDifference = 1,
  DiscontinuousGalerkin = 2
};

std::ostream& operator<<(std::ostream& os, Method method);

/*!
 * \brief Which elements belong to which patch.
 *
 * \details Every element of the domain is in a patch: executables with patches
 * evolve all their elements in patches, and none in a `DgElementArray`. A
 * function (`PatchKind`) gives the `Kind` of each element (and ERRORs for
 * elements that patches can't evolve). All elements of a patch have the same
 * kind, i.e. method, DG mesh and equal-rate region, so that the patch can
 * evolve them together. The elements of a patch may be in several blocks.
 * With local time stepping, the elements of an equal-rate region (see
 * `evolution::dg::EqualRateRegions`) step together, so a patch has one time
 * step.
 *
 * First, the elements in patches are divided into `number_of_partitions`
 * spatially compact partitions of about equal cost, one for each node
 * (process, i.e. GPU), by recursive coordinate bisection: the elements are
 * cut into two groups of costs proportional to their numbers of partitions
 * along the axis in which their centers (in the grid frame) spread the most,
 * and each group again until each is one partition. A cut through a layer of
 * elements with the same center coordinate moves to the nearest plane between
 * elements if that changes the costs by at most 2% of the total. The cost of
 * an element is its number of points, i.e. FD cells or DG grid points, times
 * the cost of a point of its kind (see `cost()`). So the faces between nodes
 * are mostly those between the partitions, e.g. the plane between the stars
 * of a binary for two nodes.
 *
 * Then the elements of each kind in each partition are ordered by block and
 * along the Z-curve of each block (see `domain::z_curve_index()`) and form
 * one patch. With `max_elements_per_patch` (or `max_elements_per_dg_patch`
 * for DG patches, if given), this order is cut into the fewest consecutive
 * pieces of at most that many elements, whose sizes differ by at most one. So
 * each patch is spatially compact and has few faces with other patches.
 *
 * Patches are numbered by kind (in order of the first element of each kind,
 * ordered by block and `initial_element_ids()`), then by partition and then
 * in the Z-curve order. The elements of a patch (its slots) are sorted by
 * `ElementId`.
 *
 * With `multi_mesh_dg_patches` (a prototype), the DG kinds whose meshes have
 * the same bases and quadratures (and the same region) form one kind of
 * patch, so a DG patch may hold elements of different meshes (e.g. of p
 * refinement). The slots of such a patch (one with more than one mesh, see
 * `has_several_meshes()`) are sorted by the number of points of their mesh,
 * then by the mesh's extents and then by `ElementId`, so the elements of each
 * mesh are consecutive.
 *
 * As long as the `PatchKind` depends only on the element, every process
 * computes the same table.
 *
 * The table also decides where the patches run (`procs()`).
 */
template <size_t Dim>
class PatchTable {
 public:
  /// The patch of an element and its index (slot) within the patch.
  struct Location {
    size_t patch;
    size_t slot;

    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);

    bool operator==(const Location& rhs) const = default;
  };

  /// How the elements of a patch are evolved, their DG mesh and, with local
  /// time stepping, their equal-rate region (see `region()`)
  struct Kind {
    Method method;
    Mesh<Dim> dg_mesh;
    size_t region = 0;

    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);

    bool operator==(const Kind& rhs) const = default;
  };

  /// The kind of the patch of an element
  using PatchKind = std::function<Kind(const Element<Dim>& element)>;

  PatchTable() = default;

  /// The patches of the initial elements of the `blocks`, of the kinds that
  /// the `patch_kind` gives, in `number_of_partitions` partitions, with at
  /// most `max_elements_per_patch` elements each if given
  /// (`max_elements_per_dg_patch` for DG patches, if given).
  ///
  /// Without a maximum, the elements of each kind in a partition form about
  /// as many patches of about equal cost as their share of the partition's
  /// cost times `patches_per_partition`, and at least one: e.g. with 4,
  /// a kind of half the cost of its partition forms two patches, and one of a
  /// tenth forms one. A partition (a GPU) then runs a few patches, whose work
  /// on the host overlaps that of the others on the device. With 1, each kind
  /// forms one patch.
  ///
  /// With a `layout` (another table with the same elements in patches), the
  /// elements keep their partitions there and the patches are those of the
  /// layout, in its order: the elements of each kind and partition are split
  /// into as many patches as the layout has of that kind and partition, which
  /// may be empty, and every element must have a kind of the layout in its
  /// partition. Patches can then keep their number and place while elements
  /// change kind.
  PatchTable(
      const std::vector<Block<Dim>>& blocks,
      const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
      const PatchKind& patch_kind,
      const std::optional<size_t>& max_elements_per_patch = std::nullopt,
      const std::optional<size_t>& max_elements_per_dg_patch = std::nullopt,
      size_t number_of_partitions = 1, const PatchTable* layout = nullptr,
      bool multi_mesh_dg_patches = false, size_t patches_per_partition = 1);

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

  /// The number of patches
  size_t number_of_patches() const { return element_ids_.size(); }

  /// The number of partitions of the elements (see the class description)
  size_t number_of_partitions() const { return partition_costs_.size(); }

  /// The partition of the `patch`
  size_t partition(size_t patch) const;

  /// The total cost of the elements of each partition (see `cost()`)
  const std::vector<double>& partition_costs() const {
    return partition_costs_;
  }

  /// The number of pairs of neighboring elements, counted from both sides,
  /// and of those in different partitions
  std::array<size_t, 2> neighbor_pairs() const { return neighbor_pairs_; }

  /// The elements of the `patch`, in slot order
  const std::vector<ElementId<Dim>>& element_ids(size_t patch) const;

  /// The DG mesh shared by all elements of the `patch` (an ERROR for a patch
  /// with several meshes, see `has_several_meshes()`)
  const Mesh<Dim>& dg_mesh(size_t patch) const;

  /// Whether the elements of the `patch` have different DG meshes (only with
  /// `multi_mesh_dg_patches`, see the class description)
  bool has_several_meshes(size_t patch) const;

  /// The DG mesh of the element in `slot` of the `patch`
  const Mesh<Dim>& dg_mesh(size_t patch, size_t slot) const;

  /// How the elements of the `patch` are evolved
  Method method(size_t patch) const;

  /// The equal-rate region of the elements of the `patch` with local time
  /// stepping: 0 for none, else one more than the index of the region among
  /// the regions in the order of their `evolution::dg::EqualRateRegionId`s
  size_t region(size_t patch) const;

  /// The patch and slot of the element (an ERROR if it isn't an element of
  /// the table)
  const Location& location(const ElementId<Dim>& element_id) const;

  /// The number of elements in all patches
  size_t number_of_elements() const { return locations_.size(); }

  /// The options of the splitting into patches the table was built with
  /// (see the constructor), e.g. to build a table with other kinds
  /// @{
  const std::optional<size_t>& max_elements_per_patch() const {
    return max_elements_per_patch_;
  }
  const std::optional<size_t>& max_elements_per_dg_patch() const {
    return max_elements_per_dg_patch_;
  }
  size_t patches_per_partition() const { return patches_per_partition_; }
  /// @}

  /// The processor (PE) of each patch, avoiding the `procs_to_ignore`: the
  /// partition `p` runs on the `p % n`th of the `n` nodes with processors
  /// that may hold patches (see `patch_procs()`, which ERRORs for fewer
  /// partitions than such nodes). The `distributed_object`
  /// (e.g. the local `Parallel::GlobalCache`) gives the processors of the
  /// nodes.
  template <typename DistribObject>
  std::vector<size_t> procs(
      const DistribObject& distributed_object,
      const std::unordered_set<size_t>& procs_to_ignore) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  bool operator==(const PatchTable& rhs) const = default;

 private:
  std::vector<std::vector<ElementId<Dim>>> element_ids_{};
  std::vector<Kind> kinds_{};
  std::vector<size_t> partitions_{};
  std::unordered_map<ElementId<Dim>, Location> locations_{};
  std::optional<size_t> max_elements_per_patch_{};
  std::optional<size_t> max_elements_per_dg_patch_{};
  size_t patches_per_partition_ = 1;
  std::vector<double> partition_costs_{};
  std::array<size_t, 2> neighbor_pairs_{};
  // The mesh of each slot of the patches with several meshes, empty for the
  // others
  std::vector<std::vector<Mesh<Dim>>> slot_meshes_{};
};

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
 *
 * ERRORs if there are patches and fewer `number_of_partitions` than such
 * nodes, since the nodes without a partition would hold no patches (e.g. one
 * partition on two nodes would leave a GPU idle).
 */
std::vector<size_t> patch_procs(
    const std::vector<size_t>& partitions, size_t number_of_partitions,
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
  return patch_procs(partitions_, number_of_partitions(), procs_on_nodes);
}

/// A one-line summary of the patches and their partitions: the numbers of
/// patches and partitions, the cost of each partition relative to their mean,
/// and the fraction of the neighbor pairs between partitions
template <size_t Dim>
std::string partition_summary(const PatchTable<Dim>& patch_table);
}  // namespace evolution::patches
