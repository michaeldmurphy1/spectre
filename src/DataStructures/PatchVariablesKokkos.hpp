// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <ostream>
#include <pup.h>
#include <type_traits>
#include <utility>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tags/MirrorView.hpp"
#include "DataStructures/Tensor/Metafunctions.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesKokkos.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/MakeSignalingNan.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS
namespace Tags {
/*!
 * \brief Prefix tag for the tensor `Tag` of a patch of elements in the Kokkos
 * memory space `Space`.
 *
 * Each component is a `Kokkos::View<double**, Kokkos::LayoutStride>` indexed
 * by grid point and element, `(i, e)`. See `PatchVariables`.
 */
template <typename Tag,
          typename Space = typename Kokkos::DefaultExecutionSpace::memory_space>
struct PatchView : db::PrefixTag {
  using tag = Tag;
  using type = TensorMetafunctions::swap_type<
      Kokkos::View<double**, Kokkos::LayoutStride, Space>, typename Tag::type>;
};
}  // namespace Tags

/*!
 * \brief The order of the data of a `PatchVariables` in memory.
 *
 * - `Flat`: all grid points of all elements of the first tensor component,
 *   then those of the second, and so on, i.e. the layout of a `Variables`
 *   whose grid points are those of all elements. Each component starts at a
 *   multiple of 128 bytes, and the distance between components is never a
 *   large power of two (see `PatchVariables_detail::strides`). This is the
 *   layout of the data that kernels work on.
 * - `ElementMajor`: the data of each element in the layout of a `Variables`,
 *   one element after the other, so that a host `Variables` can refer to the
 *   data of an element (see `set_data_ref_to_element`). This is the layout
 *   of host buffers that host code reads or writes element by element.
 */
enum class PatchLayout { Flat, ElementMajor };

inline std::ostream& operator<<(std::ostream& os, const PatchLayout layout) {
  return os << (layout == PatchLayout::Flat ? "Flat" : "ElementMajor");
}

namespace PatchVariables_detail {
/// The distances in memory between the tensor components and between the
/// elements of a `PatchVariables`, and the number of doubles its data spans
struct Strides {
  size_t component = 0;
  size_t element = 0;
  size_t span = 0;
};

inline Strides strides(const PatchLayout layout,
                       const size_t number_of_grid_points,
                       const size_t number_of_components,
                       const size_t number_of_elements) {
  const size_t values_per_component =
      number_of_grid_points * number_of_elements;
  if (values_per_component == 0 or number_of_components == 0) {
    return {};
  }
  if (layout == PatchLayout::ElementMajor) {
    return {number_of_grid_points, number_of_grid_points * number_of_components,
            values_per_component * number_of_components};
  }
  // Each component starts at a multiple of 16 doubles (128 bytes), and the 48
  // doubles more keep the distance between components from being a large
  // power of two, which would map the components that a thread reads to the
  // same cache sets.
  const size_t component_stride = (values_per_component + 15) / 16 * 16 + 48;
  return {component_stride, number_of_grid_points,
          (number_of_components - 1) * component_stride + values_per_component};
}
}  // namespace PatchVariables_detail

/// \cond
template <typename TagsList, typename Space, PatchLayout Layout>
class PatchVariablesWithLayout;
template <PatchLayout Layout = PatchLayout::ElementMajor, typename TagsList,
          typename Space, PatchLayout SourceLayout>
PatchVariablesWithLayout<TagsList, Kokkos::HostSpace, Layout> create_host_copy(
    const PatchVariablesWithLayout<TagsList, Space, SourceLayout>& patch);
/// \endcond

/// The data of a patch with the `PatchLayout::Flat` layout, which kernels
/// work on (see `PatchVariablesWithLayout`)
template <typename TagsList,
          typename Space = typename Kokkos::DefaultExecutionSpace::memory_space>
using PatchVariables =
    PatchVariablesWithLayout<TagsList, Space, PatchLayout::Flat>;

/// The data of a patch with the `PatchLayout::ElementMajor` layout, for host
/// code that works on one element at a time (see `PatchVariablesWithLayout`)
template <typename TagsList, typename Space = Kokkos::HostSpace>
using ElementMajorPatchVariables =
    PatchVariablesWithLayout<TagsList, Space, PatchLayout::ElementMajor>;

/*!
 * \brief The variables `Tags` of a patch of elements in one allocation in the
 * Kokkos memory space `Space`, in the `Layout`.
 *
 * Use the aliases: `PatchVariables` for the data that kernels work on, which
 * has the `PatchLayout::Flat` layout, and `ElementMajorPatchVariables` for
 * buffers (usually in host memory) that host code fills or reads one element
 * at a time through a `Variables` that refers to the data of the element (see
 * `set_data_ref_to_element` and `element()`). `deep_copy` reorders the data
 * between them.
 *
 * All elements have the same number of grid points. Code that works on the
 * data doesn't depend on the layout:
 * - `get<Tags::PatchView<Tag>>(patch)` is the tensor `Tag` of all elements.
 *   Each component is a view indexed by grid point and element, `(i, e)`,
 *   e.g. for kernels that loop over the grid points of all elements.
 * - `view()` is all data, indexed by grid point, tensor component and element,
 *   `(i, c, e)`.
 * - `variables()` (only with the `PatchLayout::Flat` layout) is all data as a
 *   `Variables` whose grid points are those of all elements, for code that
 *   doesn't depend on the elements.
 * - `deep_copy` copies between patches of any layouts, and
 *   `copy_element_to_host` copies the data of one element into a `Variables`.
 *
 * The data `span()` may be larger than the values, e.g. the padding between
 * the components of the `PatchLayout::Flat` layout. The padding holds zeros,
 * so that code that works on all data of the allocation without knowing the
 * layout (e.g. the time stepper, see `TimeSteppers::DeviceHistory`) doesn't
 * produce NaNs or floating-point exceptions from it.
 *
 * A patch with the `PatchLayout::Flat` layout can also refer to a segment of
 * a larger allocation with that layout, e.g. the data of several patches
 * with the same tags in one allocation, as a range of its grid points: its
 * components are then as far apart as those of the whole allocation (see the
 * constructor with a component stride). Then `is_block()` is false and the
 * `span()` includes data between the components that isn't the patch's.
 * Code that works on the patch through its views doesn't see the difference,
 * but code that copies the whole span of the data (`deep_copy` between
 * patches of the same layout, serialization) copies a segment through its
 * views or a block copy of it instead.
 *
 * `Tags` hold `Tensor<DataVector>`s, like the tags of a host `Variables`. With
 * `SPECTRE_NAN_INIT`, newly allocated values are set to signaling NaNs, like
 * for `Variables`.
 *
 * Unlike a `Variables`, a `PatchVariables` behaves like a `Kokkos::View`:
 * copies share the data, and a `const` patch still gives write access to its
 * data.
 */
template <typename... Tags, typename Space, PatchLayout Layout>
class PatchVariablesWithLayout<tmpl::list<Tags...>, Space, Layout> {
 public:
  using tags_list = tmpl::list<Tags...>;
  using memory_space = Space;
  static constexpr size_t number_of_independent_components =
      (... + Tags::type::size());
  /// The storage, indexed by grid point, tensor component and element
  using storage_type = Kokkos::View<double***, Kokkos::LayoutStride, Space>;
  /// All data of the allocation, including the padding of the layout
  using span_type = Kokkos::View<double*, Space, Kokkos::MemoryUnmanaged>;
  /// The `Variables` of all grid points of the patch (see `variables()`) or
  /// of one element (see `element()`)
  using variables_type =
      Variables<tmpl::list<::Tags::MirrorView<Tags, Space>...>>;
  using element_type = variables_type;

  PatchVariablesWithLayout() = default;

  /// @{
  /*!
   * \brief Allocate the data of `number_of_elements` elements with
   * `number_of_grid_points` grid points each. The values are
   * only initialized with `SPECTRE_NAN_INIT`, the padding of the layout is
   * set to zero.
   *
   * The allocation and initialization are enqueued on the execution space
   * instance `exec`, so work that uses the data must run on the same instance
   * (or fence it first). Without `exec` the default instance of the memory
   * space's execution space is used and the constructor blocks until it is
   * done.
   */
  template <typename ExecSpace>
    requires Kokkos::is_execution_space_v<ExecSpace>
  PatchVariablesWithLayout(const ExecSpace& exec,
                           const size_t number_of_grid_points,
                           const size_t number_of_elements) {
    static_assert(Kokkos::SpaceAccessibility<ExecSpace, Space>::accessible,
                  "The execution space must be able to access the memory space "
                  "of the PatchVariables.");
    storage_ = storage_type{
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "PatchVariables"),
        make_layout(number_of_grid_points, number_of_elements)};
    const auto layout_strides = strides();
    if (layout_strides.span > number_of_grid_points *
                                  number_of_independent_components *
                                  number_of_elements) {
      // The padding between the components
      Kokkos::deep_copy(
          exec,
          Kokkos::View<double**, Kokkos::LayoutStride, Space,
                       Kokkos::MemoryUnmanaged>{
              storage_.data() + number_of_grid_points * number_of_elements,
              Kokkos::LayoutStride(
                  layout_strides.component -
                      number_of_grid_points * number_of_elements,
                  1, number_of_independent_components - 1,
                  layout_strides.component)},
          0.0);
    }
#ifdef SPECTRE_NAN_INIT
    // Like `Variables`, so that reading uninitialized data is caught. Kokkos
    // compares the fill value to zero to decide whether it can memset, which
    // raises an FPE for a signaling NaN.
    const ScopedFpeState disable_fpes(false);
    Kokkos::deep_copy(exec, storage_, make_signaling_NaN<double>());
#endif  // SPECTRE_NAN_INIT
    set_patch_views();
  }

  PatchVariablesWithLayout(const size_t number_of_grid_points,
                           const size_t number_of_elements)
      : PatchVariablesWithLayout(typename Space::execution_space{},
                                 number_of_grid_points, number_of_elements) {
    typename Space::execution_space{}.fence("PatchVariables");
  }
  /// @}

  /// A patch that refers to the data at `data` in the `Layout`, without
  /// owning it, e.g. a slot of a `TimeSteppers::DeviceHistory` (see
  /// `TimeSteppers::derivative_batch`)
  PatchVariablesWithLayout(double* const data,
                           const size_t number_of_grid_points,
                           const size_t number_of_elements)
      : storage_(data, make_layout(number_of_grid_points, number_of_elements)) {
    set_patch_views();
  }

  /*!
   * \brief A patch that refers to a segment of a larger allocation with the
   * `PatchLayout::Flat` layout, without owning it: the `number_of_elements`
   * elements whose first grid point is at `data`, with tensor components
   * `component_stride` doubles apart (that of the allocation, see
   * `strides()`), e.g. the data of one of several patches in an allocation.
   *
   * The `component_stride` must hold the grid points of all elements. Only
   * the values of the patch are its data: `is_block()` is false unless the
   * patch is the whole allocation.
   */
  PatchVariablesWithLayout(double* const data,
                           const size_t number_of_grid_points,
                           const size_t number_of_elements,
                           const size_t component_stride)
    requires(Layout == PatchLayout::Flat)
      : storage_(data, Kokkos::LayoutStride(
                           number_of_grid_points, 1,
                           number_of_independent_components, component_stride,
                           number_of_elements, number_of_grid_points)) {
    ASSERT(component_stride >= number_of_grid_points * number_of_elements,
           "The tensor components of a patch of "
               << number_of_elements << " elements with "
               << number_of_grid_points
               << " grid points must be at least that many values ("
               << number_of_grid_points * number_of_elements << ") apart, not "
               << component_stride);
    set_patch_views();
  }

  /*!
   * \brief A patch that refers to the data of the `view` (indexed by grid
   * point, tensor component and element, with any strides), e.g. some
   * elements of a larger patch, or the first points of elements whose data is
   * padded to more points. Shares the data as copies of the `view` do.
   *
   * Only the values of the patch are its data: `is_block()` is false unless
   * the strides are those of the `Layout`.
   */
  explicit PatchVariablesWithLayout(storage_type view)
    requires(Layout == PatchLayout::Flat)
      : storage_(std::move(view)) {
    ASSERT(storage_.extent(1) == number_of_independent_components,
           "The view has " << storage_.extent(1) << " components instead of "
                           << number_of_independent_components);
    set_patch_views();
  }

  size_t number_of_grid_points() const { return storage_.extent(0); }
  size_t number_of_elements() const { return storage_.extent(2); }
  static constexpr PatchLayout layout() { return Layout; }

  /// The storage, indexed by grid point, tensor component and element
  const storage_type& view() const { return storage_; }

  /// The number of doubles from the first to the last value in memory. For a
  /// patch that refers to a segment of a larger allocation (see `is_block()`)
  /// this includes values of the allocation that aren't the patch's.
  size_t span() const { return strides().span; }

  /// All data from the first to the last value, including the padding of the
  /// layout, e.g. to copy it to another patch with the same layout or to
  /// combine whole patches point by point. Only for patches that are blocks
  /// (see `is_block()`): the span of a segment of a larger allocation holds
  /// data of other patches, which code that works on the span must not
  /// touch.
  span_type span_view() const {
    ASSERT(is_block(),
           "The span of a patch that refers to a segment of a larger "
           "allocation holds data of other patches (component stride "
               << strides().component << " for " << number_of_elements()
               << " elements of " << number_of_grid_points()
               << " grid points).");
    return span_type{storage_.data(), span()};
  }

  /// The distances in memory between the tensor components and between the
  /// elements of this patch: those of its `Layout` for a patch with its own
  /// allocation, or those of the allocation it refers to a segment of
  PatchVariables_detail::Strides strides() const {
    if (number_of_grid_points() == 0 or number_of_elements() == 0) {
      return {};
    }
    const size_t component_stride = storage_.stride(1);
    const size_t element_stride = storage_.stride(2);
    return {component_stride, element_stride,
            number_of_grid_points() +
                (number_of_independent_components - 1) * component_stride +
                (number_of_elements() - 1) * element_stride};
  }

  /// Whether the data of the patch is one block in memory, i.e. its `span()`
  /// holds nothing but its values and the padding of its `Layout`, and not,
  /// e.g., the values of other patches in the allocation it refers to a
  /// segment of
  bool is_block() const {
    const auto layout_strides = strides();
    const auto block_strides = PatchVariables_detail::strides(
        Layout, number_of_grid_points(), number_of_independent_components,
        number_of_elements());
    return layout_strides.component == block_strides.component and
           layout_strides.element == block_strides.element;
  }

  /// Serialization copies the data through the host. A deserialized patch
  /// owns new memory, so views of the original data don't refer to it.
  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) {
    size_t number_of_grid_points = this->number_of_grid_points();
    size_t number_of_elements = this->number_of_elements();
    p | number_of_grid_points;
    p | number_of_elements;
    if (p.isUnpacking()) {
      *this = number_of_grid_points * number_of_elements == 0
                  ? PatchVariablesWithLayout{}
                  : PatchVariablesWithLayout{number_of_grid_points,
                                             number_of_elements};
    }
    if (span() == 0) {
      return;
    }
    if (p.isUnpacking()) {
      const auto data = span_view();
      const auto host_data = Kokkos::create_mirror_view(data);
      PUParray(p, host_data.data(), host_data.size());
      Kokkos::deep_copy(data, host_data);
    } else if (p.isSizing()) {
      // The sizer doesn't read the data, so it doesn't need to be copied. The
      // size is that of a block of the layout, which unpacking allocates.
      const Kokkos::View<double*, Kokkos::HostSpace> host_data{
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "pup"),
          PatchVariables_detail::strides(Layout, number_of_grid_points,
                                         number_of_independent_components,
                                         number_of_elements)
              .span};
      PUParray(p, host_data.data(), host_data.size());
    } else {
      // A block of the layout in host memory, which a patch that refers to a
      // segment of a larger allocation isn't
      const auto host_data = create_host_copy<Layout>(*this);
      PUParray(p, host_data.span_view().data(), host_data.span());
    }
  }

  /*!
   * \brief The data of all elements as a `Variables` whose grid points are
   * those of all elements, e.g.
   * for code that doesn't depend on the elements, like pointwise functions
   * (see `apply_pointwise_on_device`). It refers to the memory of the patch
   * without owning it.
   *
   * \details Grid point `i` of element `e` is grid point
   * `i + e * number_of_grid_points()` of the `Variables`. Its tensor components
   * are padded like those of the patch (see `Variables::component_stride()`).
   */
  variables_type variables() const
    requires(Layout == PatchLayout::Flat)
  {
    return make_variables_view<variables_type>(
        storage_.data(), number_of_grid_points() * number_of_elements(),
        strides().component);
  }

  /// The data of the element `e`, which refers to the memory of the patch
  /// without owning it
  element_type element(const size_t e) const
    requires(Layout == PatchLayout::ElementMajor)
  {
    ASSERT(e < number_of_elements(),
           "Element " << e << " is not in the patch of " << number_of_elements()
                      << " elements");
    return element_type{typename element_type::storage_type{
        storage_.data() + e * strides().element, number_of_grid_points()}};
  }

  template <typename Tag>
  friend const typename Tag::type& get(const PatchVariablesWithLayout& patch) {
    return tuples::get<Tag>(patch.patch_views_);
  }

  /// The `Tags::PatchView`s of all tensors, e.g. for interfaces that also
  /// accept views of tensors in different batches
  const tuples::TaggedTuple<::Tags::PatchView<Tags, Space>...>& patch_views()
      const {
    return patch_views_;
  }

 private:
  static Kokkos::LayoutStride make_layout(const size_t number_of_grid_points,
                                          const size_t number_of_elements) {
    const auto layout_strides = PatchVariables_detail::strides(
        Layout, number_of_grid_points, number_of_independent_components,
        number_of_elements);
    return Kokkos::LayoutStride(
        number_of_grid_points, 1, number_of_independent_components,
        layout_strides.component, number_of_elements, layout_strides.element);
  }

  void set_patch_views() {
    size_t component_offset = 0;
    tmpl::for_each<tags_list>(
        [this, &component_offset]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          auto& tensor = get<::Tags::PatchView<Tag, Space>>(patch_views_);
          for (size_t i = 0; i < tensor.size(); ++i) {
            tensor[i] = Kokkos::subview(storage_, Kokkos::ALL(),
                                        component_offset, Kokkos::ALL());
            ++component_offset;
          }
        });
  }

  storage_type storage_{};
  tuples::TaggedTuple<::Tags::PatchView<Tags, Space>...> patch_views_{};
};

/*!
 * \brief Make `host_element` refer to the data of the element `e` of the
 * host patch `host_patch`, without copying.
 *
 * This lets host code that works on `Variables<Tags>` (with `DataVector`s)
 * write directly into a patch that is then copied to the device in one go, or
 * read a patch that was copied from the device. The patch can be in any memory
 * space the host can access, e.g. pinned host memory.
 */
template <typename... Tags, typename Space>
  requires(static_cast<bool>(
      Kokkos::SpaceAccessibility<Kokkos::HostSpace, Space>::accessible))
void set_data_ref_to_element(
    const gsl::not_null<Variables<tmpl::list<Tags...>>*> host_element,
    const ElementMajorPatchVariables<tmpl::list<Tags...>, Space>& host_patch,
    const size_t e) {
  ASSERT(e < host_patch.number_of_elements(),
         "Element " << e << " is not in the patch of "
                    << host_patch.number_of_elements() << " elements");
  constexpr size_t number_of_components =
      Variables<tmpl::list<Tags...>>::number_of_independent_components;
  host_element->set_data_ref(
      Kokkos::subview(host_patch.view(), Kokkos::ALL(), Kokkos::ALL(), e)
          .data(),
      host_patch.number_of_grid_points() * number_of_components);
}

/*!
 * \brief Enqueue the copy of the patch `source` into `destination` on `exec`.
 * Both must have the same number of grid points and elements, and may have
 * different layouts and memory spaces.
 *
 * \details Patches with the same layout that are blocks (see
 * `PatchVariablesWithLayout::is_block()`) are copied as one block. Otherwise
 * the data is copied (and reordered) by a kernel on `exec`, through a
 * temporary block in the memory space of `exec` if `exec` can't access both
 * patches, e.g. between host and device memory, in which case the patch that
 * `exec` can't access must be a block. A copy with a temporary block waits
 * for `exec`.
 */
template <typename ExecSpace, typename TagsList, typename DestinationSpace,
          PatchLayout DestinationLayout, typename SourceSpace,
          PatchLayout SourceLayout>
  requires Kokkos::is_execution_space_v<ExecSpace>
void deep_copy(
    const ExecSpace& exec,
    const gsl::not_null<PatchVariablesWithLayout<TagsList, DestinationSpace,
                                                 DestinationLayout>*>
        destination,
    const PatchVariablesWithLayout<TagsList, SourceSpace, SourceLayout>&
        source) {
  ASSERT(
      destination->number_of_grid_points() == source.number_of_grid_points() and
          destination->number_of_elements() == source.number_of_elements(),
      "Can't copy a patch of "
          << source.number_of_elements() << " elements with "
          << source.number_of_grid_points() << " grid points into one of "
          << destination->number_of_elements() << " elements with "
          << destination->number_of_grid_points());
  constexpr bool can_access_destination =
      Kokkos::SpaceAccessibility<ExecSpace, DestinationSpace>::accessible;
  constexpr bool can_access_source =
      Kokkos::SpaceAccessibility<ExecSpace, SourceSpace>::accessible;
  if constexpr (DestinationLayout == SourceLayout) {
    if (destination->is_block() and source.is_block()) {
      Kokkos::deep_copy(exec, destination->span_view(), source.span_view());
      return;
    }
  }
  if constexpr (can_access_destination and can_access_source) {
    Kokkos::deep_copy(exec, destination->view(), source.view());
  } else if constexpr (can_access_source) {
    ASSERT(destination->is_block(),
           "Can't copy into a patch that refers to a segment of a larger "
           "allocation in a memory space that the execution space can't "
           "access.");
    PatchVariablesWithLayout<TagsList, SourceSpace, DestinationLayout>
        reordered{exec, source.number_of_grid_points(),
                  source.number_of_elements()};
    Kokkos::deep_copy(exec, reordered.view(), source.view());
    Kokkos::deep_copy(exec, destination->span_view(), reordered.span_view());
    exec.fence("deep_copy of PatchVariables");
  } else {
    static_assert(can_access_destination,
                  "The execution space must be able to access the memory "
                  "space of the source or of the destination.");
    ASSERT(source.is_block(),
           "Can't copy from a patch that refers to a segment of a larger "
           "allocation in a memory space that the execution space can't "
           "access.");
    PatchVariablesWithLayout<TagsList, DestinationSpace, SourceLayout> copy{
        exec, source.number_of_grid_points(), source.number_of_elements()};
    Kokkos::deep_copy(exec, copy.span_view(), source.span_view());
    Kokkos::deep_copy(exec, destination->view(), copy.view());
    exec.fence("deep_copy of PatchVariables");
  }
}

/*!
 * \brief Enqueue the copy of the tensors `Tags` of `source` into those of
 * `destination` on `exec`, which both may hold other tensors. Both must have
 * the same number of grid points and elements.
 *
 * \details Each tensor component of a patch with the `PatchLayout::Flat`
 * layout is contiguous over the grid points of all elements, so between two
 * such patches each component is copied as one block.
 */
template <typename Tags, typename ExecSpace, typename DestinationTags,
          typename DestinationSpace, PatchLayout DestinationLayout,
          typename SourceTags, typename SourceSpace, PatchLayout SourceLayout>
  requires Kokkos::is_execution_space_v<ExecSpace>
void copy_tensors(const ExecSpace& exec,
                  const gsl::not_null<PatchVariablesWithLayout<
                      DestinationTags, DestinationSpace, DestinationLayout>*>
                      destination,
                  const PatchVariablesWithLayout<SourceTags, SourceSpace,
                                                 SourceLayout>& source) {
  ASSERT(
      destination->number_of_grid_points() == source.number_of_grid_points() and
          destination->number_of_elements() == source.number_of_elements(),
      "Can't copy tensors of a patch of "
          << source.number_of_elements() << " elements with "
          << source.number_of_grid_points() << " grid points into one of "
          << destination->number_of_elements() << " elements with "
          << destination->number_of_grid_points());
  constexpr bool as_blocks = DestinationLayout == PatchLayout::Flat and
                             SourceLayout == PatchLayout::Flat;
  const size_t size =
      source.number_of_grid_points() * source.number_of_elements();
  tmpl::for_each<Tags>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    const auto& from = get<::Tags::PatchView<Tag, SourceSpace>>(source);
    const auto& to =
        get<::Tags::PatchView<Tag, DestinationSpace>>(*destination);
    for (size_t component = 0; component < from.size(); ++component) {
      if constexpr (as_blocks) {
        Kokkos::deep_copy(
            exec,
            Kokkos::View<double*, DestinationSpace, Kokkos::MemoryUnmanaged>{
                to[component].data(), size},
            Kokkos::View<const double*, SourceSpace, Kokkos::MemoryUnmanaged>{
                from[component].data(), size});
      } else {
        Kokkos::deep_copy(exec, to[component], from[component]);
      }
    }
  });
}

/*!
 * \brief A patch of the first tags of `patch`, the `LeadingTags`, which refers
 * to the data of `patch` (e.g. the variables of one system of several coupled
 * systems that come first in the evolved variables).
 */
template <typename LeadingTags, typename... Tags, typename Space>
PatchVariables<LeadingTags, Space> leading_tags(
    const PatchVariables<tmpl::list<Tags...>, Space>& patch) {
  static_assert(
      tmpl::size<LeadingTags>::value <= sizeof...(Tags) and
          std::is_same_v<LeadingTags,
                         tmpl::front<tmpl::split_at<tmpl::list<Tags...>,
                                                    tmpl::size<LeadingTags>>>>,
      "The leading tags must be the first tags of the patch, in order.");
  return PatchVariables<LeadingTags, Space>{Kokkos::subview(
      patch.view(), Kokkos::ALL,
      std::pair<size_t, size_t>{
          0,
          PatchVariables<LeadingTags, Space>::number_of_independent_components},
      Kokkos::ALL)};
}

/*!
 * \brief A copy of `patch` in host memory with the `Layout`, e.g. to check its
 * values through `view()`. Waits for the device.
 *
 * \details Use this instead of a Kokkos mirror of `patch.view()`: Kokkos can't
 * copy the views of a patch between host and device memory unless the data is
 * contiguous.
 */
template <PatchLayout Layout, typename TagsList, typename Space,
          PatchLayout SourceLayout>
PatchVariablesWithLayout<TagsList, Kokkos::HostSpace, Layout> create_host_copy(
    const PatchVariablesWithLayout<TagsList, Space, SourceLayout>& patch) {
  PatchVariablesWithLayout<TagsList, Kokkos::HostSpace, Layout> result{
      Kokkos::DefaultHostExecutionSpace{}, patch.number_of_grid_points(),
      patch.number_of_elements()};
  const typename Space::execution_space exec{};
  deep_copy(exec, make_not_null(&result), patch);
  exec.fence("create_host_copy");
  return result;
}

/*!
 * \brief Copy the data of the element `e` of `patch` into `host_element`,
 * which is resized if needed. Waits for `exec`.
 *
 * \details Each tensor component of an element is contiguous in every
 * `PatchLayout`, so this copies one block per component.
 */
template <typename ExecSpace, typename... Tags, typename Space,
          PatchLayout Layout>
  requires Kokkos::is_execution_space_v<ExecSpace>
void copy_element_to_host(
    const ExecSpace& exec,
    const gsl::not_null<Variables<tmpl::list<Tags...>>*> host_element,
    const PatchVariablesWithLayout<tmpl::list<Tags...>, Space, Layout>& patch,
    const size_t e) {
  ASSERT(e < patch.number_of_elements(),
         "Element " << e << " is not in the patch of "
                    << patch.number_of_elements() << " elements");
  const size_t number_of_grid_points = patch.number_of_grid_points();
  if (host_element->number_of_grid_points() != number_of_grid_points) {
    host_element->initialize(number_of_grid_points);
  }
  for (size_t component = 0;
       component <
       PatchVariablesWithLayout<tmpl::list<Tags...>, Space,
                                Layout>::number_of_independent_components;
       ++component) {
    Kokkos::deep_copy(
        exec,
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>{
            host_element->data() + component * number_of_grid_points,
            number_of_grid_points},
        Kokkos::subview(patch.view(), Kokkos::ALL(), component, e));
  }
  exec.fence("copy_element_to_host");
}

/*!
 * \brief The tensor `patch_tensor` of a patch (e.g. from
 * `get<Tags::PatchView<Tag>>(patch)`) at grid point `i` of element `e`, copied
 * to the host.
 *
 * Only that grid point is copied, so this is cheap enough to report an error
 * at a grid point of data that stays on the device. It waits for `exec` to
 * complete.
 */
template <typename ExecSpace, typename PatchTensor>
  requires Kokkos::is_execution_space_v<ExecSpace>
auto extract_point_to_host(const ExecSpace& exec,
                           const PatchTensor& patch_tensor, const size_t i,
                           const size_t e) {
  TensorMetafunctions::swap_type<double, PatchTensor> result{};
  const Kokkos::View<double*, Kokkos::HostSpace> host_values{
      "extract_point_to_host", patch_tensor.size()};
  for (size_t component = 0; component < patch_tensor.size(); ++component) {
    Kokkos::deep_copy(exec, Kokkos::subview(host_values, component),
                      Kokkos::subview(patch_tensor[component], i, e));
  }
  exec.fence("extract_point_to_host");
  for (size_t component = 0; component < patch_tensor.size(); ++component) {
    result[component] = host_values(component);
  }
  return result;
}
#endif  // SPECTRE_KOKKOS
