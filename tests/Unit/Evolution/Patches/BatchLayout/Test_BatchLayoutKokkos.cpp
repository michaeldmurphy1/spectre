// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "DataStructures/ApplyMatricesKokkos.hpp"
#include "DataStructures/ApplyPointwiseOnDeviceKokkos.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/DeviceArgumentsKokkos.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/TimeDerivativeKokkos.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivativesKokkos.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

// Benchmarks of the layout of batches of elements on the device (a lab for
// the question whether `PatchVariables` should be a flat `Variables`).
//
// The data of `components` tensor components of `elements` elements with
// `points` grid points each is indexed (point, component, element) in one of
// four layouts, which differ only in the strides:
// - element-major: as `PatchVariables`, strides (1, points, points *
//   components), so the data of each element is contiguous;
// - flat: as a flat `Variables` of all points of all elements, strides (1,
//   points * elements, points), so each component is contiguous;
// - flat-skewed: flat, but each component starts at a multiple of 128 bytes
//   and the stride between components is never a multiple of a large power of
//   two (see `skewed_component_stride`), which avoids that the components a
//   thread reads map to the same cache sets and memory channels;
// - padded: element-major, but each (component, element) run of points starts
//   at a multiple of 16 doubles (128 bytes), which separates the effect of the
//   alignment of the runs from that of the stride between components.
// With one component, element-major and flat are the same layout, which
// measures the noise.
//
// All kernels take the same strided views in all layouts, so they run the
// same code, and every configuration checks that all layouts give bitwise the
// same results as element-major.
//
// The ctest run only checks this on tiny batches. The benchmarks run if the
// environment variable `SPECTRE_BATCH_LAYOUT_EXPERIMENTS` lists experiments
// (comma separated, "all" for all):
// - streaming: thread per grid point, looping over the components:
//   "sum_broadcast" (reads all, writes their sum into all) and "axpy" (y = 2 x
//   + y per component, as a time stepper update);
// - mdrange: "sum_broadcast" with round 55's 2D MDRange policy over (point,
//   element) instead of the 1D range of `apply_pointwise_on_device`;
// - reduction: "element_max", a team per element reduces over all points and
//   components (as the RDMP and TCI data);
// - faces: "face_lower_xi" and "face_upper_zeta", gather a face of every
//   element (strided and contiguous) into a face batch in the same layout;
// - derivatives: "logical_derivatives" (`DeviceLogicalDerivatives`, a team
//   per component and element) of Legendre Gauss-Lobatto meshes and
//   "partial_derivatives" (`DevicePartialDerivatives` of 50 components with
//   an inverse Jacobian);
// - pointwise: "gh_time_derivative" (`gh::TimeDerivativeOnDevice`, static
//   mesh; its internal cache stays element-major), "compute_fluxes" and
//   "conservative_from_primitive" (ValenciaDivClean, through
//   `apply_pointwise_on_device`'s functor), also at face sizes;
// - sparse: "sparse_m<m>" reads m components of a wide batch of 20 or 50 (as
//   kernels that use a few tags of a large batch), with the L2 cache flushed
//   before each run;
// - gather: "gather_element_order" and "gather_component_order" copy elements
//   in a random order with one thread per value (as the data movement between
//   elements, faces and patches);
// - stencil: "stencil_x" and "stencil_z", a 7-point stencil along the first or
//   last dimension of cubes (as the FD reconstruction and derivatives);
// - matrix: "matrix_first_..." and "matrix_last_...", a matrix applied in the
//   first or last dimension of faces and cubes with one thread per value (as
//   interpolations, projections and filters);
// - projection: "projection", the production `DeviceApplyMatrices` from
//   extent^3 to (2 extent - 1)^3 points;
// - norms: "norms", the sum of squares of each component over the batch.
// Kernels a flat layout allows to write without splitting the index into grid
// point and element ("..._native") run that version in the flat layouts and
// the usual one in the others; kernels whose threads run over components come
// in two thread orders ("..._element_order", "..._component_order"), so that
// each layout can be compared with the kernel that suits it.
// The streaming, mdrange, reduction, faces and logical_derivatives
// experiments sweep the number of components with a fixed amount of input
// data (`..._GIGABYTES`, default 1, much larger than the L2 cache), the others
// use `..._POINTS` (default 2^21) grid points in total.
//
// Other environment variables (all `SPECTRE_BATCH_LAYOUT_...`):
// `POINTS_PER_ELEMENT`, `COMPONENTS`, `KERNELS`, `LAYOUTS` (comma separated
// values that restrict the configurations), `REPEATS` (timed
// runs per layout, default 21), `WARMUPS` (default 3), `PASSES` (repetitions
// of everything, default 2), `CHECK` (0 skips the comparison of the layouts,
// e.g. for a profiler) and `OUTPUT` (the CSV file, default
// batch_layout.csv). The timed runs of the layouts are interleaved, with the
// order rotated each round, so that drifts of the clock affect all equally.
namespace {
enum class Layout { ElementMajor, Flat, FlatSkewed, Padded };
constexpr std::array all_layouts{Layout::ElementMajor, Layout::Flat,
                                 Layout::FlatSkewed, Layout::Padded};
constexpr size_t number_of_layouts = all_layouts.size();

std::string layout_name(const Layout layout) {
  switch (layout) {
    case Layout::ElementMajor:
      return "element-major";
    case Layout::Flat:
      return "flat";
    case Layout::FlatSkewed:
      return "flat-skewed";
    case Layout::Padded:
      return "padded";
    default:
      ERROR("Unknown layout");
  }
}

using StridedView = Kokkos::View<double***, Kokkos::LayoutStride>;
using ConstStridedView = Kokkos::View<const double***, Kokkos::LayoutStride>;

// The points of a (component, element) run in the padded layout: a multiple
// of 16 doubles (128 bytes)
size_t padded_points(const size_t points) { return (points + 15) / 16 * 16; }

// The stride between components in the skewed flat layout: each component
// starts at a multiple of 128 bytes, and the stride is 384 bytes more, so that
// it is never a multiple of a large power of two (which would map the
// components a thread reads to the same cache sets and memory channels)
size_t skewed_component_stride(const size_t points) {
  return padded_points(points) + 48;
}

// The data of a batch in one of the layouts, as a strided view indexed
// (point, component, element) of one allocation
struct Batch {
  Batch() = default;
  Batch(const Kokkos::DefaultExecutionSpace& exec, const Layout layout_in,
        const size_t points, const size_t components, const size_t elements)
      : layout(layout_in) {
    std::array<size_t, 3> strides{};
    size_t size = 0;
    switch (layout) {
      case Layout::ElementMajor:
        strides = {1, points, points * components};
        size = points * components * elements;
        break;
      case Layout::Flat:
        strides = {1, points * elements, points};
        size = points * components * elements;
        break;
      case Layout::FlatSkewed:
        strides = {1, skewed_component_stride(points * elements), points};
        size = skewed_component_stride(points * elements) * components;
        break;
      case Layout::Padded:
        strides = {1, padded_points(points),
                   padded_points(points) * components};
        size = padded_points(points) * components * elements;
        break;
      default:
        ERROR("Unknown layout");
    }
    allocation = Kokkos::View<double*>{
        Kokkos::view_alloc(exec, "batch layout benchmark"), size};
    view = StridedView{allocation.data(),
                       Kokkos::LayoutStride(points, strides[0], components,
                                            strides[1], elements, strides[2])};
  }

  size_t points() const { return view.extent(0); }
  size_t components() const { return view.extent(1); }
  size_t elements() const { return view.extent(2); }

  Layout layout = Layout::ElementMajor;
  Kokkos::View<double*> allocation{};
  StridedView view{};
};

using Strided2D = Kokkos::View<double**, Kokkos::LayoutStride>;
using ConstStrided2D = Kokkos::View<const double**, Kokkos::LayoutStride>;

bool is_flat(const Layout layout) {
  return layout == Layout::Flat or layout == Layout::FlatSkewed;
}

// A batch in a flat layout as a view indexed (point of all elements,
// component), which kernels index without splitting the point index into
// grid point and element
Strided2D flat_view(const Batch& batch) {
  ASSERT(is_flat(batch.layout), "Only flat batches have a flat view");
  return Strided2D{
      batch.allocation.data(),
      Kokkos::LayoutStride(batch.points() * batch.elements(), 1,
                           batch.components(), batch.view.stride(1))};
}

// The tensors of component views (point, element) of the `Tags`, which are
// the components of the `batch` from `first_component` on in their order
template <typename... Tags>
tuples::TaggedTuple<::Tags::PatchView<Tags>...> patch_views(
    const Batch& batch, tmpl::list<Tags...> /*meta*/,
    const size_t first_component = 0) {
  tuples::TaggedTuple<::Tags::PatchView<Tags>...> result{};
  size_t component = first_component;
  tmpl::for_each<tmpl::list<Tags...>>(
      [&batch, &result, &component]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        auto& tensor = get<::Tags::PatchView<Tag>>(result);
        for (size_t i = 0; i < tensor.size(); ++i) {
          tensor[i] = Kokkos::subview(batch.view, Kokkos::ALL(), component,
                                      Kokkos::ALL());
          ++component;
        }
      });
  ASSERT(component <= batch.components(),
         "The tags have " << component - first_component
                          << " components, but the batch only "
                          << batch.components() - first_component
                          << " from the first one on");
  return result;
}

template <typename TagsList>
constexpr size_t number_of_components =
    Variables<TagsList>::number_of_independent_components;

// Fills the batch with values that differ between points, components and
// elements
struct Fill {
  StridedView view;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = view.extent(0);
    const size_t components = view.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t e = k / (points * components);
    view(i, c, e) =
        1.0 + 1.0e-3 * static_cast<double>((7 * i + 13 * c + 3 * e) % 101);
  }
};

void fill(const Kokkos::DefaultExecutionSpace& exec, const Batch& batch) {
  Kokkos::parallel_for(
      "batch layout fill",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
          exec, 0, batch.points() * batch.components() * batch.elements()),
      Fill{batch.view});
}

// Copies the element 0 of `source` to all elements of `destination`
struct Replicate {
  StridedView destination;
  ConstStridedView source;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = destination.extent(0);
    const size_t components = destination.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t e = k / (points * components);
    destination(i, c, e) = source(i, c, 0);
  }
};

// The host `variables` of one element in all elements of the `batch`
template <typename TagsList>
void replicate(const Kokkos::DefaultExecutionSpace& exec, const Batch& batch,
               const Variables<TagsList>& variables) {
  const size_t points = variables.number_of_grid_points();
  ASSERT(points == batch.points() and
             variables.number_of_independent_components == batch.components(),
         "The variables don't fit the batch");
  const Kokkos::View<double***, Kokkos::LayoutLeft> element{
      Kokkos::view_alloc(exec, "batch layout element"), points,
      batch.components(), 1};
  const auto host_element = Kokkos::create_mirror_view(element);
  for (size_t j = 0; j < variables.size(); ++j) {
    host_element.data()[j] = variables.data()[j];
  }
  Kokkos::deep_copy(exec, element, host_element);
  Kokkos::parallel_for(
      "batch layout replicate",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
          exec, 0, batch.points() * batch.components() * batch.elements()),
      Replicate{batch.view, element});
  // `host_element` is freed on return
  exec.fence();
}

// The largest absolute difference between two batches of the same shape
struct MaxDifference {
  ConstStridedView a;
  ConstStridedView b;
  KOKKOS_FUNCTION void operator()(const size_t k, double& result) const {
    const size_t points = a.extent(0);
    const size_t components = a.extent(1);
    const size_t i = k % points;
    const size_t c = (k / points) % components;
    const size_t e = k / (points * components);
    const double difference = Kokkos::abs(a(i, c, e) - b(i, c, e));
    // NaN counts as different
    if (not(difference <= result)) {
      result = difference == difference
                   ? difference
                   : Kokkos::Experimental::infinity_v<double>;
    }
  }
};

double max_difference(const Kokkos::DefaultExecutionSpace& exec, const Batch& a,
                      const Batch& b) {
  ASSERT(a.points() == b.points() and a.components() == b.components() and
             a.elements() == b.elements(),
         "The batches have different shapes");
  double result = 0.0;
  Kokkos::parallel_reduce(
      "batch layout difference",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
          exec, 0, a.points() * a.components() * a.elements()),
      MaxDifference{a.view, b.view}, Kokkos::Max<double>(result));
  return result;
}

double max_difference(const Kokkos::DefaultExecutionSpace& exec,
                      const Kokkos::View<double*>& a,
                      const Kokkos::View<double*>& b) {
  double result = 0.0;
  Kokkos::parallel_reduce(
      "batch layout difference",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, a.extent(0)),
      KOKKOS_LAMBDA(const size_t k, double& local) {
        const double difference = Kokkos::abs(a(k) - b(k));
        if (not(difference <= local)) {
          local = difference == difference
                      ? difference
                      : Kokkos::Experimental::infinity_v<double>;
        }
      },
      Kokkos::Max<double>(result));
  return result;
}

// ---------------------------------------------------------------------------
// Synthetic kernels

// Thread per grid point (the flat index of `apply_pointwise_on_device`):
// sums all components of `source` and writes the sum into all components of
// `destination`
struct SumBroadcast {
  ConstStridedView source;
  StridedView destination;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = source.extent(0);
    apply(k % points, k / points);
  }
  // For the MDRange policy over (point, element)
  KOKKOS_FUNCTION void operator()(const size_t i, const size_t e) const {
    apply(i, e);
  }
  KOKKOS_FUNCTION void apply(const size_t i, const size_t e) const {
    double sum = 0.0;
    for (size_t c = 0; c < source.extent(1); ++c) {
      sum += source(i, c, e);
    }
    for (size_t c = 0; c < destination.extent(1); ++c) {
      destination(i, c, e) = sum;
    }
  }
};

// Thread per grid point: y = 2 x + y for each component
struct Axpy {
  ConstStridedView x;
  StridedView y;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = x.extent(0);
    const size_t i = k % points;
    const size_t e = k / points;
    for (size_t c = 0; c < x.extent(1); ++c) {
      y(i, c, e) = 2.0 * x(i, c, e) + y(i, c, e);
    }
  }
};

// Team per element: the largest absolute value over all points and
// components, with consecutive threads at consecutive points
struct ElementMax {
  using Member = Kokkos::TeamPolicy<>::member_type;
  ConstStridedView u;
  Kokkos::View<double*> result;
  KOKKOS_FUNCTION void operator()(const Member& team) const {
    const auto e = static_cast<size_t>(team.league_rank());
    const size_t points = u.extent(0);
    double element_max = 0.0;
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, points * u.extent(1)),
        [&](const size_t j, double& local) {
          local = Kokkos::max(local, Kokkos::abs(u(j % points, j / points, e)));
        },
        Kokkos::Max<double>(element_max));
    Kokkos::single(Kokkos::PerTeam(team), [&]() { result(e) = element_max; });
  }
};

// Thread per face point: copies all components of the lower xi face (points
// `extent` apart) or the upper zeta face (contiguous) of a cube of `extent`^3
// points
template <bool UpperZeta>
struct FaceGather {
  ConstStridedView volume;
  StridedView face;
  size_t extent;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t face_points = extent * extent;
    const size_t f = k % face_points;
    const size_t e = k / face_points;
    const size_t i =
        UpperZeta ? extent * extent * (extent - 1) + f : extent * f;
    for (size_t c = 0; c < volume.extent(1); ++c) {
      face(f, c, e) = volume(i, c, e);
    }
  }
};

// The kernels below that a flat layout allows to write differently use the
// flat index directly ("native", no split into grid point and element), or run
// their threads over (point, component, element) in either order of the last
// two ("element order" follows element-major memory, "component order" flat
// memory), so that each layout can be measured with the kernel that suits it.

// `SumBroadcast` on flat batches, indexed by the flat index
struct SumBroadcastNative {
  ConstStrided2D source;
  Strided2D destination;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    double sum = 0.0;
    for (size_t c = 0; c < source.extent(1); ++c) {
      sum += source(k, c);
    }
    for (size_t c = 0; c < destination.extent(1); ++c) {
      destination(k, c) = sum;
    }
  }
};

// y = 2 x + y over the whole allocation, as a time stepper can update all
// values of a batch in any layout
struct AxpyStorage {
  Kokkos::View<const double*> x;
  Kokkos::View<double*> y;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    y(k) = 2.0 * x(k) + y(k);
  }
};

// Reads every `step`-th component of a wide batch (as a kernel that uses a
// few tags of a large batch) and writes them to a narrow batch
struct SparseRead {
  ConstStridedView wide;
  StridedView narrow;
  size_t step;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const size_t points = wide.extent(0);
    const size_t i = k % points;
    const size_t e = k / points;
    for (size_t j = 0; j < narrow.extent(1); ++j) {
      narrow(i, j, e) = 2.0 * wide(i, j * step, e);
    }
  }
};

struct SparseReadNative {
  ConstStrided2D wide;
  Strided2D narrow;
  size_t step;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    for (size_t j = 0; j < narrow.extent(1); ++j) {
      narrow(k, j) = 2.0 * wide(k, j * step);
    }
  }
};

// The (point, component, element) of thread `k` over `extents`, in element
// order or component order
template <bool ComponentOrder>
KOKKOS_FUNCTION Kokkos::Array<size_t, 3> thread_index(const size_t k,
                                                      const size_t points,
                                                      const size_t components,
                                                      const size_t elements) {
  if constexpr (ComponentOrder) {
    return {k % points, k / (points * elements), (k / points) % elements};
  } else {
    return {k % points, (k / points) % components, k / (points * components)};
  }
}

// Copies the elements `permutation` of `source` to `destination`, one thread
// per value (as the gathers and scatters of elements and faces by slot)
template <bool ComponentOrder>
struct Gather {
  ConstStridedView source;
  StridedView destination;
  Kokkos::View<const size_t*> permutation;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const auto [i, c, e] = thread_index<ComponentOrder>(
        k, destination.extent(0), destination.extent(1), destination.extent(2));
    destination(i, c, e) = source(i, c, permutation(e));
  }
};

// A 6th-order centered difference along one dimension of cubes of `extent`
// points per dimension (one-sided at the boundaries of each element), as the
// FD reconstruction and derivative stencils, one thread per grid point
struct Stencil {
  ConstStridedView u;
  StridedView result;
  size_t extent;
  size_t dimension_stride;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    constexpr Kokkos::Array<double, 7> weights{
        -1.0 / 60.0, 3.0 / 20.0,  -3.0 / 4.0, 0.0,
        3.0 / 4.0,   -3.0 / 20.0, 1.0 / 60.0};
    const size_t points = u.extent(0);
    const size_t i = k % points;
    const size_t e = k / points;
    const size_t a = (i / dimension_stride) % extent;
    const size_t base = i - a * dimension_stride;
    // The stencil is shifted inside the element at its boundaries
    const size_t first = a < 3 ? 0 : (a + 4 > extent ? extent - 7 : a - 3);
    for (size_t c = 0; c < u.extent(1); ++c) {
      double sum = 0.0;
      for (size_t s = 0; s < 7; ++s) {
        sum += weights[s] * u(base + (first + s) * dimension_stride, c, e);
      }
      result(i, c, e) = sum;
    }
  }
};

// The matrix `matrix` applied in one dimension (`dimension_stride`) of the
// elements, one thread per value (as the interpolations, projections and
// filters)
template <bool ComponentOrder>
struct MatrixInDimension {
  ConstStridedView source;
  StridedView destination;
  Kokkos::View<const double**, Kokkos::LayoutRight> matrix;
  size_t extent;
  size_t dimension_stride;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    const auto [i, c, e] = thread_index<ComponentOrder>(
        k, destination.extent(0), destination.extent(1), destination.extent(2));
    const size_t a = (i / dimension_stride) % extent;
    const size_t base = i - a * dimension_stride;
    double sum = 0.0;
    for (size_t j = 0; j < extent; ++j) {
      sum += matrix(a, j) * source(base + j * dimension_stride, c, e);
    }
    destination(i, c, e) = sum;
  }
};

// The sum of the squares of component `c` over all points of all elements (as
// the norms of observations)
struct ComponentSumOfSquares {
  ConstStridedView u;
  size_t c;
  KOKKOS_FUNCTION void operator()(const size_t k, double& sum) const {
    const size_t points = u.extent(0);
    const double value = u(k % points, c, k / points);
    sum += value * value;
  }
};

struct ComponentSumOfSquaresNative {
  ConstStrided2D u;
  size_t c;
  KOKKOS_FUNCTION void operator()(const size_t k, double& sum) const {
    const double value = u(k, c);
    sum += value * value;
  }
};

// Writes a buffer larger than the L2 cache, so that the next kernel starts
// with a cold cache
struct Flush {
  Kokkos::View<double*> buffer;
  KOKKOS_FUNCTION void operator()(const size_t k) const {
    buffer(k) = static_cast<double>(k);
  }
};

// ---------------------------------------------------------------------------
// Settings, timing and output

std::optional<std::string> environment(const std::string& name) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* const value =
      std::getenv(("SPECTRE_BATCH_LAYOUT_" + name).c_str());
  if (value == nullptr) {
    return std::nullopt;
  }
  return std::string{value};
}

std::vector<std::string> split(const std::string& list) {
  std::vector<std::string> result{};
  std::stringstream stream{list};
  std::string entry{};
  while (std::getline(stream, entry, ',')) {
    if (not entry.empty()) {
      result.push_back(entry);
    }
  }
  return result;
}

struct Settings {
  bool benchmark = false;
  std::vector<std::string> experiments{};
  // Restrictions, empty for none
  std::vector<std::string> points_per_element{};
  std::vector<std::string> components{};
  std::vector<std::string> kernels{};
  std::vector<std::string> layouts{};
  size_t repeats = 21;
  size_t warmups = 3;
  size_t passes = 2;
  bool check = true;
  // Bytes of input data of the sweeps over the number of components
  double sweep_bytes = 1.073741824e9;
  // Grid points of the derivatives with an inverse Jacobian and the pointwise
  // functions
  size_t total_points = size_t{1} << 21;
  // The sizes
  std::vector<size_t> sizes{36,  49,   64,   125,  216, 343,
                            512, 1331, 2197, 3375, 4913};
  std::vector<size_t> cube_extents{5, 6, 7, 8, 15, 17};
  std::vector<size_t> derivative_extents{5, 6, 7, 8};
  std::vector<size_t> component_counts{1, 2, 5, 10, 20, 50, 150};
  std::vector<size_t> mdrange_sizes{49, 343, 4913};
  std::vector<size_t> pointwise_sizes{16,  25,  36,   49,   64,  216,
                                      343, 512, 1331, 2197, 4913};
  // The sparse, gather, norms experiments
  std::vector<size_t> kernel_sizes{36, 49, 64, 216, 343, 512, 1331, 2197};
  std::vector<size_t> kernel_components{5, 50};
  std::vector<size_t> sparse_components{20, 50};
  std::vector<size_t> sparse_reads{1, 4, 10};
  // The sparse reads read this many bytes, from wide batches of at most
  // `sparse_wide_bytes`, with the L2 cache flushed before each run
  double sparse_read_bytes = 2.68435456e8;
  double sparse_wide_bytes = 4.294967296e9;
  std::vector<size_t> stencil_extents{7, 8, 11, 13, 17};
  std::vector<size_t> matrix_extents{6, 7, 8};
  std::vector<size_t> projection_extents{6, 7};
  // 128 MiB, more than twice the L2 cache of a GH200
  size_t flush_doubles = size_t{1} << 24;
  std::string output = "batch_layout.csv";

  bool runs(const std::string& experiment) const {
    return std::find(experiments.begin(), experiments.end(), experiment) !=
               experiments.end() or
           std::find(experiments.begin(), experiments.end(), "all") !=
               experiments.end();
  }
  static bool matches(const std::vector<std::string>& selection,
                      const std::string& value, const bool exact) {
    return selection.empty() or
           std::any_of(selection.begin(), selection.end(),
                       [&value, exact](const std::string& entry) {
                         return exact ? entry == value
                                      : value.find(entry) != std::string::npos;
                       });
  }
  bool selected(const std::string& kernel, const size_t points,
                const size_t number_of_components) const {
    return matches(kernels, kernel, true) and
           matches(points_per_element, std::to_string(points), true) and
           matches(components, std::to_string(number_of_components), true);
  }
  bool selected(const Layout layout) const {
    return matches(layouts, layout_name(layout), true);
  }
};

Settings benchmark_settings() {
  Settings settings{};
  const auto experiments = environment("EXPERIMENTS");
  if (not experiments.has_value()) {
    return settings;
  }
  settings.benchmark = true;
  settings.experiments = split(*experiments);
  const auto list = [](const std::string& name) {
    const auto value = environment(name);
    return value.has_value() ? split(*value) : std::vector<std::string>{};
  };
  settings.points_per_element = list("POINTS_PER_ELEMENT");
  settings.components = list("COMPONENTS");
  settings.kernels = list("KERNELS");
  settings.layouts = list("LAYOUTS");
  const auto number = [](const std::string& name, const double fallback) {
    const auto value = environment(name);
    return value.has_value() ? std::stod(*value) : fallback;
  };
  settings.repeats = static_cast<size_t>(number("REPEATS", 21.0));
  settings.warmups = static_cast<size_t>(number("WARMUPS", 3.0));
  settings.passes = static_cast<size_t>(number("PASSES", 2.0));
  settings.check = number("CHECK", 1.0) != 0.0;
  settings.sweep_bytes = number("GIGABYTES", 1.073741824) * 1.0e9;
  settings.sparse_read_bytes = settings.sweep_bytes / 4.0;
  settings.sparse_wide_bytes = 4.0 * settings.sweep_bytes;
  settings.total_points = static_cast<size_t>(
      number("POINTS", static_cast<double>(settings.total_points)));
  settings.output = environment("OUTPUT").value_or(settings.output);
  return settings;
}

// Tiny batches for the ctest run, which only checks that the layouts agree
Settings check_settings() {
  Settings settings{};
  settings.experiments = {"all"};
  settings.repeats = 1;
  settings.warmups = 0;
  settings.passes = 1;
  settings.sweep_bytes = 8.0 * 3.0 * 125.0;
  settings.total_points = 3 * 125;
  settings.sizes = {9, 27};
  settings.cube_extents = {3};
  settings.derivative_extents = {3, 4};
  settings.component_counts = {1, 3};
  settings.mdrange_sizes = {9};
  settings.pointwise_sizes = {9, 27};
  settings.kernel_sizes = {9, 27};
  settings.kernel_components = {1, 3};
  settings.sparse_components = {3, 6};
  settings.sparse_reads = {1, 3};
  settings.sparse_read_bytes = 8.0 * 300.0;
  settings.sparse_wide_bytes = 8.0 * 1800.0;
  settings.stencil_extents = {7};
  settings.matrix_extents = {3};
  settings.projection_extents = {3};
  settings.flush_doubles = 1024;
  settings.output = "";
  return settings;
}

struct Statistics {
  double median = 0.0;
  double lower_quartile = 0.0;
  double upper_quartile = 0.0;
  double minimum = 0.0;
};

Statistics statistics(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  const auto quantile = [&times](const double q) {
    const double position = q * static_cast<double>(times.size() - 1);
    const auto below = static_cast<size_t>(position);
    const size_t above = std::min(below + 1, times.size() - 1);
    const double weight = position - static_cast<double>(below);
    return (1.0 - weight) * times[below] + weight * times[above];
  };
  return {quantile(0.5), quantile(0.25), quantile(0.75), times.front()};
}

class Recorder {
 public:
  explicit Recorder(const Settings& settings) : settings_(&settings) {
    flush_buffer_ =
        Kokkos::View<double*>{"batch layout flush", settings.flush_doubles};
    if (not settings.output.empty()) {
      file_.open(settings.output, std::ios::app);
      file_ << "pass,experiment,kernel,points_per_element,elements,components,"
               "layout,median_ms,lower_quartile_ms,upper_quartile_ms,"
               "minimum_ms,bytes,max_difference\n";
    }
  }

  void set_pass(const size_t pass) { pass_ = pass; }

  // Times the `runs` of the layouts (`std::nullopt` for layouts that are not
  // selected), interleaved, and records them with the `differences` of their
  // results from element-major. With `flush`, the L2 cache is flushed before
  // each timed run (not timed).
  void time(const Kokkos::DefaultExecutionSpace& exec,
            const std::string& experiment, const std::string& kernel,
            const size_t points, const size_t elements, const size_t components,
            const double bytes,
            const std::array<std::optional<std::function<void()>>,
                             number_of_layouts>& runs,
            const std::array<double, number_of_layouts>& differences,
            const bool flush) {
    std::array<std::vector<double>, number_of_layouts> times{};
    for (size_t l = 0; l < number_of_layouts; ++l) {
      if (runs[l].has_value()) {
        for (size_t w = 0; w < settings_->warmups; ++w) {
          (*runs[l])();
        }
      }
    }
    exec.fence();
    for (size_t r = 0; r < settings_->repeats; ++r) {
      for (size_t j = 0; j < number_of_layouts; ++j) {
        const size_t l = (r + j) % number_of_layouts;
        if (not runs[l].has_value()) {
          continue;
        }
        if (flush) {
          Kokkos::parallel_for("batch layout flush",
                               Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
                                   exec, 0, flush_buffer_.extent(0)),
                               Flush{flush_buffer_});
          exec.fence();
        }
        const auto start = std::chrono::steady_clock::now();
        (*runs[l])();
        exec.fence();
        const auto stop = std::chrono::steady_clock::now();
        times[l].push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
      }
    }
    for (size_t l = 0; l < number_of_layouts; ++l) {
      // The results of all layouts are the same as element-major's
      CHECK(differences[l] == 0.0);
      if (not file_.is_open() or times[l].empty()) {
        continue;
      }
      const auto result = statistics(times[l]);
      file_ << pass_ << ',' << experiment << ',' << kernel << ',' << points
            << ',' << elements << ',' << components << ','
            << layout_name(gsl::at(all_layouts, l)) << ',' << result.median
            << ',' << result.lower_quartile << ',' << result.upper_quartile
            << ',' << result.minimum << ',' << bytes << ',' << differences[l]
            << '\n';
    }
    file_.flush();
  }

 private:
  const Settings* settings_;
  std::ofstream file_{};
  size_t pass_ = 0;
  Kokkos::View<double*> flush_buffer_{};
};

// The runs of the selected layouts and the differences of their results from
// element-major. `run(l)` runs the kernel on the data of layout `l`, and
// `difference(l)` returns the difference of its results from element-major's
// after one run of each.
template <typename Run, typename Difference>
void time_layouts(const gsl::not_null<Recorder*> recorder,
                  const Settings& settings,
                  const Kokkos::DefaultExecutionSpace& exec,
                  const std::string& experiment, const std::string& kernel,
                  const size_t points, const size_t elements,
                  const size_t components, const double bytes, const Run& run,
                  const Difference& difference, const bool flush = false) {
  std::array<std::optional<std::function<void()>>, number_of_layouts> runs{};
  std::array<double, number_of_layouts> differences{};
  for (size_t l = 0; l < number_of_layouts; ++l) {
    if (settings.selected(gsl::at(all_layouts, l))) {
      gsl::at(runs, l) = [&run, l]() { run(l); };
    }
  }
  if (settings.check) {
    for (size_t l = 0; l < number_of_layouts; ++l) {
      run(l);
    }
    for (size_t l = 1; l < number_of_layouts; ++l) {
      gsl::at(differences, l) = difference(l);
    }
  }
  recorder->time(exec, experiment, kernel, points, elements, components, bytes,
                 runs, differences, flush);
}

// The batches of all layouts
std::array<Batch, number_of_layouts> make_batches(
    const Kokkos::DefaultExecutionSpace& exec, const size_t points,
    const size_t components, const size_t elements) {
  std::array<Batch, number_of_layouts> result{};
  for (size_t l = 0; l < number_of_layouts; ++l) {
    gsl::at(result, l) =
        Batch{exec, gsl::at(all_layouts, l), points, components, elements};
  }
  return result;
}

// The number of elements with `points` grid points each that hold about
// `total_points` grid points
size_t elements_for(const double total_points, const size_t points) {
  return std::max(size_t{1}, static_cast<size_t>(total_points /
                                                 static_cast<double>(points)));
}

// ---------------------------------------------------------------------------
// Experiments

void streaming(const gsl::not_null<Recorder*> recorder,
               const Settings& settings,
               const Kokkos::DefaultExecutionSpace& exec, const bool mdrange) {
  const std::string experiment = mdrange ? "mdrange" : "streaming";
  const std::vector<std::string> kernels =
      mdrange
          ? std::vector<std::string>{"sum_broadcast_mdrange"}
          : std::vector<std::string>{"sum_broadcast", "sum_broadcast_native",
                                     "axpy", "axpy_storage"};
  for (const auto& kernel : kernels) {
    for (const size_t points :
         mdrange ? settings.mdrange_sizes : settings.sizes) {
      for (const size_t components :
           mdrange ? std::vector<size_t>{std::min(
                         size_t{50}, settings.component_counts.back())}
                   : settings.component_counts) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto inputs = make_batches(exec, points, components, elements);
        auto outputs = make_batches(exec, points, components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(inputs, l));
          fill(exec, gsl::at(outputs, l));
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          const auto& input = gsl::at(inputs, l).view;
          const auto& output = gsl::at(outputs, l).view;
          const auto layout = gsl::at(inputs, l).layout;
          if (kernel == "axpy") {
            Kokkos::parallel_for("batch layout axpy",
                                 Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
                                     exec, 0, points * elements),
                                 Axpy{input, output});
          } else if (kernel == "axpy_storage") {
            Kokkos::parallel_for(
                "batch layout axpy_storage",
                Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
                    exec, 0, gsl::at(outputs, l).allocation.extent(0)),
                AxpyStorage{gsl::at(inputs, l).allocation,
                            gsl::at(outputs, l).allocation});
          } else if (kernel == "sum_broadcast_native" and is_flat(layout)) {
            Kokkos::parallel_for(
                "batch layout sum_broadcast_native",
                Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
                    exec, 0, points * elements),
                SumBroadcastNative{flat_view(gsl::at(inputs, l)),
                                   flat_view(gsl::at(outputs, l))});
          } else if (mdrange) {
            Kokkos::parallel_for("batch layout sum_broadcast_mdrange",
                                 Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                     exec, {0, 0}, {points, elements}),
                                 SumBroadcast{input, output});
          } else {
            Kokkos::parallel_for("batch layout sum_broadcast",
                                 Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(
                                     exec, 0, points * elements),
                                 SumBroadcast{input, output});
          }
        };
        // Axpy accumulates, so its check runs once on freshly filled data
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(outputs, l), outputs[0]);
        };
        const double values = static_cast<double>(points * elements) *
                              static_cast<double>(components);
        time_layouts(
            recorder, settings, exec, experiment, kernel, points, elements,
            components,
            8.0 * values *
                (kernel == "axpy" or kernel == "axpy_storage" ? 3.0 : 2.0),
            run, difference);
      }
    }
  }
}

void reduction(const gsl::not_null<Recorder*> recorder,
               const Settings& settings,
               const Kokkos::DefaultExecutionSpace& exec) {
  const std::string kernel = "element_max";
  for (const size_t points : settings.sizes) {
    for (const size_t components : settings.component_counts) {
      if (not settings.selected(kernel, points, components)) {
        continue;
      }
      const size_t elements = elements_for(
          settings.sweep_bytes / (8.0 * static_cast<double>(components)),
          points);
      auto inputs = make_batches(exec, points, components, elements);
      std::array<Kokkos::View<double*>, number_of_layouts> outputs{};
      for (size_t l = 0; l < number_of_layouts; ++l) {
        fill(exec, gsl::at(inputs, l));
        gsl::at(outputs, l) = Kokkos::View<double*>{
            Kokkos::view_alloc(exec, "batch layout element max"), elements};
      }
      exec.fence();
      const auto run = [&](const size_t l) {
        Kokkos::parallel_for(
            "batch layout element_max",
            Kokkos::TeamPolicy<>(exec, static_cast<int>(elements),
                                 Kokkos::AUTO),
            ElementMax{gsl::at(inputs, l).view, gsl::at(outputs, l)});
      };
      const auto difference = [&](const size_t l) {
        return max_difference(exec, gsl::at(outputs, l), outputs[0]);
      };
      time_layouts(recorder, settings, exec, "reduction", kernel, points,
                   elements, components,
                   8.0 * static_cast<double>(points * elements) *
                       static_cast<double>(components),
                   run, difference);
    }
  }
}

void faces(const gsl::not_null<Recorder*> recorder, const Settings& settings,
           const Kokkos::DefaultExecutionSpace& exec) {
  for (const bool upper_zeta : {false, true}) {
    const std::string kernel = upper_zeta ? "face_upper_zeta" : "face_lower_xi";
    for (const size_t extent : settings.cube_extents) {
      const size_t points = extent * extent * extent;
      for (const size_t components : settings.component_counts) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto volumes = make_batches(exec, points, components, elements);
        auto face_batches =
            make_batches(exec, extent * extent, components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(volumes, l));
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
              exec, 0, extent * extent * elements);
          if (upper_zeta) {
            Kokkos::parallel_for(
                "batch layout face_upper_zeta", policy,
                FaceGather<true>{gsl::at(volumes, l).view,
                                 gsl::at(face_batches, l).view, extent});
          } else {
            Kokkos::parallel_for(
                "batch layout face_lower_xi", policy,
                FaceGather<false>{gsl::at(volumes, l).view,
                                  gsl::at(face_batches, l).view, extent});
          }
        };
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(face_batches, l),
                                face_batches[0]);
        };
        time_layouts(recorder, settings, exec, "faces", kernel, points,
                     elements, components,
                     2.0 * 8.0 * static_cast<double>(extent * extent) *
                         static_cast<double>(elements * components),
                     run, difference);
      }
    }
  }
}

void derivatives(const gsl::not_null<Recorder*> recorder,
                 const Settings& settings,
                 const Kokkos::DefaultExecutionSpace& exec) {
  for (const size_t extent : settings.derivative_extents) {
    const Mesh<3> mesh{extent, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
    const size_t points = mesh.number_of_grid_points();
    {
      const std::string kernel = "logical_derivatives";
      DeviceLogicalDerivatives logical_derivatives{mesh};
      for (const size_t components : settings.component_counts) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto inputs = make_batches(exec, points, components, elements);
        auto outputs = make_batches(exec, points, 3 * components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(inputs, l));
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          logical_derivatives.apply(exec, gsl::at(outputs, l).view,
                                    gsl::at(inputs, l).view);
        };
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(outputs, l), outputs[0]);
        };
        time_layouts(recorder, settings, exec, "derivatives", kernel, points,
                     elements, components,
                     4.0 * 8.0 * static_cast<double>(points * elements) *
                         static_cast<double>(components),
                     run, difference);
      }
    }
    {
      // The 50 evolved components of GH, with an inverse Jacobian in the
      // same layout
      const std::string kernel = "partial_derivatives";
      const size_t components =
          std::min(size_t{50}, settings.component_counts.back());
      if (not settings.selected(kernel, points, components)) {
        continue;
      }
      std::vector<std::array<size_t, 2>> derivative_components{};
      for (size_t source = 0; source < components; ++source) {
        for (size_t d = 0; d < 3; ++d) {
          derivative_components.push_back({d, source});
        }
      }
      DevicePartialDerivatives partial_derivatives{mesh, derivative_components};
      const size_t elements =
          elements_for(static_cast<double>(settings.total_points), points);
      auto inputs = make_batches(exec, points, components, elements);
      auto jacobians = make_batches(exec, points, 9, elements);
      auto outputs = make_batches(exec, points, 3 * components, elements);
      for (size_t l = 0; l < number_of_layouts; ++l) {
        fill(exec, gsl::at(inputs, l));
        fill(exec, gsl::at(jacobians, l));
      }
      exec.fence();
      const auto run = [&](const size_t l) {
        partial_derivatives.apply(exec, gsl::at(outputs, l).view,
                                  gsl::at(inputs, l).view,
                                  gsl::at(jacobians, l).view);
      };
      const auto difference = [&](const size_t l) {
        return max_difference(exec, gsl::at(outputs, l), outputs[0]);
      };
      time_layouts(recorder, settings, exec, "derivatives", kernel, points,
                   elements, components,
                   8.0 * static_cast<double>(points * elements) *
                       static_cast<double>(4 * components + 9),
                   run, difference);
    }
  }
}

// GH time derivative
using GhDevice = gh::TimeDerivativeOnDevice;
using gh_return_tags =
    tmpl::list<::Tags::dt<GhDevice::spacetime_metric_tag>,
               ::Tags::dt<GhDevice::pi_tag>, ::Tags::dt<GhDevice::phi_tag>>;
using gh_argument_tags =
    tmpl::list<GhDevice::deriv<GhDevice::spacetime_metric_tag>,
               GhDevice::deriv<GhDevice::pi_tag>,
               GhDevice::deriv<GhDevice::phi_tag>,
               GhDevice::spacetime_metric_tag, GhDevice::pi_tag,
               GhDevice::phi_tag, gh::Tags::ConstraintGamma0,
               gh::Tags::ConstraintGamma1, gh::Tags::ConstraintGamma2>;

// Random GH arguments with a spacetime metric close to Minkowski
Variables<gh_argument_tags> gh_arguments(
    const gsl::not_null<std::mt19937*> generator, const size_t points) {
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  Variables<gh_argument_tags> args{points};
  fill_with_random_values(make_not_null(&args), generator,
                          make_not_null(&distribution));
  auto& spacetime_metric = get<GhDevice::spacetime_metric_tag>(args);
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = a; b < 4; ++b) {
      spacetime_metric.get(a, b) *= 0.1;
    }
    spacetime_metric.get(a, a) += a == 0 ? -1.0 : 1.0;
  }
  for (auto* gamma : {&get(get<gh::Tags::ConstraintGamma0>(args)),
                      &get(get<gh::Tags::ConstraintGamma1>(args)),
                      &get(get<gh::Tags::ConstraintGamma2>(args))}) {
    *gamma = abs(*gamma);
  }
  return args;
}

// Random Valencia arguments in [0.1, 1] with spatial metrics close to flat
template <typename TagsList>
Variables<TagsList> valencia_arguments(
    const gsl::not_null<std::mt19937*> generator, const size_t points) {
  std::uniform_real_distribution<> distribution(0.1, 1.0);
  Variables<TagsList> args{points};
  fill_with_random_values(make_not_null(&args), generator,
                          make_not_null(&distribution));
  tmpl::for_each<TagsList>([&args]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    if constexpr (std::is_same_v<Tag, gr::Tags::SpatialMetric<DataVector, 3>> or
                  std::is_same_v<
                      Tag, gr::Tags::InverseSpatialMetric<DataVector, 3>>) {
      auto& metric = get<Tag>(args);
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = i; j < 3; ++j) {
          metric.get(i, j) *= 0.1;
        }
        metric.get(i, i) += 1.0;
      }
    }
  });
  return args;
}

template <typename Function>
void pointwise_function(const gsl::not_null<Recorder*> recorder,
                        const Settings& settings,
                        const Kokkos::DefaultExecutionSpace& exec,
                        const std::string& kernel,
                        const gsl::not_null<std::mt19937*> generator) {
  using return_tags = typename Function::return_tags;
  using argument_tags = typename Function::argument_tags;
  constexpr size_t result_components = number_of_components<return_tags>;
  constexpr size_t argument_components = number_of_components<argument_tags>;
  for (const size_t points : settings.pointwise_sizes) {
    if (not settings.selected(kernel, points, argument_components)) {
      continue;
    }
    const size_t elements =
        elements_for(static_cast<double>(settings.total_points), points);
    auto arguments = make_batches(exec, points, argument_components, elements);
    auto results = make_batches(exec, points, result_components, elements);
    const auto element_arguments =
        valencia_arguments<argument_tags>(generator, points);
    for (size_t l = 0; l < number_of_layouts; ++l) {
      replicate(exec, gsl::at(arguments, l), element_arguments);
    }
    const auto run = [&](const size_t l) {
      const auto result_views = patch_views(gsl::at(results, l), return_tags{});
      const auto argument_views =
          patch_views(gsl::at(arguments, l), argument_tags{});
      ApplyPointwiseOnDevice_detail::apply_on_batch<Function>(
          exec, result_views, points, elements, argument_tags{},
          [&]<typename... ArgumentTags>(tmpl::list<ArgumentTags...> /*meta*/) {
            return make_device_arguments<ArgumentTags...>(
                exec, get<::Tags::PatchView<ArgumentTags>>(argument_views)...);
          }(argument_tags{}));
    };
    const auto difference = [&](const size_t l) {
      return max_difference(exec, gsl::at(results, l), results[0]);
    };
    time_layouts(
        recorder, settings, exec, "pointwise", kernel, points, elements,
        argument_components,
        8.0 * static_cast<double>(points * elements) *
            static_cast<double>(argument_components + result_components),
        run, difference);
  }
}

void gh_time_derivative(const gsl::not_null<Recorder*> recorder,
                        const Settings& settings,
                        const Kokkos::DefaultExecutionSpace& exec,
                        const gsl::not_null<std::mt19937*> generator) {
  const std::string kernel = "gh_time_derivative";
  constexpr size_t result_components = number_of_components<gh_return_tags>;
  constexpr size_t argument_components = number_of_components<gh_argument_tags>;
  for (const size_t points : settings.pointwise_sizes) {
    if (not settings.selected(kernel, points, argument_components)) {
      continue;
    }
    const size_t elements =
        elements_for(static_cast<double>(settings.total_points), points);
    auto arguments = make_batches(exec, points, argument_components, elements);
    auto results = make_batches(exec, points, result_components, elements);
    const auto element_arguments = gh_arguments(generator, points);
    for (size_t l = 0; l < number_of_layouts; ++l) {
      replicate(exec, gsl::at(arguments, l), element_arguments);
    }
    GhDevice time_derivative{};
    const auto run = [&](const size_t l) {
      const auto result = patch_views(gsl::at(results, l), gh_return_tags{});
      const auto args = patch_views(gsl::at(arguments, l), gh_argument_tags{});
      const auto arg = [&args]<typename Tag>(Tag /*meta*/) -> const auto& {
        return get<::Tags::PatchView<Tag>>(args);
      };
      time_derivative.apply(
          exec, get<::Tags::PatchView<tmpl::at_c<gh_return_tags, 0>>>(result),
          get<::Tags::PatchView<tmpl::at_c<gh_return_tags, 1>>>(result),
          get<::Tags::PatchView<tmpl::at_c<gh_return_tags, 2>>>(result),
          arg(tmpl::at_c<gh_argument_tags, 0>{}),
          arg(tmpl::at_c<gh_argument_tags, 1>{}),
          arg(tmpl::at_c<gh_argument_tags, 2>{}),
          arg(GhDevice::spacetime_metric_tag{}), arg(GhDevice::pi_tag{}),
          arg(GhDevice::phi_tag{}), arg(gh::Tags::ConstraintGamma0{}),
          arg(gh::Tags::ConstraintGamma1{}), arg(gh::Tags::ConstraintGamma2{}),
          std::nullopt, std::nullopt, std::nullopt);
    };
    const auto difference = [&](const size_t l) {
      return max_difference(exec, gsl::at(results, l), results[0]);
    };
    time_layouts(
        recorder, settings, exec, "pointwise", kernel, points, elements,
        argument_components,
        8.0 * static_cast<double>(points * elements) *
            static_cast<double>(argument_components + result_components),
        run, difference);
  }
}

// Kernels that read a few components of a wide batch, with the L2 cache
// flushed before each run
void sparse(const gsl::not_null<Recorder*> recorder, const Settings& settings,
            const Kokkos::DefaultExecutionSpace& exec) {
  for (const size_t components : settings.sparse_components) {
    for (const size_t reads : settings.sparse_reads) {
      if (reads > components) {
        continue;
      }
      const size_t step = components / reads;
      for (const bool native : {false, true}) {
        const std::string kernel =
            (native ? "sparse_native_m" : "sparse_m") + std::to_string(reads);
        for (const size_t points : settings.kernel_sizes) {
          if (not settings.selected(kernel, points, components)) {
            continue;
          }
          const double total_points = std::min(
              settings.sparse_read_bytes / (8.0 * static_cast<double>(reads)),
              settings.sparse_wide_bytes /
                  (8.0 * static_cast<double>(components)));
          const size_t elements = elements_for(total_points, points);
          auto wide = make_batches(exec, points, components, elements);
          auto narrow = make_batches(exec, points, reads, elements);
          for (size_t l = 0; l < number_of_layouts; ++l) {
            fill(exec, gsl::at(wide, l));
          }
          exec.fence();
          const auto run = [&](const size_t l) {
            const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
                exec, 0, points * elements);
            if (native and is_flat(gsl::at(wide, l).layout)) {
              Kokkos::parallel_for(
                  "batch layout sparse_native", policy,
                  SparseReadNative{flat_view(gsl::at(wide, l)),
                                   flat_view(gsl::at(narrow, l)), step});
            } else {
              Kokkos::parallel_for("batch layout sparse", policy,
                                   SparseRead{gsl::at(wide, l).view,
                                              gsl::at(narrow, l).view, step});
            }
          };
          const auto difference = [&](const size_t l) {
            return max_difference(exec, gsl::at(narrow, l), narrow[0]);
          };
          time_layouts(recorder, settings, exec, "sparse", kernel, points,
                       elements, components,
                       2.0 * 8.0 * static_cast<double>(points * elements) *
                           static_cast<double>(reads),
                       run, difference, true);
        }
      }
    }
  }
}

// Gathers of elements by a random permutation, as the data movement between
// elements, faces and patches
void gather(const gsl::not_null<Recorder*> recorder, const Settings& settings,
            const Kokkos::DefaultExecutionSpace& exec,
            const gsl::not_null<std::mt19937*> generator) {
  for (const bool component_order : {false, true}) {
    const std::string kernel =
        component_order ? "gather_component_order" : "gather_element_order";
    for (const size_t points : settings.kernel_sizes) {
      for (const size_t components : settings.kernel_components) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto sources = make_batches(exec, points, components, elements);
        auto destinations = make_batches(exec, points, components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(sources, l));
        }
        std::vector<size_t> host_permutation(elements);
        std::iota(host_permutation.begin(), host_permutation.end(), size_t{0});
        std::shuffle(host_permutation.begin(), host_permutation.end(),
                     *generator);
        const Kokkos::View<size_t*> permutation{"batch layout permutation",
                                                elements};
        Kokkos::deep_copy(exec, permutation,
                          Kokkos::View<const size_t*, Kokkos::HostSpace,
                                       Kokkos::MemoryUnmanaged>{
                              host_permutation.data(), elements});
        exec.fence();
        const auto run = [&](const size_t l) {
          const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
              exec, 0, points * components * elements);
          if (component_order) {
            Kokkos::parallel_for(
                "batch layout gather", policy,
                Gather<true>{gsl::at(sources, l).view,
                             gsl::at(destinations, l).view, permutation});
          } else {
            Kokkos::parallel_for(
                "batch layout gather", policy,
                Gather<false>{gsl::at(sources, l).view,
                              gsl::at(destinations, l).view, permutation});
          }
        };
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(destinations, l),
                                destinations[0]);
        };
        time_layouts(recorder, settings, exec, "gather", kernel, points,
                     elements, components,
                     2.0 * 8.0 * static_cast<double>(points * elements) *
                         static_cast<double>(components),
                     run, difference);
      }
    }
  }
}

// FD-like stencils along the first and last dimension of cubes
void stencil(const gsl::not_null<Recorder*> recorder, const Settings& settings,
             const Kokkos::DefaultExecutionSpace& exec) {
  for (const bool last_dimension : {false, true}) {
    const std::string kernel = last_dimension ? "stencil_z" : "stencil_x";
    for (const size_t extent : settings.stencil_extents) {
      ASSERT(extent >= 7, "The stencil needs 7 points per dimension");
      const size_t points = extent * extent * extent;
      for (const size_t components : settings.kernel_components) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto inputs = make_batches(exec, points, components, elements);
        auto outputs = make_batches(exec, points, components, elements);
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(inputs, l));
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          Kokkos::parallel_for(
              "batch layout stencil",
              Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0,
                                                             points * elements),
              Stencil{gsl::at(inputs, l).view, gsl::at(outputs, l).view, extent,
                      last_dimension ? extent * extent : 1});
        };
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(outputs, l), outputs[0]);
        };
        time_layouts(recorder, settings, exec, "stencil", kernel, points,
                     elements, components,
                     2.0 * 8.0 * static_cast<double>(points * elements) *
                         static_cast<double>(components),
                     run, difference);
      }
    }
  }
}

// A matrix in the first or last dimension of faces (2D) and cubes (3D), one
// thread per value in element order or component order
void matrix(const gsl::not_null<Recorder*> recorder, const Settings& settings,
            const Kokkos::DefaultExecutionSpace& exec,
            const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  for (const size_t dimensions : {2, 3}) {
    for (const size_t extent : settings.matrix_extents) {
      const size_t points =
          dimensions == 2 ? extent * extent : extent * extent * extent;
      const Kokkos::View<double**, Kokkos::LayoutRight> matrix_values{
          "batch layout matrix", extent, extent};
      const auto host_matrix = Kokkos::create_mirror_view(matrix_values);
      for (size_t a = 0; a < extent; ++a) {
        for (size_t b = 0; b < extent; ++b) {
          host_matrix(a, b) = distribution(*generator);
        }
      }
      Kokkos::deep_copy(matrix_values, host_matrix);
      for (const bool last_dimension : {false, true}) {
        for (const bool component_order : {false, true}) {
          const std::string kernel =
              std::string{last_dimension ? "matrix_last" : "matrix_first"} +
              (component_order ? "_component_order" : "_element_order");
          for (const size_t components : settings.kernel_components) {
            if (not settings.selected(kernel, points, components)) {
              continue;
            }
            const size_t elements = elements_for(
                settings.sweep_bytes / (8.0 * static_cast<double>(components)),
                points);
            auto inputs = make_batches(exec, points, components, elements);
            auto outputs = make_batches(exec, points, components, elements);
            for (size_t l = 0; l < number_of_layouts; ++l) {
              fill(exec, gsl::at(inputs, l));
            }
            exec.fence();
            const size_t dimension_stride =
                last_dimension ? points / extent : 1;
            const auto run = [&](const size_t l) {
              const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
                  exec, 0, points * components * elements);
              if (component_order) {
                Kokkos::parallel_for(
                    "batch layout matrix", policy,
                    MatrixInDimension<true>{
                        gsl::at(inputs, l).view, gsl::at(outputs, l).view,
                        matrix_values, extent, dimension_stride});
              } else {
                Kokkos::parallel_for(
                    "batch layout matrix", policy,
                    MatrixInDimension<false>{
                        gsl::at(inputs, l).view, gsl::at(outputs, l).view,
                        matrix_values, extent, dimension_stride});
              }
            };
            const auto difference = [&](const size_t l) {
              return max_difference(exec, gsl::at(outputs, l), outputs[0]);
            };
            time_layouts(recorder, settings, exec, "matrix", kernel, points,
                         elements, components,
                         2.0 * 8.0 * static_cast<double>(points * elements) *
                             static_cast<double>(components),
                         run, difference);
          }
        }
      }
    }
  }
}

// The production `DeviceApplyMatrices` projecting cubes of `extent`^3 points
// to (2 `extent` - 1)^3 points in three kernels (as the DG to FD projection),
// whose intermediate buffers are element-major in all layouts
void projection(const gsl::not_null<Recorder*> recorder,
                const Settings& settings,
                const Kokkos::DefaultExecutionSpace& exec,
                const gsl::not_null<std::mt19937*> generator) {
  const std::string kernel = "projection";
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  for (const size_t extent : settings.projection_extents) {
    const size_t points = extent * extent * extent;
    const size_t fine_extent = 2 * extent - 1;
    Matrix matrix_values(fine_extent, extent);
    for (size_t a = 0; a < fine_extent; ++a) {
      for (size_t b = 0; b < extent; ++b) {
        matrix_values(a, b) = distribution(*generator);
      }
    }
    DeviceApplyMatrices apply_matrices{
        {matrix_values, matrix_values, matrix_values},
        Index<3>{extent, extent, extent}};
    const size_t fine_points = fine_extent * fine_extent * fine_extent;
    for (const size_t components : settings.kernel_components) {
      if (not settings.selected(kernel, points, components)) {
        continue;
      }
      // A quarter of the input of the sweeps, since the result is larger
      const size_t elements = elements_for(
          settings.sweep_bytes / (32.0 * static_cast<double>(components)),
          points);
      auto inputs = make_batches(exec, points, components, elements);
      auto outputs = make_batches(exec, fine_points, components, elements);
      for (size_t l = 0; l < number_of_layouts; ++l) {
        fill(exec, gsl::at(inputs, l));
      }
      exec.fence();
      const auto run = [&](const size_t l) {
        apply_matrices.apply(exec, gsl::at(outputs, l).view,
                             gsl::at(inputs, l).view);
      };
      const auto difference = [&](const size_t l) {
        return max_difference(exec, gsl::at(outputs, l), outputs[0]);
      };
      time_layouts(recorder, settings, exec, "projection", kernel, points,
                   elements, components,
                   8.0 *
                       static_cast<double>((points + fine_points) * elements) *
                       static_cast<double>(components),
                   run, difference);
    }
  }
}

// The sum of squares of each component over all points of all elements, one
// reduction per component
void norms(const gsl::not_null<Recorder*> recorder, const Settings& settings,
           const Kokkos::DefaultExecutionSpace& exec) {
  for (const bool native : {false, true}) {
    const std::string kernel = native ? "norms_native" : "norms";
    for (const size_t points : settings.kernel_sizes) {
      for (const size_t components : settings.kernel_components) {
        if (not settings.selected(kernel, points, components)) {
          continue;
        }
        const size_t elements = elements_for(
            settings.sweep_bytes / (8.0 * static_cast<double>(components)),
            points);
        auto inputs = make_batches(exec, points, components, elements);
        std::array<Kokkos::View<double*>, number_of_layouts> results{};
        for (size_t l = 0; l < number_of_layouts; ++l) {
          fill(exec, gsl::at(inputs, l));
          gsl::at(results, l) =
              Kokkos::View<double*>{"batch layout norms", components};
        }
        exec.fence();
        const auto run = [&](const size_t l) {
          const Kokkos::RangePolicy<Kokkos::IndexType<size_t>> policy(
              exec, 0, points * elements);
          for (size_t c = 0; c < components; ++c) {
            const auto result = Kokkos::subview(gsl::at(results, l), c);
            if (native and is_flat(gsl::at(inputs, l).layout)) {
              Kokkos::parallel_reduce(
                  "batch layout norms", policy,
                  ComponentSumOfSquaresNative{flat_view(gsl::at(inputs, l)), c},
                  result);
            } else {
              Kokkos::parallel_reduce(
                  "batch layout norms", policy,
                  ComponentSumOfSquares{gsl::at(inputs, l).view, c}, result);
            }
          }
        };
        const auto difference = [&](const size_t l) {
          return max_difference(exec, gsl::at(results, l), results[0]);
        };
        time_layouts(recorder, settings, exec, "norms", kernel, points,
                     elements, components,
                     8.0 * static_cast<double>(points * elements) *
                         static_cast<double>(components),
                     run, difference);
      }
    }
  }
}

void run_experiments(const Settings& settings) {
  // NaNs and overflow in the synthetic data don't matter for the timing
  const ScopedFpeState disable_fpes{false};
  const Kokkos::DefaultExecutionSpace exec{};
  Recorder recorder{settings};
  MAKE_GENERATOR(generator);
  for (size_t pass = 0; pass < settings.passes; ++pass) {
    recorder.set_pass(pass);
    if (settings.runs("streaming")) {
      streaming(make_not_null(&recorder), settings, exec, false);
    }
    if (settings.runs("mdrange")) {
      streaming(make_not_null(&recorder), settings, exec, true);
    }
    if (settings.runs("reduction")) {
      reduction(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("faces")) {
      faces(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("derivatives")) {
      derivatives(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("sparse")) {
      sparse(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("gather")) {
      gather(make_not_null(&recorder), settings, exec,
             make_not_null(&generator));
    }
    if (settings.runs("stencil")) {
      stencil(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("matrix")) {
      matrix(make_not_null(&recorder), settings, exec,
             make_not_null(&generator));
    }
    if (settings.runs("projection")) {
      projection(make_not_null(&recorder), settings, exec,
                 make_not_null(&generator));
    }
    if (settings.runs("norms")) {
      norms(make_not_null(&recorder), settings, exec);
    }
    if (settings.runs("pointwise")) {
      gh_time_derivative(make_not_null(&recorder), settings, exec,
                         make_not_null(&generator));
      pointwise_function<grmhd::ValenciaDivClean::ComputeFluxes>(
          make_not_null(&recorder), settings, exec, "compute_fluxes",
          make_not_null(&generator));
      pointwise_function<grmhd::ValenciaDivClean::ConservativeFromPrimitive>(
          make_not_null(&recorder), settings, exec,
          "conservative_from_primitive", make_not_null(&generator));
    }
  }
}
}  // namespace

// [[TimeOut, 10]]
SPECTRE_TEST_CASE("Unit.Evolution.Patches.BatchLayout.Kokkos",
                  "[Unit][Evolution][Kokkos]") {
  const auto settings = benchmark_settings();
  run_experiments(settings.benchmark ? settings : check_settings());
}
