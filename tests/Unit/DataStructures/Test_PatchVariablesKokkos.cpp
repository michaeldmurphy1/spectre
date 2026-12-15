// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/PatchVariablesKokkos.hpp"
#include "DataStructures/Tags/MirrorView.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesKokkos.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/TestTags.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using ScalarTag = TestHelpers::Tags::Scalar<DataVector>;
using VectorTag = TestHelpers::Tags::Vector<DataVector>;
using tags = tmpl::list<ScalarTag, VectorTag>;
constexpr size_t num_components = 4;

constexpr size_t num_points = 5;
constexpr size_t num_elements = 3;
template <PatchLayout Layout,
          typename Space = Kokkos::DefaultExecutionSpace::memory_space>
using Patch = PatchVariablesWithLayout<tags, Space, Layout>;

// Calls `function` with `std::integral_constant`s of both layouts
template <typename Function>
void for_each_layout(const Function& function) {
  function(std::integral_constant<PatchLayout, PatchLayout::Flat>{});
  function(std::integral_constant<PatchLayout, PatchLayout::ElementMajor>{});
}

// The element-by-element accessors only exist for the layouts that support
// them
template <typename T>
concept HasVariables = requires(const T& patch) { patch.variables(); };
template <typename T>
concept HasElements = requires(const T& patch) { patch.element(0); };
static_assert(HasVariables<PatchVariables<tags>>);
static_assert(not HasElements<PatchVariables<tags>>);
static_assert(HasElements<ElementMajorPatchVariables<tags>>);
static_assert(not HasVariables<ElementMajorPatchVariables<tags>>);
static_assert(std::is_same_v<PatchVariables<tags>,
                             Patch<PatchLayout::Flat>>);
static_assert(
    std::is_same_v<ElementMajorPatchVariables<tags>,
                   Patch<PatchLayout::ElementMajor, Kokkos::HostSpace>>);

// A unique value for every grid point, tensor component and element
KOKKOS_INLINE_FUNCTION double value(const size_t i, const size_t component,
                                    const size_t e) {
  return static_cast<double>(i + 10 * component + 100 * e);
}

// Fill the patch on the device through the patch views of the tensors
template <PatchLayout Layout>
void fill_on_device(const Patch<Layout>& patch) {
  const auto& scalar = get(get<Tags::PatchView<ScalarTag>>(patch));
  const auto& vector = get<Tags::PatchView<VectorTag>>(patch);
  const auto& vector_x = get<0>(vector);
  const auto& vector_y = get<1>(vector);
  const auto& vector_z = get<2>(vector);
  Kokkos::parallel_for(
      "fill_patch", Kokkos::RangePolicy<>(0, num_points * num_elements),
      KOKKOS_LAMBDA(const size_t k) {
        const size_t i = k % num_points;
        const size_t e = k / num_points;
        scalar(i, e) = value(i, 0, e);
        vector_x(i, e) = value(i, 1, e);
        vector_y(i, e) = value(i, 2, e);
        vector_z(i, e) = value(i, 3, e);
      });
  Kokkos::fence();
}

template <typename Space, PatchLayout Layout>
void check_values(const PatchVariablesWithLayout<tags, Space, Layout>& patch) {
  const auto host = create_host_copy(patch);
  for (size_t e = 0; e < num_elements; ++e) {
    for (size_t component = 0; component < num_components; ++component) {
      for (size_t i = 0; i < num_points; ++i) {
        CHECK(host.view()(i, component, e) == value(i, component, e));
      }
    }
  }
}

void test_layouts() {
  CHECK(get_output(PatchLayout::Flat) == "Flat");
  CHECK(get_output(PatchLayout::ElementMajor) == "ElementMajor");
  for_each_layout([](const auto layout_v) {
    constexpr PatchLayout layout = decltype(layout_v)::value;
    CAPTURE(layout);
    const Patch<layout> patch{num_points, num_elements};
    CHECK(patch.number_of_grid_points() == num_points);
    CHECK(patch.number_of_elements() == num_elements);
    static_assert(Patch<layout>::layout() == layout);
    const auto strides = patch.strides();
    CHECK(patch.view().stride(0) == 1);
    CHECK(patch.view().stride(1) == strides.component);
    CHECK(patch.view().stride(2) == strides.element);
    CHECK(patch.span_view().extent(0) == patch.span());
    if constexpr (layout == PatchLayout::ElementMajor) {
      CHECK(strides.component == num_points);
      CHECK(strides.element == num_points * num_components);
      CHECK(patch.span() == num_points * num_components * num_elements);
    } else {
      // Each component starts at a multiple of 128 bytes, after all values of
      // the previous one
      CHECK(strides.element == num_points);
      CHECK(strides.component % 16 == 0);
      CHECK(strides.component >= num_points * num_elements);
      CHECK(patch.span() == (num_components - 1) * strides.component +
                                num_points * num_elements);
    }
    fill_on_device(patch);
    check_values(patch);

    // Each component of each element is contiguous in every layout
    for (size_t e = 0; e < num_elements; ++e) {
      CAPTURE(e);
      Variables<tags> host_element{};
      copy_element_to_host(Kokkos::DefaultExecutionSpace{},
                           make_not_null(&host_element), patch, e);
      CHECK(host_element.number_of_grid_points() == num_points);
      for (size_t i = 0; i < num_points; ++i) {
        CHECK(get(get<ScalarTag>(host_element))[i] == value(i, 0, e));
        for (size_t d = 0; d < 3; ++d) {
          CHECK(get<VectorTag>(host_element).get(d)[i] == value(i, d + 1, e));
        }
      }
    }

    // A patch that refers to the data of another
    const Patch<layout> reference{patch.view().data(), num_points,
                                  num_elements};
    CHECK(reference.view().data() == patch.view().data());
    check_values(reference);
  });
  // A large flat patch whose components would be a power of two apart
  const size_t large_points = 4096;
  const auto large_strides = PatchVariables_detail::strides(
      PatchLayout::Flat, large_points, num_components, 16);
  CHECK(large_strides.component % 16 == 0);
  CHECK(large_strides.component > large_points * 16);
  CHECK((large_strides.component & (large_strides.component - 1)) != 0);
  CHECK(PatchVariables_detail::strides(PatchLayout::Flat, num_points,
                                       num_components, 0)
            .span == 0);
}

// The padding of the flat layout holds zeros, and the values are signaling
// NaNs with `SPECTRE_NAN_INIT`, with and without an execution space instance
void test_initialization() {
  const Kokkos::DefaultExecutionSpace exec{};
  for_each_layout([&exec](const auto layout_v) {
    constexpr PatchLayout layout = decltype(layout_v)::value;
    CAPTURE(layout);
    const Patch<layout> with_exec{exec, num_points, num_elements};
    const Patch<layout> without_exec{num_points, num_elements};
    exec.fence();
    const ScopedFpeState disable_fpes(false);
    for (const auto* patch : {&with_exec, &without_exec}) {
      const auto all_data = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, patch->span_view());
      const auto strides = patch->strides();
      for (size_t k = 0; k < patch->span(); ++k) {
        const size_t component = k / strides.component;
        const bool is_value =
            layout == PatchLayout::ElementMajor or
            k - component * strides.component < num_points * num_elements;
        if (not is_value) {
          CHECK(all_data(k) == 0.0);
        }
#ifdef SPECTRE_NAN_INIT
        if (is_value) {
          CHECK(std::isnan(all_data(k)));
        }
#endif  // SPECTRE_NAN_INIT
      }
    }
  });
}

// Copies between all layouts and memory spaces
void test_deep_copy() {
  const Kokkos::DefaultExecutionSpace exec{};
  for_each_layout([&exec](const auto source_layout_v) {
    for_each_layout([&exec](const auto destination_layout_v) {
      constexpr PatchLayout source_layout = decltype(source_layout_v)::value;
      constexpr PatchLayout destination_layout =
          decltype(destination_layout_v)::value;
      CAPTURE(source_layout);
      CAPTURE(destination_layout);
      const Patch<source_layout> source{num_points, num_elements};
      fill_on_device(source);
      Patch<destination_layout> device_copy{num_points, num_elements};
      deep_copy(exec, make_not_null(&device_copy), source);
      exec.fence();
      check_values(device_copy);
      Patch<destination_layout, Kokkos::HostSpace> host_copy{num_points,
                                                             num_elements};
      deep_copy(exec, make_not_null(&host_copy), source);
      exec.fence();
      check_values(host_copy);
      Patch<source_layout> back_on_device{num_points, num_elements};
      deep_copy(exec, make_not_null(&back_on_device), host_copy);
      exec.fence();
      check_values(back_on_device);
      static_assert(
          decltype(create_host_copy<destination_layout>(source))::layout() ==
          destination_layout);
    });
  });
}

// A single grid point of a patch in device memory is copied to the host
void test_extract_point_to_host() {
  for_each_layout([](const auto layout_v) {
    constexpr PatchLayout layout = decltype(layout_v)::value;
    CAPTURE(layout);
    const Patch<layout> patch{num_points, num_elements};
    fill_on_device(patch);
    const Kokkos::DefaultExecutionSpace exec{};
    for (size_t e = 0; e < num_elements; ++e) {
      for (size_t i = 0; i < num_points; ++i) {
        CAPTURE(e);
        CAPTURE(i);
        const Scalar<double> scalar = extract_point_to_host(
            exec, get<Tags::PatchView<ScalarTag>>(patch), i, e);
        CHECK(get(scalar) == value(i, 0, e));
        const tnsr::I<double, 3> vector = extract_point_to_host(
            exec, get<Tags::PatchView<VectorTag>>(patch), i, e);
        for (size_t d = 0; d < 3; ++d) {
          CHECK(vector.get(d) == value(i, d + 1, e));
        }
      }
    }
  });
}

// Host code fills the elements of an element-major host patch one at a time
void test_host_elements() {
  const ElementMajorPatchVariables<tags> host_patch{num_points, num_elements};
  for (size_t e = 0; e < num_elements; ++e) {
    Variables<tags> host_element{};
    set_data_ref_to_element(make_not_null(&host_element), host_patch, e);
    CHECK(host_element.number_of_grid_points() == num_points);
    // The element as a `Variables` of Kokkos views in host memory shares the
    // memory of the patch
    CHECK(host_patch.element(e).view().data() == host_element.data());
    for (size_t i = 0; i < num_points; ++i) {
      get(get<ScalarTag>(host_element))[i] = value(i, 0, e);
      for (size_t d = 0; d < 3; ++d) {
        get<VectorTag>(host_element).get(d)[i] = value(i, d + 1, e);
      }
    }
  }
  check_values(host_patch);
  PatchVariables<tags> device_patch{num_points, num_elements};
  const Kokkos::DefaultExecutionSpace exec{};
  deep_copy(exec, make_not_null(&device_patch), host_patch);
  exec.fence();
  check_values(device_patch);

}

// The data of a flat patch as a `Variables` whose grid points are those of all
// elements, which shares the memory of the patch
void test_variables() {
  const PatchVariables<tags> patch{num_points, num_elements};
  fill_on_device(patch);
  auto vars = patch.variables();
  CHECK(vars.number_of_grid_points() == num_points * num_elements);
  CHECK(vars.component_stride() == patch.strides().component);
  CHECK(vars.view().data() == patch.view().data());
  const Kokkos::DefaultExecutionSpace exec{};
  Variables<tags> host_vars{};
  copy_to_host(exec, make_not_null(&host_vars), vars);
  for (size_t e = 0; e < num_elements; ++e) {
    for (size_t i = 0; i < num_points; ++i) {
      CHECK(get(get<ScalarTag>(host_vars))[i + e * num_points] ==
            value(i, 0, e));
      for (size_t d = 0; d < 3; ++d) {
        CHECK(get<VectorTag>(host_vars).get(d)[i + e * num_points] ==
              value(i, d + 1, e));
      }
    }
  }
  // Written through the `Variables`, read through the patch
  const auto& scalar = get(get<Tags::MirrorView<ScalarTag>>(vars));
  Kokkos::parallel_for(
      "negate_scalar",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
          exec, 0, num_points * num_elements),
      KOKKOS_LAMBDA(const size_t k) { scalar(k) = -scalar(k); });
  exec.fence();
  const auto host = create_host_copy(patch);
  for (size_t e = 0; e < num_elements; ++e) {
    for (size_t i = 0; i < num_points; ++i) {
      CHECK(host.view()(i, 0, e) == -value(i, 0, e));
      CHECK(host.view()(i, 1, e) == value(i, 1, e));
    }
  }
  CHECK(PatchVariables<tags>{}.variables().number_of_grid_points() == 0);
}

// Serialization copies the data through the host into new memory
void test_serialization() {
  for_each_layout([](const auto layout_v) {
    constexpr PatchLayout layout = decltype(layout_v)::value;
    CAPTURE(layout);
    const Patch<layout> patch{num_points, num_elements};
    fill_on_device(patch);
    const auto deserialized = serialize_and_deserialize(patch);
    CHECK(deserialized.number_of_grid_points() == num_points);
    CHECK(deserialized.number_of_elements() == num_elements);
    CHECK(deserialized.view().data() != patch.view().data());
    check_values(deserialized);
    // The views of the tensors refer to the new memory
    CHECK(get(get<Tags::PatchView<ScalarTag>>(deserialized)).data() ==
          deserialized.view().data());
  });
  const auto empty = serialize_and_deserialize(PatchVariables<tags>{});
  CHECK(empty.number_of_elements() == 0);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.DataStructures.PatchVariables",
                  "[DataStructures][Unit][Kokkos]") {
  test_layouts();
  test_initialization();
  test_deep_copy();
  test_extract_point_to_host();
  test_host_elements();
  test_variables();
  test_serialization();
}
