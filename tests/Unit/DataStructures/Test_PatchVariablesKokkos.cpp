// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <tuple>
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
static_assert(std::is_same_v<PatchVariables<tags>, Patch<PatchLayout::Flat>>);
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
      "fill_patch",
      Kokkos::RangePolicy<>(0, num_points * patch.number_of_elements()),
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
    CHECK(reference.is_block());
    check_values(reference);
  });
  CHECK(PatchVariables<tags>{}.is_block());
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
      static_assert(decltype(create_host_copy<destination_layout>(
                        source))::layout() == destination_layout);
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

// The first grid point of the element `e` of a flat patch
double* element_data(const PatchVariables<tags>& patch, const size_t e) {
  return Kokkos::subview(patch.view(), Kokkos::ALL(), Kokkos::ALL(), e).data();
}

// Flat patches that refer to segments of a larger flat allocation: the
// elements [0, num_elements) and [num_elements, total_elements) of a patch
// of total_elements elements
void test_segments() {
  constexpr size_t total_elements = 7;
  constexpr size_t second_elements = total_elements - num_elements;
  const Kokkos::DefaultExecutionSpace exec{};
  const PatchVariables<tags> whole{num_points, total_elements};
  fill_on_device(whole);
  const size_t component_stride = whole.strides().component;
  const PatchVariables<tags> first{whole.view().data(), num_points,
                                   num_elements, component_stride};
  const PatchVariables<tags> second{element_data(whole, num_elements),
                                    num_points, second_elements,
                                    component_stride};
  // The whole allocation as a segment is a block
  CHECK(PatchVariables<tags>{whole.view().data(), num_points, total_elements,
                             component_stride}
            .is_block());
  CHECK(whole.is_block());
  CHECK_FALSE(first.is_block());
  CHECK_FALSE(second.is_block());
  for (const auto& [segment, offset, elements] :
       {std::tuple{&first, size_t{0}, num_elements},
        std::tuple{&second, num_elements, second_elements}}) {
    CAPTURE(offset);
    CHECK(segment->number_of_grid_points() == num_points);
    CHECK(segment->number_of_elements() == elements);
    const auto strides = segment->strides();
    CHECK(strides.component == component_stride);
    CHECK(strides.element == num_points);
    CHECK(strides.span ==
          (num_components - 1) * component_stride + num_points * elements);
    CHECK(segment->view().data() == element_data(whole, offset));
    CHECK(get(get<Tags::PatchView<ScalarTag>>(*segment)).data() ==
          segment->view().data());
    CHECK(get<Tags::PatchView<VectorTag>>(*segment).get(1).data() ==
          Kokkos::subview(segment->view(), Kokkos::ALL(), 2, Kokkos::ALL())
              .data());
    CHECK(get<Tags::PatchView<VectorTag>>(*segment).get(1).stride(1) ==
          num_points);
    // The segment sees the values of its elements of the whole allocation,
    // through its views, a host copy, a `Variables` and serialization
    const auto host = create_host_copy(*segment);
    CHECK(host.is_block());
    const auto deserialized = serialize_and_deserialize(*segment);
    CHECK(deserialized.is_block());
    CHECK(deserialized.number_of_elements() == elements);
    const auto deserialized_host = create_host_copy(deserialized);
    auto vars = segment->variables();
    CHECK(vars.number_of_grid_points() == num_points * elements);
    CHECK(vars.component_stride() == component_stride);
    Variables<tags> host_vars{};
    copy_to_host(make_not_null(&host_vars), vars);
    for (size_t e = 0; e < elements; ++e) {
      for (size_t component = 0; component < num_components; ++component) {
        for (size_t i = 0; i < num_points; ++i) {
          const double expected = value(i, component, e + offset);
          CHECK(host.view()(i, component, e) == expected);
          CHECK(deserialized_host.view()(i, component, e) == expected);
          const size_t k = i + e * num_points;
          CHECK((component == 0 ? get(get<ScalarTag>(host_vars))[k]
                                : get<VectorTag>(host_vars).get(
                                      component - 1)[k]) == expected);
        }
      }
    }
  }

  // Written through a segment (a `Variables` of it, and a copy from the
  // host into it), read through the whole allocation
  const auto& first_scalar =
      get(get<Tags::MirrorView<ScalarTag>>(first.variables()));
  Kokkos::parallel_for(
      "negate_first_scalar",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
          exec, 0, num_points * num_elements),
      KOKKOS_LAMBDA(const size_t k) { first_scalar(k) = -first_scalar(k); });
  const ElementMajorPatchVariables<tags> host_second{num_points,
                                                     second_elements};
  for (size_t e = 0; e < second_elements; ++e) {
    for (size_t component = 0; component < num_components; ++component) {
      for (size_t i = 0; i < num_points; ++i) {
        host_second.view()(i, component, e) =
            2.0 * value(i, component, e + num_elements);
      }
    }
  }
  {
    auto second_copy = second;
    deep_copy(exec, make_not_null(&second_copy), host_second);
  }
  exec.fence();
  const auto host_whole = create_host_copy(whole);
  for (size_t e = 0; e < total_elements; ++e) {
    for (size_t component = 0; component < num_components; ++component) {
      for (size_t i = 0; i < num_points; ++i) {
        const double original = value(i, component, e);
        CHECK(host_whole.view()(i, component, e) ==
              (e < num_elements ? (component == 0 ? -original : original)
                                : 2.0 * original));
      }
    }
  }

  // Copies between segments of different allocations on the device, and from
  // a segment into a block
  const PatchVariables<tags> other_whole{num_points, total_elements + 4};
  const PatchVariables<tags> other_segment{element_data(other_whole, 2),
                                           num_points, num_elements,
                                           other_whole.strides().component};
  CHECK(other_segment.strides().component != component_stride);
  {
    auto destination = other_segment;
    deep_copy(exec, make_not_null(&destination), first);
  }
  PatchVariables<tags> block{num_points, num_elements};
  deep_copy(exec, make_not_null(&block), other_segment);
  exec.fence();
  const auto host_other = create_host_copy(other_segment);
  const auto host_block = create_host_copy(block);
  for (size_t e = 0; e < num_elements; ++e) {
    for (size_t component = 0; component < num_components; ++component) {
      for (size_t i = 0; i < num_points; ++i) {
        const double expected =
            (component == 0 ? -1.0 : 1.0) * value(i, component, e);
        CHECK(host_other.view()(i, component, e) == expected);
        CHECK(host_block.view()(i, component, e) == expected);
      }
    }
  }

#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(
      (PatchVariables<tags>{whole.view().data(), num_points, num_elements,
                            num_points * num_elements - 1}),
      Catch::Matchers::ContainsSubstring("must be at least that many values"));
  // The span of a segment holds data of other segments
  CHECK_THROWS_WITH(first.span_view(),
                    Catch::Matchers::ContainsSubstring(
                        "holds data of other patches (component stride"));
  CHECK_THROWS_WITH(second.span_view(),
                    Catch::Matchers::ContainsSubstring(
                        "holds data of other patches (component stride"));
#endif  // SPECTRE_DEBUG
}

// A patch can refer to any strided part of another, e.g. the first points of
// some of its elements (as faces padded to more points)
void test_strided_view() {
  constexpr size_t total_elements = 4;
  constexpr size_t points = 3;
  const PatchVariables<tags> whole{num_points, total_elements};
  fill_on_device(whole);
  const PatchVariables<tags> part{
      Kokkos::subview(whole.view(), std::pair{size_t{0}, points}, Kokkos::ALL(),
                      std::pair{size_t{1}, total_elements})};
  CHECK(part.number_of_grid_points() == points);
  CHECK(part.number_of_elements() == total_elements - 1);
  CHECK_FALSE(part.is_block());
  CHECK(part.strides().component == whole.strides().component);
  CHECK(part.strides().element == num_points);
  CHECK(get<Tags::PatchView<VectorTag>>(part).get(1).data() ==
        Kokkos::subview(part.view(), Kokkos::ALL(), 2, Kokkos::ALL()).data());
  const auto host_whole =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, whole.view());
  const auto host_part =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, part.view());
  for (size_t e = 0; e + 1 < total_elements; ++e) {
    for (size_t c = 0; c < num_components; ++c) {
      for (size_t i = 0; i < points; ++i) {
        CHECK(host_part(i, c, e) == host_whole(i, c, e + 1));
      }
    }
  }
#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(part.span_view(), Catch::Matchers::ContainsSubstring(
                                          "holds data of other patches"));
#endif  // SPECTRE_DEBUG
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
  test_segments();
  test_strided_view();
  test_serialization();
}
