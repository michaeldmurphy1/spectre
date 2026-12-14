\cond NEVER
Distributed under the MIT License.
See LICENSE.txt for details.
\endcond

# GPU support {#gpu_support}

\tableofcontents

# Overview

\warning GPU support is experimental and this page will be updated as the
implementation matures.

SpECTRE supports GPU acceleration through the [Kokkos](https://github.com/kokkos/kokkos)
library.

## Build configuration

To enable GPU support, set the CMake option `-D SPECTRE_KOKKOS=ON` when
configuring the build. Either point CMake to a Kokkos installation with
`-D Kokkos_ROOT=path/to/kokkos` or set `-D SPECTRE_FETCH_MISSING_DEPS=ON` to
fetch Kokkos automatically and build it as part of SpECTRE. You also have to
select a parallelization backend for Kokkos and possibly more configuration
options like the GPU architecture to build for. Read the
[Kokkos documentation](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html)
for details on how to configure Kokkos. Here's an example for fetching Kokkos
automatically and building it as part of SpECTRE with the CUDA backend:

```sh
cmake -D SPECTRE_KOKKOS=ON \
      -D SPECTRE_FETCH_MISSING_DEPS=ON \
      -D Kokkos_ENABLE_CUDA=ON \
      -D USE_XSIMD=OFF \
      ...
```

Here's an example for using an existing Kokkos installation:

```sh
cmake -D SPECTRE_KOKKOS=ON \
      -D Kokkos_ROOT=path/to/kokkos/build \
      -D CMAKE_CXX_COMPILER=path/to/kokkos/bin/nvcc_wrapper \
      -D USE_XSIMD=OFF \
      ...
```

GPU backends need `-D USE_XSIMD=OFF`, since device code calls the scalar
`simd` functions and xsimd doesn't compile with nvcc.

When building Kokkos separately with the CUDA backend, you have to set the
following configuration options:

- `Kokkos_ENABLE_CUDA_CONSTEXPR=ON`
- `Kokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE`

# Writing code for devices

- Annotate functions that should be callable on the device with
  `KOKKOS_FUNCTION` from `Utilities/Kokkos/KokkosMacros.hpp`. The annotation
  does nothing in builds without Kokkos, so no other changes are needed. This
  header only includes the Kokkos macros, so it can be included anywhere.
  Annotate all overloads of a function that can run on the device, e.g. both
  the `gsl::not_null` and the return-by-value overload, so callers don't have
  to check which ones work on the device. The annotation documents that the
  function can be called in Kokkos kernels, so don't repeat this in its
  documentation.
- Put code that uses Kokkos types, such as `Kokkos::View` or
  `Kokkos::parallel_for`, in a separate file named after its host counterpart
  with a `Kokkos` suffix, e.g. `VariablesKokkos.hpp`, and include
  `Utilities/Kokkos/KokkosCore.hpp` there. Wrap everything after the
  includes in `#ifdef SPECTRE_KOKKOS`, which is defined when building with
  Kokkos. Add Kokkos-only tests to the build only `if(SPECTRE_KOKKOS)`. Avoid
  `#ifdef SPECTRE_KOKKOS` branches within files shared with host code (except
  for the includes of `.tpp` files, see
  \ref gpu_kernel_definitions "Definitions that kernels call").
- Specify the layout of multi-dimensional views explicitly, e.g.
  `Kokkos::View<double**, Kokkos::LayoutLeft>`. The default layout differs
  between backends, so code that relies on it can work on a GPU but fail on the
  host, or vice versa.
- Don't call `Kokkos::fence()` after launching kernels. Kernels launched on the
  same execution space instance run in order, and copies to the host such as
  `copy_to_host` or `Kokkos::deep_copy` wait for earlier kernels to finish.
  Fence only before host code reads memory written by a kernel without such a
  copy (e.g. a host-accessible view), before measuring time, or to synchronize
  several execution space instances. In the latter case fence only the instance
  that needs it, e.g. `exec.fence()`.
- Test device code by comparing against its host counterpart. The tests run on
  the host backend in CI, which has no GPUs. Name the test files with a
  `Kokkos` suffix as well, e.g. `Test_VariablesKokkos.cpp`. Tag every test case
  that runs Kokkos code with `[Kokkos]`, so `ctest -L kokkos` runs all of them,
  e.g. on a machine with a GPU. This includes test cases in other files that
  also run some of their checks in a Kokkos kernel, e.g. in `Test_Trace.cpp`.
  The `kokkos-tests` target builds these tests, and they run on a GPU on CI (see
  `.cscs-ci/DeviceTests.yml`).
- Share code between host and device by default: make the host function
  device-callable (e.g. templated on `DataType` with a `TempBuffer` for its
  temporaries) instead of writing a device copy. The exception is the few
  *hot kernels* where profiles show the run spends its time, e.g. the time
  derivative of a system. Those may get a separate implementation written for
  the device, e.g. split into several kernels or with temporaries recomputed
  instead of stored, if profiles show the shared version is far from what the
  hardware can do. Such a rewrite needs a unit test comparing it with the host
  implementation on random data, so that the two can't drift apart.
- Tensor expressions (`tenex::evaluate` and `tenex::update`) of
  device-capable data types such as `double` work in device code, with every
  multi-index computed at compile time, so the generated code only contains the
  arithmetic. In kernels over batches of tensors (e.g. `Tags::PatchView`), use
  `tenex::at_point(batch, i, e)`, which reads components where the expression
  uses them, and evaluate into an `at_point` of the result, which stores each
  component as soon as it is computed (see `tenex::AtPoint`). For large
  expressions this matches hand-written kernels; evaluating into a local
  `Tensor` and storing it at the end keeps all inputs live and spills
  registers.
- `ASSERT` and `ERROR` work in device code. On the device the message is
  streamed into a `DeviceMessage` (`Utilities/ErrorHandling/DeviceMessage.hpp`)
  and passed to `Kokkos::abort`. Only the first failing GPU thread prints its
  message. `DeviceMessage` supports strings, characters, integers,
  floating-point numbers, enums and `std::array`s of these, and prints values of
  other types as `<?>`.

## Templates and host-only types

nvcc compiles every instantiation of a `KOKKOS_FUNCTION` template for the
device, also instantiations for types that only work on the host, such as
`DataVector`, which are only ever called on the host. It warns when these call
host functions ("calling a `__host__` function from a `__host__ __device__`
function"). Silencing the warning with `SPECTRE_KOKKOS_DISABLE_EXEC_CHECK` also
silences it for device code that calls a host-only instantiation by mistake.
The type trait `tt::is_device_capable`
(`Utilities/TypeTraits/IsDeviceCapable.hpp`) tells which types can be used on
the device: by default the trivially copyable, non-polymorphic types such as
`double` and `Tensor`s of `double`s, but not `DataVector` or
`Tensor<DataVector>`.

Make `KOKKOS_FUNCTION` templates that can be instantiated for host-only types
device-callable in one of these ways, in order of preference:

1. Define the template in a `.cpp` file (or in a `.tpp` file that it includes,
   if kernels call it, see below) and explicitly instantiate it, listing
   the device types in `SPECTRE_DEVICE_AND_HOST_TYPES`. The device pass then
   only compiles the device-capable instantiations, and nvcc checks them fully.
   \code
   // .hpp
   template <typename DataType>
   KOKKOS_FUNCTION void f(gsl::not_null<Scalar<DataType>*> result,
                          const Scalar<DataType>& x);
   // .cpp
   GENERATE_INSTANTIATIONS(INSTANTIATE, SPECTRE_DEVICE_AND_HOST_TYPES(
                                            (double), (double, DataVector)))
   \endcode
2. If the template must be defined in a header (e.g. because it takes a
   callable or is used with many types), mark it
   `SPECTRE_KOKKOS_DISABLE_EXEC_CHECK` and call `ASSERT_DEVICE_CAPABLE` at the
   start of its body with the template parameters that can be host-only,
   including the types of callables.
   \code
   SPECTRE_KOKKOS_DISABLE_EXEC_CHECK
   template <typename DataType>
   KOKKOS_FUNCTION Scalar<DataType> f(const Scalar<DataType>& x) {
     ASSERT_DEVICE_CAPABLE(DataType);
     ...
   }
   \endcode
   On the device the assert aborts with the function signature if any of the
   types isn't device-capable, so device code that calls a host-only
   instantiation by mistake fails loudly at runtime. This can't be a
   compile-time check, because nvcc also compiles the host-only instantiations
   for the device. On the host and for device-capable types it costs nothing.
   For a callable, such as a lambda, it only checks the captures (e.g. that a
   lambda doesn't capture a `DataVector`), not whether the callable can be
   called on the device.

Don't disable the exec check of header templates that are only instantiated for
device-capable types, so nvcc keeps checking their bodies. nvcc doesn't check
the body of a function with a disabled exec check for any type, including the
device-capable ones. Define `SPECTRE_KOKKOS_ENABLE_ALL_EXEC_CHECKS` (e.g.
`-D CMAKE_CXX_FLAGS=-DSPECTRE_KOKKOS_ENABLE_ALL_EXEC_CHECKS`) to turn the
disabled checks back on; searching the warnings for the device-capable
instantiations (e.g. `DataType=double`) shows real bugs.

The `device_exec_check_assert` check in `tools/FileTestDefs.sh`, which runs in
CI, rejects functions with a disabled exec check that don't call
`ASSERT_DEVICE_CAPABLE` at the start of their body.

## Definitions that kernels call {#gpu_kernel_definitions}

SpECTRE compiles device code as relocatable device code (separate
compilation). A kernel can then only inline the device functions whose
definitions it sees; a call to a function defined in another `.cpp` file is a
real call, which passes its tensors through the stack in local memory and
can't be optimized together with the kernel. In kernels this is slow, so:

- Define device-callable functions that kernels call in a `.tpp` file next to
  the `.hpp`, e.g. `Lapse.tpp`. The `.cpp` file includes the `.tpp` and keeps
  the explicit instantiations (see above), and the Kokkos files with the
  kernels include it too. Headers don't include `.tpp` files.
- A `.tpp` file that calls functions defined in other `.tpp` files includes
  those only `#ifdef SPECTRE_KOKKOS` (and their `.hpp` files always), e.g.
  `ValenciaDivClean/Sources.tpp`. Kernels then inline the whole chain, and
  builds without Kokkos call the explicit instantiations as before.
- A file that includes a `.tpp` and also calls the `DataVector` overloads makes
  nvcc compile those for the device too, which floods the build with warnings
  about calling host functions. Keep such host calls in another file, as
  `Test_ObservablesKokkos.cpp` does with `ObservablesHostValues.cpp`.

Builds without Kokkos compile the same code as before: the definitions only
move from the `.cpp` file to a `.tpp` file that the same `.cpp` file includes.
(With the nested `.tpp` files of `Fluxes.cpp`, `Sources.cpp`,
`ConservativeFromPrimitive.cpp`, `StressEnergy.cpp` and `Constraints.cpp`
included unconditionally, these took 3 s longer in total to compile in a Debug
clang build, out of 34 s.)

Kokkos builds pay for the inlining in the files with the kernels, and almost
all of it is `ptxas` compiling very large kernels, whose time grows faster than
their size. nvcc's `--time <file>` measures the time of each compilation phase
and `--fdevice-time-trace <file>` that of each kernel (open it in
`chrome://tracing` or Perfetto); give them through `NVCC_APPEND_FLAGS` (see
below). For example, `DeviceObservablesKokkos.cpp` of the patch executable
compiled in 186 s with the `.tpp` files of all its compute tags and in 75 s
without them (Release, sm_80, x86, Dec 2026; 471 s and 90 s on Vista, sm_90).
The host compiler and nvcc's front end took the same time in both. `ptxas`
took 105 s instead of 5 s, and 100 s of that were the kernels of three compute
tags: the GH F constraint (51 s), two-index constraint (40 s) and constraint
energy (9 s). The other ~30 kernels took less than 0.5 s together. Editing a
`.tpp` file recompiles the files that include it, so such a file costs its
whole compile time whenever any of its `.tpp` files changes. So:

- Keep large sets of kernels in their own file, which compiles in parallel
  with the rest, as `DeviceObservablesKokkos.cpp` does.
- Inline small or hot functions, and call large and rarely run ones. To call a
  function of a `.tpp` file that the file includes for other functions,
  declare its explicit instantiation `extern template`.
  `DeviceObservablesKokkos.cpp` does this for the three constraints above,
  which brings it down to 75 s. Their observations are slower than inlined
  (by how much wasn't measured; see the calls into other files below), so
  remove the declarations if they are observed often.

The alternative, device link-time optimization (nvcc `-dlto`), inlines across
files at link time. It was measured on the 512-element TOV star in a single FD
patch on a GH200 (Vista, Nov 2026, `EvolveGhValenciaDivCleanPatches`), and
the `.tpp` files were kept:

| Time per call (µs) | `.tpp` | call into another file | `-dlto` |
| :----------------- | -----: | ---------------------: | ------: |
| Gauge constraint   | 133    | 434                    | 122     |
| Three-index constraint | 143 | 418                   | 147     |
| Inverse spacetime metric | 31 | 63                   | 32      |
| Lapse              | 12     | 38                     | 12      |

- Calls into other files cost 2–3× per kernel. Before the `.tpp` files, the
  HLL face kernel called hydro helpers defined in `.cpp` files: it used 648 B
  of stack and took 3.4 ms per side, and 1.5 ms with no stack after moving
  them into `.tpp` files (32.5 to 27.5 ms per time substep).
- `-dlto` is as fast as the `.tpp` files, but not faster: the time substep is
  27.5 ms with both. It also inlines the remaining calls into other files
  (e.g. `FixConservatives::AtGridPoint::apply`, 323 to 105 µs), but compiles
  some kernels worse (the GH `MetricKernel`, 969 to 1317 µs).
- `-dlto` compiles all device code of the executable at the link: about
  1000 s instead of 84 s for every link of the patch executable, with up to
  44 GB of memory. (The 1000 s weren't measured alone: a build that also
  recompiled the executable's main file took 2159 s, of which compiling that
  file took 1147 s.) nvcc_wrapper doesn't pass `-dlto` on, so it has to be
  given to nvcc through `NVCC_APPEND_FLAGS`.

So `-dlto` doesn't save the work of inlining, it moves it: from the files with
kernels, which compile in parallel and only when they or their `.tpp` files
change, to the link, which runs alone after every change to any file of the
executable. It also inlines everything, while with `.tpp` files each file
chooses what to inline (see `extern template` above). That is why SpECTRE uses
`.tpp` files.

`-dlto` is still useful to find calls into other files: compare the registers
and stack of the kernels (`cuobjdump -res-usage`) of a `-dlto` build with a
normal one. Kernels whose stack shrinks call functions in other files. For the
observables of patches, calling the functions of the compute tags without
inlining them cost the same as calls into other files (433 vs. 434 µs for the
gauge constraint, Nov 2026).

## Errors in device code

Device code can't throw exceptions. `ERROR` and `ASSERT` work on the device
(see above), but they abort the whole program and can only print the values
that `DeviceMessage` supports. So return expected failures, such as a root find
that doesn't converge, as values instead, e.g. `RootFinder::toms748` returns an
`Expected` that holds the error. Pointwise functions that can fail return a
`PointwiseStatus`, which `apply_pointwise_on_device` reduces to the number of
failures and the grid point and element of the first one. The host then errors
with the inputs at that grid point, which only needs that one grid point to be
copied back, so it also works when the data stays on the device.

## The C++ standard library in device code

\warning Don't call standard library algorithms in device code, i.e. in
`KOKKOS_FUNCTION`s and Kokkos kernels. This includes `<algorithm>`,
`<numeric>`, `std::ranges` and `std::views`, the comparison operators of
`std::array` (`==`, `<`, ...), and `std::complex`.

CUDA doesn't support the host standard library (libstdc++) in device code.
SpECTRE compiles device code with `--expt-relaxed-constexpr`, which lets device
code call `constexpr` host functions, so many standard library functions compile
for the device anyway. Some of them then give wrong results without any error
or warning. In tests on an NVIDIA GH200, for example:

- `std::array`'s `operator==`, `std::equal`, `std::copy` and `std::complex`
  wrote no results at all: their kernels contained no instructions to write the
  results.
- `std::sort` (for some inputs), `std::rotate`, `std::upper_bound` and
  `std::lcm` gave wrong values.
- The `std::ranges` algorithms didn't compile for the device.

One reason is that libstdc++ uses GCC builtins that CUDA doesn't support in
device code, such as `__builtin_memmove`, `__builtin_memcmp` and
`__builtin_mul_overflow`. Called directly in device code they are a compile
error, but inside standard library functions they are compiled without an error
and give wrong device code. Whether a function is affected depends on how
libstdc++ implements it, so a function that works in a test isn't guaranteed to
work for other types, inputs or compiler versions.

These parts of the standard library gave correct results in device code in
those tests and can be used:

- `<cmath>` functions on `float` and `double`, which CUDA implements for the
  device. Their results can differ from the host in the last bits, and
  floating-point errors such as `std::sqrt(-1.0)` aren't trapped on the device.
- `std::numeric_limits`
- `std::array` element access (with `gsl::at`), iterators and range-based for
  loops
- `std::min`, `std::max`, `std::clamp` and `std::swap`
- `std::pair`, `std::tuple`, `std::optional` and `std::span` (without
  algorithms)

Type traits, `std::move` and `std::forward` can be used too, since they don't
generate any code of their own.

Instead of standard library algorithms, use the `alg` functions from
`Utilities/Algorithm.hpp`. For containers with contiguous iterators, such as
`std::array`, they are implemented as plain loops and can
be called in device code (except `alg::sample` and `alg::sort`). For other
containers they can only be called on the host. `alg::sort` aborts on
the device; sort short lists with `alg::bubble_sort` instead, which takes
\f$O(N^2)\f$ operations. For algorithms over data on the device, such as
reductions over all grid points, use Kokkos (e.g. `Kokkos::parallel_reduce`)
instead.

The `alg` functions use the elements' operators, so the rules above apply to
them too: e.g. `alg::equal` or `alg::max_element` on a container of
`std::array`s use `std::array`'s `==` or `<`. Pass a function object that
compares element by element instead.

A possible alternative is CUDA's own standard library,
[libcu++](https://nvidia.github.io/cccl/unstable/libcudacxx/index.html)
(`cuda::std`), which is written for device code. In the same tests on an NVIDIA
GH200, `cuda::std` versions of the functions above gave correct
results. However, libcu++ is only available with CUDA, not with the other Kokkos
GPU backends (HIP and SYCL), and its version shipped with CUDA 13 doesn't
provide `cuda::std::sort`. SpECTRE does not currently use it.

## Enforcement and testing

- The `device_std_algorithms` check in `tools/FileTestDefs.sh`, which runs in
  CI, rejects calls to standard library algorithms in files under `src/` that
  contain device code. Mark host-only code in such files with
  `// NOLINT(spectre-device-std)`. The check is textual, so it can't find
  standard library calls in functions that device code calls in other files,
  or uses of `std::array`'s comparison operators.
- nvcc warns about calls to host functions from device code ("calling a
  `__host__` function from a `__host__ __device__` function"). Treat these
  warnings as errors in the code you write. Calls to `constexpr` functions,
  including most of the standard library, don't give this warning.
- Code that compiles for the device can still give wrong results on the
  device. Every function that can be called in device code needs a test that
  calls it in a Kokkos kernel, e.g. with `TestHelpers::check_on_device`, and
  these tests must be run on a GPU before code is merged. CI doesn't run tests
  on GPUs.

# Evolving elements on the device: patches

\warning Patches are experimental and support only a subset of what the host
evolution supports (see the end of this section).

Executables can evolve their elements on the device in *patches*. An
executable with patches evolves *all* of its elements in patches and has no
`DgElementArray`: the FD elements of DG-FD hybrid methods in *FD patches*, and
the DG elements in *DG patches*. Elements that patches can't evolve (e.g.
elements that may switch between DG and FD, or with boundary conditions that
DG patches don't support) are an error at setup, not a fallback to the host.
A patch holds elements with the same method and DG mesh, possibly in several
blocks: all of them by default, or a piece of them if they are split with the
option `Patches.MaxElementsPerPatch`, e.g. to spread them over several GPUs.
The patches are the members of the array component
`evolution::patches::PatchElementArray`, distributed over the processes (one
per GPU) first and over the processing elements of each process second (see
`evolution::patches::patch_procs`). Which elements are in which patch is
stored in an `evolution::patches::PatchTable` in the global cache. Executables
with patches provide the `patch_table_tag` and the `patch_component` (e.g.
`EvolveValenciaDivCleanFdPatches`).

## Layers

The code is in three layers, so that FD and DG patches of any system share
what they can:

- **Generic** (`src/Evolution/Patches`, `evolution::patches`): the parallel
  component, the `PatchTable`, the elements of a patch and their maps
  (`evolution::patches::PatchElements`), the actions (notifying neighbor
  patches of the boundary data, taking steps, the self start, events and
  observations, slab size changes), the outboxes of the boundary data in
  device memory and their copies between processes, and the batched state
  tags.
  These don't depend on the
  method or the system.
- **Method** (FD: `src/Evolution/DgSubcell/FdPatch`,
  `evolution::dg::subcell::fd_patch`): the elements of a patch with what FD
  needs (`evolution::dg::subcell::fd_patch::FdPatchElements`, derived from
  `evolution::patches::PatchElements`), which elements are FD
  (`evolution::dg::subcell::patches::patch_table`), ghost zones, the FD
  geometry, the packaged data
  from DG neighbors, the element DataBox for events
  (`evolution::dg::subcell::fd_patch::make_element_box`), the check of the
  options (`evolution::dg::subcell::patches::check_options`), and
  `evolution::dg::subcell::fd_patch::PatchBase`, from which the patches of
  the systems derive and which provides the members of a patch that don't
  depend on the system.
- **System and method** (e.g. `grmhd::ValenciaDivClean::fd_patch::Patch` and
  `grmhd::GhValenciaDivClean::fd_patch::Patch`): the batched physics, using
  the method layer. Systems that share physics share its batched code too,
  e.g. the fixing and primitive recovery of the GRMHD variables
  (`grmhd::ValenciaDivClean::patches::FixingAndRecovery`).

The generic actions call the system patch (`PatchTag` holds it) through these
members: `state_tags`, `patch_elements()` (with `element_ids()`),
`prepare_send()`, `received_all()`, `receive()`, `compute_time_derivative()`
and `update_variables()` (a substep, with dense output in between),
`check_last_step()`, the self-start `save_initial_values()`,
`restore_initial_values()` and `discard_initial_values()`, and for events
`ElementVariables`, `element_variables()`,
`element_variables_without_values()`, `prepare_element_boxes()` and
`make_element_box()`, and for dense events `dense_output()` and
`dense_element_variables()`.

## Batching

The data of a patch stays on the device and is *batched*: each quantity of all
elements of the patch is one allocation (see `PatchVariables`), laid out element
by element (`PatchLayout::ElementMajor`). Kernels index the data by grid point,
tensor component and element, so they don't depend on the layout. Only host
code that works on one element at a time through a `Variables` that refers to
the element's data, e.g. the DataBoxes of the elements for events, needs the
data of each element contiguous; it reads or writes host buffers with the
`PatchLayout::ElementMajor` layout, which `deep_copy` reorders on the device if
needed. The environment variable `SPECTRE_PATCH_LAYOUT=Flat` lays out the
device data like a `Variables` whose grid points are those of all elements,
e.g. to compare the performance of the layouts. Every operation on the
elements is one kernel over the whole batch, e.g. `apply_pointwise_on_device`,
instead of one kernel per element. Ghost zones between the elements of a patch are filled on the device
without leaving it. Patches exchange the data of the faces between their
elements in device memory too: each patch writes it into *outboxes*
(`evolution::patches::DeviceOutbox`), two buffers that it alternates between
substeps and publishes in the process, and after waiting for the device sends
its neighbor patches in the process only a notice with the buffer to read
(`evolution::patches::Tags::DeviceDataInbox`). Patches in other processes get
one message with the data of all faces they read instead
(`evolution::patches::RemoteOutboxes`), which they copy into device memory and
read as the outboxes of the patches of their process
(`evolution::patches::device_outbox`). The option
`Patches.TreatAllPatchesAsRemote` sends these messages between all patches,
which tests the exchange between processes in one process. DG patches exchange
their faces with each other this way
(`evolution::dg::dg_patch::DeviceFaceExchange`) and with FD patches (the ghost
cells of the FD elements, and the ghost variables
and packaged data of the DG elements, see
`grmhd::GhValenciaDivClean::dg_patch::FdNeighborFaces`), as well as across
non-conforming interfaces, e.g. between cubes and filled cylinders (the data
interpolated to the points of the neighbors' faces, see
`evolution::dg::dg_patch::DeviceNonconformingFaces`), and with h-refined and
projected mortars (each side's data on each mortar). FD patches exchange the
ghost data of their faces with each other through their outboxes too. There
are no Charm++ messages for each face.

To the rest of the executable, the elements of a patch look like the elements
of a `DgElementArray`: observations and reductions identify each element by
its `ElementId`.

## State in the DataBox, operations in the patch

The patch component follows one guiding principle: *the DataBox holds the
state, and the patch object holds the operations*.

- **State** is what generic code reasons about, e.g. the `TimeStepId`, the
  step size and the time stepper history. It goes into the DataBox of the patch
  as tags, so that generic actions that only read or update such state work
  unchanged for patches. For example, the time stepper history of all elements
  of a patch is a `::Tags::DeviceHistoryEvolvedVariables`, so
  `SelfStart::Actions::CheckForOrderIncrease` and `Actions::ChangeSlabSize`
  (which checks whether the step size can change) run on patches as on DG
  elements, and so does `AdvanceTime`. The variables of the elements, e.g.
  the evolved, primitive and background spacetime variables, are state too:
  they are batches in the DataBox
  (`evolution::patches::Tags::Batched`), listed in the patch
  class's `state_tags`, so that checkpoints hold them. The patch object itself
  serializes nothing; after a restart from a checkpoint it is rebuilt from the
  options (e.g. `grmhd::ValenciaDivClean::fd_patch::Actions::RebuildPatch`).
- **Operations** are the batched kernels: the time derivative, reconstruction,
  primitive recovery, variable fixing, stepping and the ghost-zone exchange.
  They are member functions of the system-specific patch class (e.g.
  `grmhd::ValenciaDivClean::fd_patch::Patch`), which also holds the device
  data they need, e.g. the geometry and the ghost-zone transfers, and scratch
  space. The parts that don't depend on the system, i.e. the elements, their
  geometry and the exchange of boundary data, are in the method layer's
  `evolution::dg::subcell::fd_patch::FdPatchElements` that the patch holds. The
  actions of the patch component pass the patch the state from the DataBox:
  operations that change the state get pointers to all of it, the others
  references.

Operations that *change* the state of the elements, such as taking a step,
can't reuse the per-element DG actions, which work on one element's
`Variables` on the host. They have batched versions in the patch, with thin
actions (`SendBoundaryData`, `ReceiveBoundaryData`, `ComputeTimeDerivative`,
`UpdateVariables`). A substep is split into the time derivative and the update
so that dense output can go in between, as on the host.

Operations that only *depend on* the state, such as observations and step
choosers, run through their own generic code instead. At an observation (or a
slab size change), each element of the patch gets a DataBox on the host
(`Patch::make_element_box`, for FD elements
`evolution::dg::subcell::fd_patch::make_element_box`) with what the DataBox
of an FD element of the `DgElementArray` holds for events: the element, its
meshes and maps, the time and step, host copies of its variables, and the same
compute and reference items for coordinates, Jacobians, step choosers and the
global cache. The events (e.g. `dg::Events::ObserveFields`,
`Events::ObserveNorms`, `Events::ObserveTimeStep`) and the step choosers then
run on it as on any element, including derived quantities computed by compute
tags. This costs a copy of the variables from the device and the construction of
a DataBox per element at each observation, so it suits operations that run
occasionally rather than every step. The copy goes to pinned host memory that
the patch allocates at the first observation that reads the variables (see
`evolution::patches::HostCopy`), so patches whose events don't read them don't
hold that memory.

The geometry is the expensive part of these DataBoxes, so the patch computes it
for all its elements, and the DataBoxes refer to it: the time-independent
geometry once, and with a moving mesh the inertial geometry at each
observation, on the device (`prepare_element_boxes()`). The DataBoxes also hold
the geometry for observations (`Events::Tags::ObserverInverseJacobian` etc.),
which replaces the events' compute tags for it. Computing it per element
dominated the cost of an `ObserveNorms` (~0.21 ms per element on a GH200
node).

Interpolation events (`intrp::Events::InterpolateWithoutInterpComponent`,
e.g. the `BondiSachsInterpolation` of the CCE worldtube) run the same way, but
only on the elements that contain target points, since the others don't send
anything (`evolution::patches::elements_with_points`, which decides as the
event does on each element). The interpolation targets send their points to
the patches as to elements (`intrp::Tags::PointInfo` in the DataBox of the
patch), and the events of the elements get them from there. The targets and
their output are those of the host.

Dense events (`EventsAndDenseTriggers`) run the same way, at the times of the
triggers within a step
(`evolution::patches::Actions::RunEventsAndDenseTriggers`, between the time
derivative and the update of a substep, as on the host). The
patch checks the triggers once for all its elements, since they share the time
step. If an event needs the variables, the patch computes them on the device by
dense output of the time stepper (`TimeSteppers::dense_update_u_on_device`)
into scratch data, without changing its state, and fixes and recovers them as
the host does after dense output (`Patch::dense_output()`). The DataBoxes of
the elements are then built at the time of the trigger from that data. Only
`Events::Completion`, `dg::Events::ObserveFields`, `Events::ObserveNorms`,
interpolation events and the measurements of control systems are supported as
dense events so far; others are an error.

With `Patches: ObserveOnDevice: true` in the input file, patches observe the
events they support on the device instead
(`evolution::patches::observe_norms_on_device`): for an
`Events::ObserveNorms` (without array sections) whose tensors can all be
evaluated on the device, the patch evaluates them for all elements on the
device at the time of the observation, from the state or the dense output. A
kernel reduces each component of each element to the values all norms are
computed from (`Events::NormStatistics`), and only these are copied to the
host. The patch combines those of its elements that contribute to the same
subfile (`Events::combine`) and contributes them to the observer once, from the
first of these elements, which is the only one registered for the event
(`evolution::patches::Actions::RegisterWithObservers`). The output is that of
the event on the DataBoxes of the elements, up to the order of the sums.
Contributing for each element instead cost about 20 µs per element and event
on the host, almost 90% of an observation (44 of 50 ms for the norms of the
BNS input on 512 elements, Nov 2026). Other events run on the DataBoxes of
the elements as above; at registration patch 0 prints which `ObserveNorms` run
on the device and which tensors keep the others on the host. FD patches observe
at the cell centers and DG patches at their grid points, each with the
quadrature weights of their mesh (for DG patches those of `definite_integral`,
so that the volumes are those of the elements). Spatial derivatives are applied
one dimension at a time, so they need a mesh whose derivatives act in each
dimension separately: observing a derivative (e.g. the three-index constraint)
in DG patches of spherical shells or cylinders on the device is an error.

The tensors are evaluated generically from the compute tags that define them on
the host, those of the DataBoxes of the elements and of the events (see
`evolution::patches::device_compute`): a tensor is a batch that the patch
holds (e.g. the evolved and primitive variables, see
`grmhd::GhValenciaDivClean::patches::DeviceObservableSources`), a spatial
derivative of a tensor that can be evaluated, or the result of a compute tag
whose `function` can be called with tensors of `double`s, i.e. is a function
template over the data type marked `KOKKOS_FUNCTION`. One kernel evaluates each
compute tag at all grid points, so supporting a new observable usually means
only making the function of its compute tag device-callable. Hand-written
kernels for observables aren't worth it: fused kernels for the gauge constraint
(computing the 3+1 quantities in registers instead of one kernel per compute
tag) and the three-index constraint (contracting the logical derivatives with
the inverse Jacobian in the kernel) saved about 1 ms of a 10 ms observation of
the norms of the BNS input on 512 elements (Nov 2026), so they were removed.
The evaluation is instantiated
in its own file for each executable (e.g.
`Evolution/Executables/GrMhd/GhValenciaDivClean/DeviceObservablesKokkos.cpp`),
which also includes the definitions (`.tpp` files) of the functions so that
the kernels inline them.

Since events and step choosers are compiled against this DataBox, it must
provide every tag that any event or step chooser of the executable may read.
Tags whose data patches don't have on the host are placeholders (the host time
stepper history, the error estimates and the local time stepping tags), and the
step choosers that need them (`ErrorControl`, `PreventRapidIncrease`,
`FixedLtsRatio`) are an error for patches. Supporting them means providing the
data, e.g. copying the error estimates of each element into its DataBox, not a
different design.

## Things to keep in mind

- Kokkos views have reference semantics, so copying a `PatchVariables` (or
  anything holding a view) doesn't copy the data. Generic code that copies
  DataBox items, e.g. to save initial values, would silently share them. This
  is why the self start of patches
  (`evolution::patches::Actions::self_start_procedure`) uses the
  generic actions except for saving and restoring the variables, which the patch
  does with explicit deep copies. `TimeSteppers::DeviceHistory` deletes its copy
  operations for the same reason.
- Reductions over all elements, e.g. the new slab size of
  `Events::ChangeSlabSize` and the measurements of the control systems, are
  Charm++ reductions over the patches: each patch contributes once for all its
  elements.
- Each Charm++ processing element has its own execution space instance (see
  `Parallel::device_execution_space`). Patches enqueue their kernels on it and
  fence it only before host code reads device data, and before notifying the
  neighbor patches of the boundary data.
- A substep never waits for the device to find out whether it failed, e.g. in
  the primitive recovery. Pointwise functions that can fail record their
  failures in a `DeferredPointwiseStatus` on the device, with a snapshot of
  their arguments at one failed grid point. The patch reports them in
  `check_last_step()` once the host waits for the device anyway: before it
  notifies the neighbor patches of the boundary data of the next substep,
  before observations, and at slab
  boundaries (`CheckLastStepAtSlabBoundaries`), so that nothing reads the state
  of a failed substep. Status that the algorithm branches on can't be deferred
  like this.

## Current limitations

Patches support global time stepping (Runge-Kutta and multistep time steppers
with self start), initial data evaluated at the grid points (analytic data and
solutions, and SpEC or FUKA initial data) or interpolated from volume data
files (`NumericInitialData`, as the importer does), monotonised central and
positivity-preserving adaptive-order reconstruction,
the Rusanov and HLL boundary corrections (of the GRMHD variables, for
GhValenciaDivClean), affine grid to inertial maps (and maps with a device
version where the system computes the cell geometry, e.g.
GhValenciaDivClean), and blocks whose cells line up across block boundaries
(patches copy ghost data between blocks instead of interpolating).
GhValenciaDivClean patches support the harmonic and damped harmonic gauges
(see `gh::gauges::gauge_on_device`) and damping functions that are sums of
Gaussians. Dense events are supported for `Completion`,
`ObserveFields`, `ObserveNorms`, interpolation events
(`InterpolateWithoutInterpComponent`) and events that integrate over the volume
of the elements, such as the BNS center-of-mass measurement of the control
systems (`control_system::measurements::VolumeIntegralsEvent`), which patches
evaluate on the device. With control systems, patches wait for the functions
of time and switch the grid rotation like the elements. Patches don't
support external boundary conditions, local time stepping, step size control
by error estimates, interpolation through the `Interpolator` component (e.g.
horizon finding) or events at cleanup yet. Anything unsupported is an error.
