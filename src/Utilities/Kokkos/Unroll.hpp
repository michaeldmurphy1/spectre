// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

/*!
 * \brief Put before a loop with a compile-time trip count in a
 * `KOKKOS_FUNCTION` to unroll it in device code.
 *
 * \details Unrolled, the loop indices are compile-time constants, so the
 * storage indices of tensor components (e.g. `tensor.get(a, b)`) are computed
 * at compile time. Otherwise device code looks them up in a table at run
 * time, which nvcc copies into local memory, i.e. a stack frame and slow
 * memory traffic in every thread. nvcc doesn't unroll such loops by itself
 * with `SPECTRE_DEBUG`, because the bounds checks of the lookups add abort
 * paths to the loop bodies.
 *
 * Host compilers unroll as they decide, so this does nothing there.
 */
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define SPECTRE_DEVICE_UNROLL _Pragma("unroll")
#else
#define SPECTRE_DEVICE_UNROLL
#endif
