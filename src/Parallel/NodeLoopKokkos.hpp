// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <functional>

#ifdef SPECTRE_KOKKOS
namespace Parallel {
/*!
 * \ingroup ParallelGroup
 * \brief Call `body(i)` for each `i` in `[0, size)`, on this PE and on the
 * other PEs of the node (process) that are idle.
 *
 * \details This lets an object that holds the work of many elements, such as a
 * patch, spread host work that is independent for each `i` over the node. The
 * other PEs get a notice (a Converse message, as Charm++'s CkLoop library
 * sends) and take indices one at a time between their entry methods, while
 * this PE takes them too. The call returns once all of them are done. Which
 * PE takes an index varies, but each `body(i)` does the same work.
 *
 * The `body` must be safe to call concurrently for different `i`, and mustn't
 * send Charm++ messages or wait for any. If it throws, the first exception is
 * rethrown on this PE once the loop is done.
 *
 * The loop runs on this PE alone if the init proc function
 * `NodeLoop_detail::register_notice_handler()` of executables didn't run (e.g.
 * in unit tests).
 */
void parallel_for_on_node(size_t size, const std::function<void(size_t)>& body);

namespace NodeLoop_detail {
/// Register the Converse handler of the notices of
/// `Parallel::parallel_for_on_node` (an init proc function)
void register_notice_handler();
}  // namespace NodeLoop_detail
}  // namespace Parallel
#endif  // SPECTRE_KOKKOS
