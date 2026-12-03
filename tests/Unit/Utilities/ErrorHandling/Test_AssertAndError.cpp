// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/ErrorHandling/ExpectsAndEnsures.hpp"

namespace {
#ifdef SPECTRE_DEBUG
[[noreturn]] void trigger_assert() { ASSERT(false, "Testing assert"); }
#endif

[[noreturn]] void trigger_error() { ERROR("Testing error"); }

[[noreturn]] void trigger_error_no_format() {
  ERROR_NO_FORMAT("Testing error without formatting");
}

#if defined(SPECTRE_DEBUG) || defined(EXPECTS_ENSURES)
void trigger_expects(const int value) { Expects(value > 1); }
void trigger_ensures(const int value) { Ensures(value < 1); }
#endif
}  // namespace

SPECTRE_TEST_CASE("Unit.ErrorHandling.AssertAndError",
                  "[Unit][ErrorHandling]") {
#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(trigger_assert(),
                    Catch::Matchers::ContainsSubstring("Testing assert") &&
                        Catch::Matchers::ContainsSubstring("false"));
#endif
  CHECK_THROWS_WITH(trigger_error(),
                    Catch::Matchers::ContainsSubstring("Testing error"));
  CHECK_THROWS_MATCHES(
      trigger_error_no_format(), SpectreError,
      Catch::Matchers::MessageMatches(
          Catch::Matchers::ContainsSubstring("ERROR") &&
          Catch::Matchers::ContainsSubstring(
              "Testing error without formatting") &&
          Catch::Matchers::ContainsSubstring("trigger_error_no_format")));
#if defined(SPECTRE_DEBUG) || defined(EXPECTS_ENSURES)
  CHECK_NOTHROW(trigger_expects(2));
  CHECK_THROWS_WITH(trigger_expects(0),
                    Catch::Matchers::ContainsSubstring("value > 1"));
  CHECK_NOTHROW(trigger_ensures(0));
  CHECK_THROWS_WITH(trigger_ensures(2),
                    Catch::Matchers::ContainsSubstring("value < 1"));
#endif
}
