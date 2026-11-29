#pragma once

// Minimal self-registering test framework (host-only, no external dependencies).
//
// Usage:
//     TEST(spmv, csr_4x4) {
//         CHECK(y.size() == 4);
//         CHECK_VEC_NEAR(y, expected, 1e-5f);
//     }
//
// TEST defines a function and a static Registrar object next to it. The Registrar's
// constructor runs before main() and appends the function to the global registry,
// so adding a test never requires editing a central list - test_main.cpp just
// iterates the registry. Test files must be compiled directly into the test
// executable (not into a static library): the linker drops unreferenced objects
// from static libraries, and with them their registrars.
//
// CHECK* macros record a failure and continue, so one run reports every problem
// in a test instead of stopping at the first one.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace minitest {

using TestFn = void (*)();

struct TestCase {
    const char *name;  // "suite/name", used for filtering on the command line
    TestFn fn;
};

/// Global list of tests. A function-local static
/// avoids the static initialization order problem: registrars in other .cpp files
/// may run before this file's globals are constructed, but the local static is
/// constructed on first call, whenever that happens.
inline std::vector<TestCase> &registry() {
    static std::vector<TestCase> tests;
    return tests;
}

/// Number of failed checks in the whole run (the runner compares it before/after each test).
inline int &failures() {
    static int count = 0;
    return count;
}

struct Registrar {
    Registrar(const char *name, const TestFn fn) { registry().push_back({name, fn}); }
};

inline void reportFailure(const char *file, const int line, const char *what) {
    std::printf("  FAIL %s:%d: %s\n", file, line, what);
    ++failures();
}

/// Relative closeness of two floats: |a - b| <= tol * max(|a|, |b|).
/// Exact equality always passes - this covers expected zeros (e.g. empty rows in SpMV).
inline bool nearlyEqual(const float a, const float b, const float tol) {
    if (a == b) return true;
    return std::fabs(a - b) <= tol * std::max(std::fabs(a), std::fabs(b));
}

/// Element-wise nearlyEqual over two vectors. Prints the size mismatch or the first
/// offending index (with both values) so a failure is diagnosable without a debugger.
inline bool vectorsNear(const std::vector<float> &actual, const std::vector<float> &expected,
                        const float tol, const char *file, const int line, const char *expr) {
    if (actual.size() != expected.size()) {
        std::printf("  FAIL %s:%d: %s: size %zu != %zu\n", file, line, expr, actual.size(),
                    expected.size());
        ++failures();
        return false;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!nearlyEqual(actual[i], expected[i], tol)) {
            std::printf("  FAIL %s:%d: %s: [%zu] %.9g != %.9g (tol %g)\n", file, line, expr, i,
                        actual[i], expected[i], tol);
            ++failures();
            return false;
        }
    }
    return true;
}

} // namespace minitest

// Defines and registers test function suite_name. The name string is "suite/name".
#define TEST(suite, name)                                                                \
    static void suite##_##name();                                                        \
    static const minitest::Registrar suite##_##name##_registrar(#suite "/" #name,        \
                                                                suite##_##name);         \
    static void suite##_##name()

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) minitest::reportFailure(__FILE__, __LINE__, #cond);                 \
    } while (0)

// Passes if expr throws std::invalid_argument
#define CHECK_THROWS(expr)                                                               \
    do {                                                                                 \
        bool thrown_ = false;                                                            \
        try { (void)(expr); } catch (const std::invalid_argument &) { thrown_ = true; }  \
        if (!thrown_) minitest::reportFailure(__FILE__, __LINE__, "no throw: " #expr);   \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                                \
    do {                                                                                 \
        if (!minitest::nearlyEqual((actual), (expected), (tol)))                         \
            minitest::reportFailure(__FILE__, __LINE__, #actual " ~ " #expected);        \
    } while (0)

#define CHECK_VEC_NEAR(actual, expected, tol)                                            \
    minitest::vectorsNear((actual), (expected), (tol), __FILE__, __LINE__,               \
                          #actual " ~ " #expected)
