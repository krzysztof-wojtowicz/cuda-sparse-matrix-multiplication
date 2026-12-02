#pragma once

// Minimal self-registering test framework (no external dependencies).
//
//     TEST(spmv, example_4x4) {
//         CHECK(near(y, expected, 1e-5f));
//     }
//
// TEST defines a function plus a static Registrar object. The Registrar's constructor
// runs before main() and adds the function to the registry, so test_main.cpp just
// loops over it - no central list of tests to edit.
// CHECK records a failure and continues, so one run reports every broken check.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace minitest {

using TestFn = void (*)();

struct TestCase {
    const char *name;  // "suite/name", used for filtering on the command line
    TestFn fn;
};

/// Global list of tests (function-local static: constructed on first use,
/// so it does not matter in which order the test files are initialized).
inline std::vector<TestCase> &registry() {
    static std::vector<TestCase> tests;
    return tests;
}

/// Number of failed checks in the whole run.
inline int &failures() {
    static int count = 0;
    return count;
}

struct Registrar {
    Registrar(const char *name, const TestFn fn) { registry().push_back({name, fn}); }
};

} // namespace minitest

/// Relative comparison of two float vectors: |a - b| <= tol * max(|a|, |b|) per element.
/// tol = 0 means exact equality (used for small integer examples, exact in float).
inline bool near(const std::vector<float> &a, const std::vector<float> &b, const float tol) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i] - b[i]) > tol * std::max(std::fabs(a[i]), std::fabs(b[i])))
            return false;
    return true;
}

#define TEST(suite, name)                                                                \
    static void suite##_##name();                                                        \
    static const minitest::Registrar suite##_##name##_registrar(#suite "/" #name,        \
                                                                suite##_##name);         \
    static void suite##_##name()

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            ++minitest::failures();                                                      \
        }                                                                                \
    } while (0)
