// Test runner: executes every test registered with TEST(...) in tests/*.cpp.
//
//   ./build/sparse_mm_tests            run all tests
//   ./build/sparse_mm_tests spmv/      run tests whose "suite/name" contains "spmv/"
//
// Exit code 0 only if every executed check passed.

#include <cstdio>
#include <cstring>
#include <exception>

#include "test_framework.h"

int main(const int argc, char **argv) {
    const char *filter = argc > 1 ? argv[1] : "";

    int executed = 0, failedTests = 0;
    for (const auto &[name, fn] : minitest::registry()) {
        if (std::strstr(name, filter) == nullptr) continue;
        ++executed;

        const int before = minitest::failures();
        try {
            fn();
        } catch (const std::exception &e) {
            std::printf("  FAIL unexpected exception: %s\n", e.what());
            ++minitest::failures();
        }

        const bool ok = minitest::failures() == before;
        if (!ok) ++failedTests;
        std::printf("[%s] %s\n", ok ? " OK " : "FAIL", name);
    }

    // A filter that matches nothing is almost certainly a typo - do not report success
    if (executed == 0) {
        std::printf("No tests match filter \"%s\"\n", filter);
        return 1;
    }

    std::printf("%s: %d/%d tests passed (%d failed checks)\n",
                failedTests == 0 ? "ALL PASSED" : "FAILURES", executed - failedTests, executed,
                minitest::failures());
    return failedTests == 0 ? 0 : 1;
}
