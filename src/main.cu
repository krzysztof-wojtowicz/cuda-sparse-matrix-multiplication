// CLI: runs benchmarkSpmv / benchmarkSpgemm for every combination of the
// listed parameter values (e.g. --density 1e-4,1e-3 is a density sweep).

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "benchmark.cuh"
#include "cuda_utils.cuh"
#include "cusparse_wrappers.cuh"

namespace {

// 10k x 10k = 1e8 elements (assignment: >= 1M)
constexpr int kDefaultN = 10000;
constexpr double kDefaultDensity = 1e-3;
constexpr int kDefaultBand = 8;
constexpr double kDefaultFill = 1.0;

void printUsage(const char *prog) {
    std::printf(
        "Usage: %s <spmv|spgemm> [options]\n"
        "\n"
        "Compares CPU, our GPU kernels and cuSPARSE for COO / CSR / CSC.\n"
        "Options marked LIST take comma-separated values; every combination is run.\n"
        "\n"
        "  --matrix random|banded  matrix structure (default random)\n"
        "  --n LIST                square size n x n (default %d)\n"
        "  --rows LIST, --cols LIST  random only: non-square sizes (default: --n)\n"
        "  --density LIST          random: fraction of non-zeros in [0, 1] (default %g)\n"
        "  --band LIST             banded: half-width k, a_ij != 0 only if |i-j| <= k (default %d)\n"
        "  --fill LIST             banded: probability a band position is non-zero (default %g)\n"
        "  --reps N                timed GPU repetitions after a warm-up (default 20)\n"
        "  --cpu-reps N            timed CPU repetitions (default 3)\n"
        "  --no-cpu                skip the CPU (large SpGEMM); cuSPARSE becomes the reference\n"
        "  --seed N                random seed (default 42)\n"
        "  --help                  this text\n"
        "\n"
        "Examples:\n"
        "  %s spmv --n 100000 --density 1e-4,1e-3\n"
        "  %s spmv --matrix banded --n 1000000 --band 0,1,4,16\n"
        "  %s spgemm --n 10000 --density 1e-4,1e-3 --cpu-reps 1\n",
        prog, kDefaultN, kDefaultDensity, kDefaultBand, kDefaultFill, prog, prog, prog);
}

/// "a,b,c" -> doubles. Throws std::invalid_argument.
std::vector<double> parseDoubleList(const std::string &text, const std::string &option) {
    std::vector<double> values;
    size_t start = 0;
    while (true) {
        const size_t comma = text.find(',', start);
        const std::string item = text.substr(start, comma - start);

        size_t used = 0;
        double v = 0.0;
        try {
            v = std::stod(item, &used);
        } catch (const std::exception &) {
            used = 0;
        }
        if (item.empty() || used != item.size())
            throw std::invalid_argument(option + ": bad value '" + item + "'");
        values.push_back(v);

        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return values;
}

/// Integers >= minValue; parsed as doubles so that 1e6 works.
std::vector<int> parseIntList(const std::string &text, const std::string &option,
                              const int minValue) {
    std::vector<int> values;
    for (const double v : parseDoubleList(text, option)) {
        if (v != std::floor(v) || v < minValue || v > INT_MAX)
            throw std::invalid_argument(option + ": expected an integer >= " +
                                        std::to_string(minValue));
        values.push_back(static_cast<int>(v));
    }
    return values;
}

/// Values in [0, 1].
std::vector<double> parseFractionList(const std::string &text, const std::string &option) {
    std::vector<double> values = parseDoubleList(text, option);
    for (const double v : values)
        if (!(v >= 0.0 && v <= 1.0))  // also rejects NaN
            throw std::invalid_argument(option + ": values must be in [0, 1]");
    return values;
}

struct Options {
    bool help = false;
    std::string op;
    MatrixKind kind = MatrixKind::Random;
    std::vector<int> n{kDefaultN}, rows, cols, band{kDefaultBand};
    std::vector<double> density{kDefaultDensity}, fill{kDefaultFill};
    BenchConfig common;  // reps, cpuReps, runCpu, seed for every configuration
};

Options parseArgs(const int argc, char **argv) {
    Options o;
    if (argc < 2) throw std::invalid_argument("missing operation (spmv or spgemm)");

    o.op = argv[1];
    if (o.op == "--help" || o.op == "-h") {
        o.help = true;
        return o;
    }
    if (o.op != "spmv" && o.op != "spgemm")
        throw std::invalid_argument("unknown operation '" + o.op + "'");

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + ": missing value");
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            o.help = true;
        } else if (arg == "--matrix") {
            const std::string v = value();
            if (v == "random") o.kind = MatrixKind::Random;
            else if (v == "banded") o.kind = MatrixKind::Banded;
            else throw std::invalid_argument("--matrix: expected random or banded");
        } else if (arg == "--n") {
            o.n = parseIntList(value(), arg, 1);
        } else if (arg == "--rows") {
            o.rows = parseIntList(value(), arg, 1);
        } else if (arg == "--cols") {
            o.cols = parseIntList(value(), arg, 1);
        } else if (arg == "--density") {
            o.density = parseFractionList(value(), arg);
        } else if (arg == "--band") {
            o.band = parseIntList(value(), arg, 0);
        } else if (arg == "--fill") {
            o.fill = parseFractionList(value(), arg);
        } else if (arg == "--reps") {
            o.common.reps = parseIntList(value(), arg, 1).front();
        } else if (arg == "--cpu-reps") {
            o.common.cpuReps = parseIntList(value(), arg, 1).front();
        } else if (arg == "--no-cpu") {
            o.common.runCpu = false;
        } else if (arg == "--seed") {
            const std::string v = value();
            try {
                o.common.seed = std::stoull(v);
            } catch (const std::exception &) {
                throw std::invalid_argument("--seed: bad value '" + v + "'");
            }
        } else {
            throw std::invalid_argument("unknown option '" + arg + "'");
        }
    }

    if (o.kind == MatrixKind::Banded && (!o.rows.empty() || !o.cols.empty()))
        throw std::invalid_argument("--rows/--cols: banded matrices are square, use --n");
    return o;
}

/// Every combination of the listed values; sizes in the outer loop.
std::vector<BenchConfig> expand(const Options &o) {
    std::vector<BenchConfig> configs;
    BenchConfig cfg = o.common;
    cfg.kind = o.kind;

    if (o.kind == MatrixKind::Random) {
        // n x n for every --n, or every (rows, cols) pair
        std::vector<std::pair<int, int>> sizes;
        if (o.rows.empty() && o.cols.empty()) {
            for (const int n : o.n) sizes.emplace_back(n, n);
        } else {
            for (const int r : o.rows.empty() ? o.n : o.rows)
                for (const int c : o.cols.empty() ? o.n : o.cols) sizes.emplace_back(r, c);
        }
        for (const auto &[r, c] : sizes)
            for (const double d : o.density) {
                cfg.rows = r;
                cfg.cols = c;
                cfg.density = d;
                configs.push_back(cfg);
            }
    } else {
        for (const int n : o.n)
            for (const int k : o.band)
                for (const double p : o.fill) {
                    cfg.rows = cfg.cols = n;
                    cfg.band = k;
                    cfg.fill = p;
                    configs.push_back(cfg);
                }
    }
    return configs;
}

} // namespace

int main(const int argc, char **argv) {
    Options opt;
    try {
        opt = parseArgs(argc, argv);
    } catch (const std::invalid_argument &e) {
        std::fprintf(stderr, "error: %s\n\n", e.what());
        printUsage(argv[0]);
        return 2;
    }
    if (opt.help) {
        printUsage(argv[0]);
        return 0;
    }

    printDeviceInfo();

    // Context + cuSPARSE init (hundreds of ms) here, outside all measurements
    CUDA_CHECK(cudaFree(nullptr));
    const CusparseHandle handle;
    const int v = handle.version();  // e.g. 12510 = 12.5.10
    std::printf("  cuSPARSE: %d.%d.%d\n", v / 1000, (v % 1000) / 100, v % 100);
    std::printf("Settings: GPU reps %d (+1 warm-up), CPU reps %s, seed %llu, tolerance 1e-4\n",
                opt.common.reps,
                opt.common.runCpu ? std::to_string(opt.common.cpuReps).c_str() : "skipped",
                static_cast<unsigned long long>(opt.common.seed));

    int failed = 0, skipped = 0;
    const std::vector<BenchConfig> configs = expand(opt);
    for (const BenchConfig &cfg : configs) {
        try {
            const bool ok = opt.op == "spmv" ? benchmarkSpmv(cfg, handle)
                                             : benchmarkSpgemm(cfg, handle);
            if (!ok) ++failed;
        } catch (const std::invalid_argument &e) {
            // e.g. generator: nnz > INT_MAX
            std::printf("  SKIPPED: %s\n", e.what());
            ++skipped;
        }
    }

    std::printf("\n%zu configuration(s): %d with failed checks, %d skipped by errors\n",
                configs.size(), failed, skipped);
    return failed == 0 ? 0 : 1;
}
