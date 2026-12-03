// test_gemm_cuda.cpp - correctness test for the CUDA levels L4 and L5 (make test-cuda).
//
// Compares gemm_l4_cuda_regtile with a float64 CPU reference on shapes chosen to
// hit every edge of the 64 x 64 x 16 tiling: 1 x 1, sizes one below / at / one
// above a tile, K not a multiple of 16, tall-skinny, short-wide, and the
// auction's own S = X * X^T pattern. Sizes alternate big/small so the persistent
// device buffers are reused after growing. It also checks that the row-padding
// columns of C stay zero (the D2H copy must not write them).

#include "gemm_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <utility>

namespace {

struct Shape { std::size_t m, n, k; const char* what; };

void fill(gemm::Matrix& x, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (std::size_t i = 0; i < x.rows(); ++i)
        for (std::size_t j = 0; j < x.cols(); ++j) x.at(i, j) = u(rng);
}

bool run(const Shape& s, std::mt19937& rng, bool symmetric) {
    gemm::Matrix A(s.m, s.k), B(s.k, s.n), C(s.m, s.n);
    fill(A, rng);
    if (symmetric) {  // B = A^T, as in S = X * X^T
        for (std::size_t i = 0; i < s.m; ++i)
            for (std::size_t k = 0; k < s.k; ++k) B.at(k, i) = A.at(i, k);
    } else {
        fill(B, rng);
    }
    // Poison C, including its padding columns, then zero the padding as Matrix promises.
    for (std::size_t i = 0; i < C.rows(); ++i)
        for (std::size_t j = 0; j < C.ld(); ++j) C.row(i)[j] = j < C.cols() ? NAN : 0.0f;

    gemm::gemm_l4_cuda_regtile(A, B, C, gemm::TileConfig{});

    double max_err = 0.0, ref_max = 0.0;
    bool finite = true, pad_ok = true;
    for (std::size_t i = 0; i < s.m; ++i) {
        for (std::size_t j = 0; j < s.n; ++j) {
            double ref = 0.0;
            for (std::size_t k = 0; k < s.k; ++k) ref += static_cast<double>(A.at(i, k)) * B.at(k, j);
            const double got = C.at(i, j);
            if (!std::isfinite(got)) finite = false;
            max_err = std::max(max_err, std::fabs(got - ref));
            ref_max = std::max(ref_max, std::fabs(ref));
        }
        for (std::size_t j = s.n; j < C.ld(); ++j)
            if (C.row(i)[j] != 0.0f) pad_ok = false;
    }
    // FP32 accumulation over K terms of size <= 1: error grows roughly like sqrt(K) * eps.
    const double tol = 1e-5 * std::sqrt(static_cast<double>(std::max<std::size_t>(s.k, 1))) * std::max(1.0, ref_max);
    const bool ok = finite && pad_ok && max_err <= tol;
    const auto& t = gemm::gpu_last_timing();
    std::printf("%-4s %5zu x %5zu x %5zu  %-28s max_abs_err %.2e (tol %.1e)  H2D %.3f  kernel %.3f  D2H %.3f ms%s%s\n",
                ok ? "ok" : "FAIL", s.m, s.n, s.k, s.what, max_err, tol, t.h2d_ms, t.kernel_ms, t.d2h_ms,
                finite ? "" : "  NON-FINITE", pad_ok ? "" : "  PADDING-WRITTEN");
    return ok;
}

// Level 5: C = A * A^T from A alone (no B). Checks the value against float64,
// exact symmetry (mirrored tiles must equal the computed ones bit for bit) and
// that row padding stays zero.
bool run_syrk(std::size_t m, std::size_t k, const char* what, std::mt19937& rng) {
    gemm::Matrix A(m, k), C(m, m), none;
    fill(A, rng);
    for (std::size_t i = 0; i < C.rows(); ++i)
        for (std::size_t j = 0; j < C.ld(); ++j) C.row(i)[j] = j < C.cols() ? NAN : 0.0f;

    gemm::gemm_l5_cuda_syrk(A, none, C, gemm::TileConfig{});

    double max_err = 0.0, ref_max = 0.0;
    bool finite = true, pad_ok = true, sym = true;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            double ref = 0.0;
            for (std::size_t q = 0; q < k; ++q) ref += static_cast<double>(A.at(i, q)) * A.at(j, q);
            const double got = C.at(i, j);
            if (!std::isfinite(got)) finite = false;
            if (C.at(i, j) != C.at(j, i)) sym = false;
            max_err = std::max(max_err, std::fabs(got - ref));
            ref_max = std::max(ref_max, std::fabs(ref));
        }
        for (std::size_t j = m; j < C.ld(); ++j)
            if (C.row(i)[j] != 0.0f) pad_ok = false;
    }
    const double tol = 1e-5 * std::sqrt(static_cast<double>(std::max<std::size_t>(k, 1))) * std::max(1.0, ref_max);
    const bool ok = finite && pad_ok && sym && max_err <= tol;
    const auto& t = gemm::gpu_last_timing();
    std::printf("%-4s L5 %5zu x %5zu  %-30s max_abs_err %.2e (tol %.1e)  H2D %.3f  kernel %.3f  D2H %.3f ms%s%s%s\n",
                ok ? "ok" : "FAIL", m, k, what, max_err, tol, t.h2d_ms, t.kernel_ms, t.d2h_ms,
                finite ? "" : "  NON-FINITE", pad_ok ? "" : "  PADDING-WRITTEN", sym ? "" : "  NOT-SYMMETRIC");
    return ok;
}

}  // namespace

int main() {
    try {
        std::printf("GPU: %s\n", gemm::gpu_device_name().c_str());
        std::mt19937 rng(42);
        const Shape shapes[] = {
            {1, 1, 1, "scalar"},
            {64, 64, 16, "exactly one tile"},
            {63, 63, 15, "one below a tile"},
            {65, 65, 17, "one above a tile"},
            {300, 200, 1000, "rectangular, big"},
            {17, 33, 5, "small after big (reuse)"},
            {1, 513, 129, "single row"},
            {513, 1, 129, "single column"},
            {7, 9, 4099, "long K, tiny output"},
            {130, 70, 1, "K = 1"},
        };
        bool all = true;
        for (const auto& s : shapes) all = run(s, rng, false) && all;
        all = run({257, 257, 1601, "S = X * X^T"}, rng, true) && all;
        std::printf("%s\n", all ? "All L4 checks passed." : "L4 CHECKS FAILED.");
        bool all5 = true;
        const std::pair<std::size_t, std::size_t> syrk[] = {
            {1, 1}, {64, 16}, {63, 15}, {65, 17}, {128, 33}, {129, 64}, {600, 3001}, {7, 4099}, {130, 1}, {200, 50}};
        const char* what[] = {"scalar", "exactly one tile", "one below a tile", "one above a tile",
                              "2 x 2 tiles (mirror)", "3 x 3 tiles, ragged", "auction-like, big",
                              "long K, tiny output", "K = 1", "small after big (reuse)"};
        for (std::size_t i = 0; i < sizeof(syrk) / sizeof(syrk[0]); ++i)
            all5 = run_syrk(syrk[i].first, syrk[i].second, what[i], rng) && all5;
        std::printf("%s\n", all5 ? "All L5 checks passed." : "L5 CHECKS FAILED.");
        all = all && all5;
        return all ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
