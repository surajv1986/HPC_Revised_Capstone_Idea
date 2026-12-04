// cuBLAS SGEMM baseline for the report: the library answer to "how fast could C = A x B be on this GPU?"
// Build:  nvcc -O3 -o build-cuda/cublas_baseline scripts/gpu_extras/cublas_baseline.cpp -lcublas
// Run:    build-cuda/cublas_baseline [repeats] [n ...]      (defaults: 5 repeats, n = 256 512 1024 2048 4096)
// Output: CSV on stdout. "resident" = CUDA-event time of one SGEMM on device-resident inputs.
//         "with_copies" = host clock over H2D(A,B) + SGEMM + D2H(C), pageable host memory.
// Note: cuBLAS uses fused multiply-add and its own blocking, so results are not bit-comparable with the
//       project kernels (built with --fmad=false). No numerical validation is done here.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "cublas_baseline: %s failed\n", what); std::exit(1); }
}

int main(int argc, char** argv) {
    int repeats = argc > 1 ? std::atoi(argv[1]) : 5;
    std::vector<int> sizes;
    for (int i = 2; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty()) sizes = {256, 512, 1024, 2048, 4096};
    check(repeats > 0, "repeats > 0");

    cublasHandle_t handle;
    check(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&stop) == cudaSuccess, "cudaEventCreate");
    const float one = 1.0f, zero = 0.0f;
    double sink = 0.0;

    std::printf("n,scope,trial,ms,gflops\n");
    for (int n : sizes) {
        check(n > 0, "n > 0");
        const std::size_t count = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
        const std::size_t bytes = count * sizeof(float);
        std::vector<float> a(count), b(count), c(count);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : a) v = dist(gen);
        for (auto& v : b) v = dist(gen);

        float *da = nullptr, *db = nullptr, *dc = nullptr;
        check(cudaMalloc(&da, bytes) == cudaSuccess && cudaMalloc(&db, bytes) == cudaSuccess &&
              cudaMalloc(&dc, bytes) == cudaSuccess, "cudaMalloc");
        check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D A");
        check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D B");
        const double flop = 2.0 * n * static_cast<double>(n) * n;

        auto gemm = [&]() {
            check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, da, n, db, n, &zero, dc, n) ==
                  CUBLAS_STATUS_SUCCESS, "cublasSgemm");
        };
        gemm();                                   // warm-up, also loads the cuBLAS kernels
        check(cudaDeviceSynchronize() == cudaSuccess, "sync");

        for (int t = 1; t <= repeats; ++t) {       // resident: device event time of one SGEMM
            cudaEventRecord(start);
            gemm();
            cudaEventRecord(stop);
            check(cudaEventSynchronize(stop) == cudaSuccess, "event sync");
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, start, stop);
            std::printf("%d,resident,%d,%.6f,%.2f\n", n, t, ms, flop / (ms * 1e-3) / 1e9);
        }
        for (int t = 1; t <= repeats; ++t) {       // with copies: host clock, pageable memory
            const auto t0 = std::chrono::steady_clock::now();
            check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D A");
            check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D B");
            gemm();
            check(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H C");
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("%d,with_copies,%d,%.6f,%.2f\n", n, t, ms, flop / (ms * 1e-3) / 1e9);
            sink += c[count / 2];
        }
        cudaFree(da); cudaFree(db); cudaFree(dc);
        std::fflush(stdout);
    }
    std::fprintf(stderr, "checksum %.6f\n", sink);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    cublasDestroy(handle);
    return 0;
}
