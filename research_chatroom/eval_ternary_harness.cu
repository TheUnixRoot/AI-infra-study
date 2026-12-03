#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

extern "C" void launch_ternary_gemv(
    const uint32_t* d_W_packed,
    const float* d_scales,
    const float* d_x,
    float* d_y,
    int M,
    int K,
    cudaStream_t stream
);

static inline float decode_2bit(uint32_t code) {
    if (code == 1u) return 1.0f;
    if (code == 2u) return -1.0f;
    return 0.0f;
}

static void cpu_ternary_gemv(
    const std::vector<uint32_t>& W_packed,
    const std::vector<float>& scales,
    const std::vector<float>& x,
    std::vector<float>& y,
    int M,
    int K
) {
    int k_words = K / 16;
    int k_groups = K / 128;
    for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int g = 0; g < k_groups; ++g) {
            double g_acc = 0.0;
            for (int w = 0; w < 8; ++w) {
                uint32_t packed = W_packed[m * k_words + g * 8 + w];
                int k0 = g * 128 + w * 16;
                for (int i = 0; i < 16; ++i) {
                    uint32_t code = (packed >> (i * 2)) & 0x3u;
                    g_acc += static_cast<double>(decode_2bit(code)) * static_cast<double>(x[k0 + i]);
                }
            }
            acc += g_acc * static_cast<double>(scales[m * k_groups + g]);
        }
        y[m] = static_cast<float>(acc);
    }
}

static uint32_t lcg_next(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static bool run_shape(int M, int K, int warmup, int iters, double& out_gflops, float& out_max_err) {
    int k_words = K / 16;
    int k_groups = K / 128;

    std::vector<uint32_t> h_W(static_cast<size_t>(M) * k_words);
    std::vector<float> h_scales(static_cast<size_t>(M) * k_groups);
    std::vector<float> h_x(K);
    std::vector<float> h_y(M, 0.0f);
    std::vector<float> h_y_ref(M, 0.0f);

    uint32_t rng = static_cast<uint32_t>(M * 131 + K * 17 + 42);
    for (size_t i = 0; i < h_W.size(); ++i) {
        h_W[i] = lcg_next(rng);
    }
    for (size_t i = 0; i < h_scales.size(); ++i) {
        h_scales[i] = 0.02f + 0.08f * (static_cast<float>(lcg_next(rng) & 0xFFFFu) / 65535.0f);
    }
    for (int i = 0; i < K; ++i) {
        float u = static_cast<float>(lcg_next(rng) & 0xFFFFu) / 65535.0f;
        h_x[i] = (u - 0.5f) * 2.0f;
    }

    cpu_ternary_gemv(h_W, h_scales, h_x, h_y_ref, M, K);

    uint32_t* d_W = nullptr;
    float* d_scales = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;

    cudaMalloc(&d_W, h_W.size() * sizeof(uint32_t));
    cudaMalloc(&d_scales, h_scales.size() * sizeof(float));
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, h_y.size() * sizeof(float));

    cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    launch_ternary_gemv(d_W, d_scales, d_x, d_y, M, K, 0);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_W); cudaFree(d_scales); cudaFree(d_x); cudaFree(d_y);
        return false;
    }

    cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        float diff = fabsf(h_y[m] - h_y_ref[m]);
        if (diff > max_err) max_err = diff;
    }
    out_max_err = max_err;
    if (max_err > 1e-2f || isnan(max_err)) {
        cudaFree(d_W); cudaFree(d_scales); cudaFree(d_x); cudaFree(d_y);
        return false;
    }

    for (int i = 0; i < warmup; ++i) {
        launch_ternary_gemv(d_W, d_scales, d_x, d_y, M, K, 0);
    }
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);
    for (int i = 0; i < iters; ++i) {
        launch_ternary_gemv(d_W, d_scales, d_x, d_y, M, K, 0);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    double avg_s = (static_cast<double>(ms) / 1000.0) / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(K);
    out_gflops = (flops / avg_s) / 1e9;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_W); cudaFree(d_scales); cudaFree(d_x); cudaFree(d_y);
    return true;
}

int main() {
    double gflops1 = 0.0, gflops2 = 0.0, gflops3 = 0.0;
    float err1 = 0.0f, err2 = 0.0f, err3 = 0.0f;

    bool ok1 = run_shape(4096, 2048, 5, 40, gflops1, err1);
    bool ok2 = run_shape(2048, 4096, 5, 40, gflops2, err2);
    bool ok3 = run_shape(1025, 2048, 2, 10, gflops3, err3);

    bool gate = ok1 && ok2 && ok3;
    double mean_gflops = gate ? (gflops1 + gflops2) * 0.5 : 0.0;
    float max_err = fmaxf(err1, fmaxf(err2, err3));

    printf(
        "{\"quality_gate\": %s, \"metric\": %.4f, \"max_abs_err\": %.6f, \"gflops_4096x2048\": %.4f, \"gflops_2048x4096\": %.4f}\n",
        gate ? "true" : "false",
        mean_gflops,
        max_err,
        gflops1,
        gflops2
    );
    return gate ? 0 : 1;
}
