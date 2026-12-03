#include <cuda_runtime.h>
#include <stdint.h>

// Baseline naive para GEMV ternario empaquetado 2-bit (group size = 128).
// Codificacion de 2 bits por peso (LSB primero dentro de uint32_t):
//   00 ->  0.0f
//   01 -> +1.0f
//   10 -> -1.0f
//   11 ->  0.0f
// W_packed: [M, K / 16] uint32_t
// scales:   [M, K / 128] float (una escala por grupo de 128 pesos)
// x:        [K] float
// y:        [M] float

__global__ void ternary_gemv_naive_kernel(
    const uint32_t* __restrict__ W_packed,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    int k_words = K >> 4;       // K / 16
    int k_groups = K >> 7;      // K / 128
    const uint32_t* w_row = W_packed + row * k_words;
    const float* s_row = scales + row * k_groups;

    float acc = 0.0f;
    for (int g = 0; g < k_groups; ++g) {
        float scale = s_row[g];
        float group_acc = 0.0f;
        int word_base = g << 3;  // 8 uint32_t por grupo de 128 pesos
        int k_base = g << 7;
        for (int w = 0; w < 8; ++w) {
            uint32_t packed = w_row[word_base + w];
            int k0 = k_base + (w << 4);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint32_t code = (packed >> (i * 2)) & 0x3u;
                float weight = (code == 1u) ? 1.0f : ((code == 2u) ? -1.0f : 0.0f);
                group_acc += weight * x[k0 + i];
            }
        }
        acc += group_acc * scale;
    }
    y[row] = acc;
}

extern "C" void launch_ternary_gemv(
    const uint32_t* d_W_packed,
    const float* d_scales,
    const float* d_x,
    float* d_y,
    int M,
    int K,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (M + threads - 1) / threads;
    ternary_gemv_naive_kernel<<<blocks, threads, 0, stream>>>(
        d_W_packed, d_scales, d_x, d_y, M, K
    );
}
