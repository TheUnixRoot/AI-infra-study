#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#define QK8_1 32
#define QK_PQ2_0 128

struct ref_block_pq2_0 {
    half d;
    uint8_t qs[QK_PQ2_0 / 4];
};
static_assert(sizeof(ref_block_pq2_0) == 34, "ref_block_pq2_0 must be 34 bytes");

extern "C" void launch_pq2_gemv_q8(
    const void * vx,
    const void * vy,
    float * dst,
    int M,
    int K,
    cudaStream_t stream
);

template <int width = 32>
static __device__ __forceinline__ float ref_warp_sum(float x) {
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) x += __shfl_down_sync(0xffffffff, x, off, width);
    return x;
}

template <int width = 32>
static __device__ __forceinline__ int ref_warp_sum_i(int x) {
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) x += __shfl_down_sync(0xffffffff, x, off, width);
    return x;
}

template <int width = 32>
static __device__ __forceinline__ float ref_warp_max(float x) {
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) x = fmaxf(x, __shfl_down_sync(0xffffffff, x, off, width));
    return x;
}

static __global__ void ref_quantize_q8_1_pq2(const float * __restrict__ x, void * __restrict__ vy, int K) {
    int i0 = blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= K) return;
    int kb = i0 / QK8_1;
    int e = i0 % QK8_1;
    float xi = x[i0];
    float amax = ref_warp_max<QK8_1>(fabsf(xi));
    float d = amax / 127.0f;
    int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    char * ycol = (char *) vy;
    ((int8_t *) ycol)[kb * QK8_1 + (e / 16) * 16 + (e % 4) * 4 + (e % 16) / 4] = q;
    int isum = ref_warp_sum_i<QK8_1>((int) q);
    if (e == 0) {
        half2 * ds = (half2 *) (ycol + K) + kb;
        *ds = __halves2half2(__float2half(d), __short_as_half((short) isum));
    }
}

static __global__ void __launch_bounds__(128) ref_pq2_0_ordered_kernel(
    const void * __restrict__ vx,
    const void * __restrict__ vy,
    float * __restrict__ dst,
    int ncols_x,
    int nrows_x,
    int stride_row_x,
    int stride_col_y
) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= nrows_x) return;
    const int nchunk = ncols_x / QK8_1;
    const size_t ds_off = (size_t) stride_col_y * QK8_1;
    const char * y = (const char *) vy;

    float s[R];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        float v[R] = {};
        for (int c = 32 * w + lane; c < nchunk; c += 128) {
            uint32_t w0[R], w1[R];
            float d2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, nrows_x - 1);
                const ref_block_pq2_0 * blk = (const ref_block_pq2_0 *) vx + (int64_t) row * stride_row_x + (c >> 2);
                const uint16_t * qp = (const uint16_t *) (blk->qs + (c & 3) * 8);
                d2[r] = __half2float(blk->d);
                w0[r] = (uint32_t) qp[0] | ((uint32_t) qp[1] << 16);
                w1[r] = (uint32_t) qp[2] | ((uint32_t) qp[3] << 16);
            }
            const int4 a0 = *(const int4 *) (y + c * QK8_1);
            const int4 a1 = *(const int4 *) (y + c * QK8_1 + 16);
            const half2 ds = *(const half2 *) (y + ds_off + c * sizeof(half2));
            const float d8 = __low2float(ds);
            const int qs = __half_as_short(__high2half(ds));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int sumi = 0;
#if __CUDA_ARCH__ >= 610
                sumi = __dp4a((int) ((w0[r] >> 0) & 0x03030303u), a0.x, sumi);
                sumi = __dp4a((int) ((w0[r] >> 2) & 0x03030303u), a0.y, sumi);
                sumi = __dp4a((int) ((w0[r] >> 4) & 0x03030303u), a0.z, sumi);
                sumi = __dp4a((int) ((w0[r] >> 6) & 0x03030303u), a0.w, sumi);
                sumi = __dp4a((int) ((w1[r] >> 0) & 0x03030303u), a1.x, sumi);
                sumi = __dp4a((int) ((w1[r] >> 2) & 0x03030303u), a1.y, sumi);
                sumi = __dp4a((int) ((w1[r] >> 4) & 0x03030303u), a1.z, sumi);
                sumi = __dp4a((int) ((w1[r] >> 6) & 0x03030303u), a1.w, sumi);
#endif
                sumi -= qs;
                v[r] += d2[r] * d8 * sumi;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] = w == 0 ? v[r] : s[r] + v[r];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float sum = ref_warp_sum<32>(s[r]);
        if (lane == 0 && row0 + r < nrows_x) dst[row0 + r] = sum;
    }
}

static uint32_t lcg_next(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static bool run_shape(int M, int K, int warmup, int iters, double & out_gflops, float & out_max_err) {
    int nblk = K / QK_PQ2_0;
    std::vector<ref_block_pq2_0> h_pq2((size_t) M * nblk);
    std::vector<float> h_x(K);
    std::vector<float> h_y(M, 0.0f), h_y_ref(M, 0.0f);

    uint32_t rng = (uint32_t) (M * 131 + K * 17 + 42);
    for (size_t i = 0; i < h_pq2.size(); ++i) {
        h_pq2[i].d = __float2half(0.02f + 0.08f * ((lcg_next(rng) & 0xFFFFu) / 65535.0f));
        for (int j = 0; j < 32; ++j) h_pq2[i].qs[j] = (uint8_t) (lcg_next(rng) & 0xFFu);
    }
    for (int i = 0; i < K; ++i) {
        h_x[i] = (((lcg_next(rng) & 0xFFFFu) / 65535.0f) - 0.5f) * 2.0f;
    }

    void * d_vx = nullptr;
    void * d_vy = nullptr;
    float * d_x = nullptr;
    float * d_y = nullptr;
    float * d_y_ref = nullptr;

    cudaMalloc(&d_vx, h_pq2.size() * sizeof(ref_block_pq2_0));
    cudaMalloc(&d_vy, (size_t) K * 9 / 8);
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_y, M * sizeof(float));
    cudaMalloc(&d_y_ref, M * sizeof(float));

    cudaMemcpy(d_vx, h_pq2.data(), h_pq2.size() * sizeof(ref_block_pq2_0), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0x7f, M * sizeof(float)); // canary para detectar escrituras incompletas

    ref_quantize_q8_1_pq2<<<(K + 255) / 256, 256>>>(d_x, d_vy, K);
    ref_pq2_0_ordered_kernel<<<(M + 15) / 16, 128>>>(d_vx, d_vy, d_y_ref, K, M, nblk, K / QK8_1);
    launch_pq2_gemv_q8(d_vx, d_vy, d_y, M, K, 0);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
        return false;
    }

    cudaMemcpy(h_y.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y_ref.data(), d_y_ref, M * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        if (!isfinite(h_y[m])) {
            out_max_err = INFINITY;
            cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
            return false;
        }
        float diff = fabsf(h_y[m] - h_y_ref[m]);
        if (diff > max_err) max_err = diff;
    }
    out_max_err = max_err;
    if (max_err > 1e-3f) {
        cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
        return false;
    }

    for (int i = 0; i < warmup; ++i) launch_pq2_gemv_q8(d_vx, d_vy, d_y, M, K, 0);
    cudaDeviceSynchronize();

    cudaEvent_t st, en;
    cudaEventCreate(&st);
    cudaEventCreate(&en);
    cudaEventRecord(st, 0);
    for (int i = 0; i < iters; ++i) launch_pq2_gemv_q8(d_vx, d_vy, d_y, M, K, 0);
    cudaEventRecord(en, 0);
    cudaEventSynchronize(en);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, en);
    double sec = ((double) ms / 1000.0) / iters;
    double flops = 2.0 * (double) M * (double) K;
    out_gflops = (flops / sec) / 1e9;

    cudaEventDestroy(st);
    cudaEventDestroy(en);
    cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
    return true;
}

int main() {
    double gf1 = 0.0, gf2 = 0.0, gf3 = 0.0, gf4 = 0.0;
    float e1 = 0.0f, e2 = 0.0f, e3 = 0.0f, e4 = 0.0f;

    bool ok1 = run_shape(9216, 2560, 8, 50, gf1, e1);
    bool ok2 = run_shape(2560, 9216, 8, 50, gf2, e2);
    bool ok3 = run_shape(2560, 4096, 8, 50, gf3, e3);
    bool ok4 = run_shape(4097, 2560, 2, 10, gf4, e4); // borde M no multiplo de 16

    bool gate = ok1 && ok2 && ok3 && ok4;
    double mean_gf = gate ? (gf1 + gf2 + gf3) / 3.0 : 0.0;
    float max_err = fmaxf(fmaxf(e1, e2), fmaxf(e3, e4));

    printf(
        "{\"quality_gate\": %s, \"metric\": %.4f, \"max_abs_err\": %.6f, "
        "\"gflops_9216x2560\": %.4f, \"gflops_2560x9216\": %.4f, \"gflops_2560x4096\": %.4f}\n",
        gate ? "true" : "false",
        mean_gf,
        max_err,
        gf1,
        gf2,
        gf3
    );
    return gate ? 0 : 1;
}
