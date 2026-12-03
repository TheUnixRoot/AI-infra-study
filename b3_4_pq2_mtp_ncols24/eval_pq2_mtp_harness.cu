#define PQ2_MTP_STANDALONE 1
#include "pq2_0_mtp_pascal.cuh"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

template <int width = 32>
static __device__ __forceinline__ int ref_warp_sum_i(int x) {
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) {
        x += __shfl_down_sync(0xffffffff, x, off, width);
    }
    return x;
}

template <int width = 32>
static __device__ __forceinline__ float ref_warp_max(float x) {
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) {
        x = fmaxf(x, __shfl_down_sync(0xffffffff, x, off, width));
    }
    return x;
}

static __global__ void ref_quantize_q8_1_pq2_cols(
        const float * __restrict__ x, void * __restrict__ vy, int K, int ncols, int stride_col_y) {
    const int col = blockIdx.y;
    const int i0 = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= ncols || i0 >= K) {
        return;
    }
    const int kb = i0 / QK8_1;
    const int e = i0 % QK8_1;
    const float xi = x[(size_t) col * K + i0];
    const float amax = ref_warp_max<QK8_1>(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    char * ycol = (char *) vy + (size_t) col * stride_col_y * sizeof(block_q8_1);
    ((int8_t *) ycol)[kb * QK8_1 + (e / 16) * 16 + (e % 4) * 4 + (e % 16) / 4] = q;
    const int isum = ref_warp_sum_i<QK8_1>((int) q);
    if (e == 0) {
        half2 * ds = (half2 *) (ycol + (size_t) stride_col_y * QK8_1) + kb;
        *ds = __halves2half2(__float2half(d), __short_as_half((short) isum));
    }
}

template <int ncols>
static __global__ void __launch_bounds__(128) ref_pq2_0_mtp_kernel(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        int ncols_x, int nrows_x, int stride_row_x, int stride_col_y, int stride_col_dst) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= nrows_x) {
        return;
    }
    const int nchunk = ncols_x / QK8_1;
    const size_t col_bytes = (size_t) stride_col_y * sizeof(block_q8_1);
    const size_t ds_off = (size_t) stride_col_y * QK8_1;
    const char * y = (const char *) vy;

    float s[R][ncols];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        float v[R][ncols] = {};
        for (int c = 32 * w + lane; c < nchunk; c += 128) {
            uint32_t w0[R], w1[R];
            float d2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, nrows_x - 1);
                const block_pq2_0 * blk = (const block_pq2_0 *) vx + (int64_t) row * stride_row_x + (c >> 2);
                const uint16_t * qp = (const uint16_t *) (blk->qs + (c & 3) * 8);
                d2[r] = __half2float(blk->d);
                w0[r] = (uint32_t) qp[0] | ((uint32_t) qp[1] << 16);
                w1[r] = (uint32_t) qp[2] | ((uint32_t) qp[3] << 16);
            }
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const char * yc = y + j * col_bytes;
                const int4 a0 = *(const int4 *) (yc + c * QK8_1);
                const int4 a1 = *(const int4 *) (yc + c * QK8_1 + 16);
                const half2 ds = *(const half2 *) (yc + ds_off + c * sizeof(half2));
                const float d8 = __low2float(ds);
                const int qs = __half_as_short(__high2half(ds));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int sumi = 0;
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 0) & 0x03030303u), a0.x, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 2) & 0x03030303u), a0.y, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 4) & 0x03030303u), a0.z, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 6) & 0x03030303u), a0.w, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 0) & 0x03030303u), a1.x, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 2) & 0x03030303u), a1.y, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 4) & 0x03030303u), a1.z, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 6) & 0x03030303u), a1.w, sumi);
                    sumi -= qs;
                    v[r][j] += d2[r] * d8 * sumi;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                s[r][j] = w == 0 ? v[r][j] : s[r][j] + v[r][j];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float sum = warp_reduce_sum<32>(s[r][j]);
            if (lane == 0 && row0 + r < nrows_x) {
                dst[(int64_t) j * stride_col_dst + row0 + r] = sum;
            }
        }
    }
}

static uint32_t lcg_next(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

template <int ncols>
static bool run_shape_cols(int M, int K, int warmup, int iters, double & out_gflops, float & out_max_err) {
    if (!pq2_0_mtp_accepts_ncols(ncols)) {
        return false;
    }
    const int nblk = K / QK_PQ2_0;
    const int stride_col_y = K / QK8_1;
    const size_t y_bytes = (size_t) ncols * stride_col_y * sizeof(block_q8_1);
    const size_t dst_elems = (size_t) ncols * M;

    std::vector<block_pq2_0> h_pq2((size_t) M * nblk);
    std::vector<float> h_x((size_t) ncols * K);
    std::vector<float> h_y(dst_elems, 0.0f), h_y_ref(dst_elems, 0.0f);

    uint32_t rng = (uint32_t) (M * 131 + K * 17 + ncols * 7 + 42);
    for (size_t i = 0; i < h_pq2.size(); ++i) {
        h_pq2[i].d = __float2half(0.02f + 0.08f * ((lcg_next(rng) & 0xFFFFu) / 65535.0f));
        for (int j = 0; j < 32; ++j) {
            h_pq2[i].qs[j] = (uint8_t) (lcg_next(rng) & 0xFFu);
        }
    }
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = (((lcg_next(rng) & 0xFFFFu) / 65535.0f) - 0.5f) * 2.0f;
    }

    void * d_vx = nullptr;
    void * d_vy = nullptr;
    float * d_x = nullptr;
    float * d_y = nullptr;
    float * d_y_ref = nullptr;

    cudaMalloc(&d_vx, h_pq2.size() * sizeof(block_pq2_0));
    cudaMalloc(&d_vy, y_bytes);
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, dst_elems * sizeof(float));
    cudaMalloc(&d_y_ref, dst_elems * sizeof(float));

    cudaMemcpy(d_vx, h_pq2.data(), h_pq2.size() * sizeof(block_pq2_0), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0x7f, dst_elems * sizeof(float));

    dim3 q_grid((K + 255) / 256, ncols, 1);
    ref_quantize_q8_1_pq2_cols<<<q_grid, 256>>>(d_x, d_vy, K, ncols, stride_col_y);
    ref_pq2_0_mtp_kernel<ncols><<<(M + 15) / 16, 128>>>(d_vx, d_vy, d_y_ref, K, M, nblk, stride_col_y, M);
    ggml_cuda_launch_pq2_0_mtp(d_vx, d_vy, d_y, K, M, ncols, nblk, stride_col_y, M, 0);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error ncols=%d (%dx%d): %s\n", ncols, M, K, cudaGetErrorString(err));
        cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
        return false;
    }

    cudaMemcpy(h_y.data(), d_y, dst_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y_ref.data(), d_y_ref, dst_elems * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t idx = 0; idx < dst_elems; ++idx) {
        if (!isfinite(h_y[idx])) {
            out_max_err = INFINITY;
            cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
            return false;
        }
        float diff = fabsf(h_y[idx] - h_y_ref[idx]);
        if (diff > max_err) {
            max_err = diff;
        }
    }
    out_max_err = max_err;
    if (max_err > 1e-3f) {
        cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
        return false;
    }

    for (int i = 0; i < warmup; ++i) {
        ggml_cuda_launch_pq2_0_mtp(d_vx, d_vy, d_y, K, M, ncols, nblk, stride_col_y, M, 0);
    }
    cudaDeviceSynchronize();

    cudaEvent_t st, en;
    cudaEventCreate(&st);
    cudaEventCreate(&en);
    cudaEventRecord(st, 0);
    for (int i = 0; i < iters; ++i) {
        ggml_cuda_launch_pq2_0_mtp(d_vx, d_vy, d_y, K, M, ncols, nblk, stride_col_y, M, 0);
    }
    cudaEventRecord(en, 0);
    cudaEventSynchronize(en);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, en);
    const double sec = ((double) ms / 1000.0) / iters;
    const double flops = 2.0 * (double) M * (double) K * (double) ncols;
    out_gflops = (flops / sec) / 1e9;

    cudaEventDestroy(st);
    cudaEventDestroy(en);
    cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_ref);
    return true;
}

template <int ncols>
static bool bench_col_suite(double & mean_gf, float & max_err) {
    double g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0;
    float e1 = 0.0f, e2 = 0.0f, e3 = 0.0f, e4 = 0.0f;
    const bool ok1 = run_shape_cols<ncols>(9216, 2560, 6, 40, g1, e1);
    const bool ok2 = run_shape_cols<ncols>(2560, 9216, 6, 40, g2, e2);
    const bool ok3 = run_shape_cols<ncols>(2560, 4096, 6, 40, g3, e3);
    const bool ok4 = run_shape_cols<ncols>(4097, 2560, 2, 10, g4, e4);
    mean_gf = (ok1 && ok2 && ok3 && ok4) ? (g1 + g2 + g3) / 3.0 : 0.0;
    max_err = fmaxf(fmaxf(e1, e2), fmaxf(e3, e4));
    return ok1 && ok2 && ok3 && ok4;
}

int main() {
    double g2 = 0.0, g3 = 0.0, g4 = 0.0;
    float e2 = 0.0f, e3 = 0.0f, e4 = 0.0f;
    const bool ok2 = bench_col_suite<2>(g2, e2);
    const bool ok3 = bench_col_suite<3>(g3, e3);
    const bool ok4 = bench_col_suite<4>(g4, e4);
    const bool gate = ok2 && ok3 && ok4;
    const float max_err = fmaxf(fmaxf(e2, e3), e4);
    printf(
        "{\"quality_gate\": %s, \"max_abs_err\": %.6f, "
        "\"microbench_ncols2_gflops\": %.4f, \"microbench_ncols3_gflops\": %.4f, \"microbench_ncols4_gflops\": %.4f}\n",
        gate ? "true" : "false",
        max_err,
        g2,
        g3,
        g4
    );
    return gate ? 0 : 1;
}
