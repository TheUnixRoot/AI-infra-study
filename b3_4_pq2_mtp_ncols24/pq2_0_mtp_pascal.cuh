// Kernel PQ2_0 + Q8_1 (__dp4a) en Pascal sm_61 para verificacion especulativa MTP (ncols = 2..4).
//
// UNICO ARCHIVO MUTABLE (--target-file) del chatroom B3.4.
// La ruta ncols == 1 (R=2, 49.25 tok/s) y prefill pp512 permanecen congeladas en ggml-cuda.cu.
#pragma once

#ifdef PQ2_MTP_STANDALONE
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif
#ifndef QK8_1
#define QK8_1 32
#endif
#ifndef QK_PQ2_0
#define QK_PQ2_0 128
#endif

struct block_pq2_0 {
    half d;
    uint8_t qs[QK_PQ2_0 / 4];
};
static_assert(sizeof(block_pq2_0) == 34, "block_pq2_0 must be 34 bytes");

struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t * ap = (const int8_t *) &a;
    const int8_t * bp = (const int8_t *) &b;
    return c + ap[0] * bp[0] + ap[1] * bp[1] + ap[2] * bp[2] + ap[3] * bp[3];
#endif
}

template <int width = 32>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(0xffffffff, x, offset, width);
    }
    return x;
}
#endif  // PQ2_MTP_STANDALONE

// Umbral superior de columnas atendidas por esta ruta MTP (minimo 2 lo fija ggml-cuda.cu; maximo fisico 8).
static inline bool pq2_0_mtp_accepts_ncols(const int ncols_dst) {
    return ncols_dst >= 2 && ncols_dst <= 4;
}

template <int ncols>
static __global__ void __launch_bounds__(128) mul_mat_vec_pq2_0_mtp(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
    static_assert(ncols >= 2 && ncols <= 8, "mul_mat_vec_pq2_0_mtp expects 2..8 columns");
    constexpr int R = 4;
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= nrows_x) {
        return;
    }
    const int    nchunk    = ncols_x / QK8_1;
    const size_t col_bytes = (size_t) stride_col_y * sizeof(block_q8_1);
    const size_t ds_off    = (size_t) stride_col_y * QK8_1;
    const char * y         = (const char *) vy;

    float s[R][ncols];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        float v[R][ncols] = {};
        for (int c = 32 * w + lane; c < nchunk; c += 128) {
            uint32_t w0[R], w1[R];
            float    d2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, nrows_x - 1);
                const block_pq2_0 * blk = (const block_pq2_0 *) vx + (int64_t) row * stride_row_x + (c >> 2);
                const uint16_t    * qp  = (const uint16_t *) (blk->qs + (c & 3) * 8);
                d2[r] = __half2float(blk->d);
                w0[r] = (uint32_t) qp[0] | ((uint32_t) qp[1] << 16);
                w1[r] = (uint32_t) qp[2] | ((uint32_t) qp[3] << 16);
            }
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const char * yc = y + j * col_bytes;
                const int4  a0  = *(const int4 *) (yc + c * QK8_1);
                const int4  a1  = *(const int4 *) (yc + c * QK8_1 + 16);
                const half2 ds  = *(const half2 *) (yc + ds_off + c * sizeof(half2));
                const float d8  = __low2float(ds);
                const int   qs  = __half_as_short(__high2half(ds));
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
            const float sum = warp_reduce_sum<WARP_SIZE>(s[r][j]);
            if (lane == 0 && row0 + r < nrows_x) {
                dst[(int64_t) j * stride_col_dst + row0 + r] = sum;
            }
        }
    }
}

static inline void ggml_cuda_launch_pq2_0_mtp(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    constexpr int rows_per_cta = 16;  // 4 warps * R=4
    const dim3 blocks((nrows_x + rows_per_cta - 1) / rows_per_cta);
    const dim3 threads(128);
    switch (ncols_dst) {
        case 2: mul_mat_vec_pq2_0_mtp<2><<<blocks, threads, 0, stream>>>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        case 3: mul_mat_vec_pq2_0_mtp<3><<<blocks, threads, 0, stream>>>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        case 4: mul_mat_vec_pq2_0_mtp<4><<<blocks, threads, 0, stream>>>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        case 5: mul_mat_vec_pq2_0_mtp<5><<<blocks, threads, 0, stream>>>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        case 6: mul_mat_vec_pq2_0_mtp<6><<<blocks, threads, 0, stream>>>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        case 7: mul_mat_vec_pq2_0_mtp<7><<<blocks, threads, 0, stream>>>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        case 8: mul_mat_vec_pq2_0_mtp<8><<<blocks, threads, 0, stream>>>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        default: break;
    }
}
