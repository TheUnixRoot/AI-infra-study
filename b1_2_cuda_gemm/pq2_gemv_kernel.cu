#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define QK8_1 32
#define QK_PQ2_0 128

struct block_pq2_0 {
    half d;
    uint8_t qs[QK_PQ2_0 / 4];
};
static_assert(sizeof(block_pq2_0) == 34, "block_pq2_0 must be 34 bytes");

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

// Baseline: ArtyomITA / PrismML Pascal mul_mat_vec_pq2_0_ordered<1>
// - vx: [M, K / 128] block_pq2_0 (34 B por bloque: half d + 32 B qs)
// - vy: layout GGML_CUDA_Q8_1_PQ2 (K bytes int8 qs permutados por 16, seguido de (K / 32) half2 (d8, int16 qs_sum))
// - dst: [M] float
__global__ void __launch_bounds__(128) mul_mat_vec_pq2_0_ordered_kernel(
    const void * __restrict__ vx,
    const void * __restrict__ vy,
    float * __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int stride_col_y
) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= nrows_x) {
        return;
    }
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
                const block_pq2_0 * blk = (const block_pq2_0 *) vx + (int64_t) row * stride_row_x + (c >> 2);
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
                sumi = ggml_cuda_dp4a((int) ((w0[r] >> 0) & 0x03030303u), a0.x, sumi);
                sumi = ggml_cuda_dp4a((int) ((w0[r] >> 2) & 0x03030303u), a0.y, sumi);
                sumi = ggml_cuda_dp4a((int) ((w0[r] >> 4) & 0x03030303u), a0.z, sumi);
                sumi = ggml_cuda_dp4a((int) ((w0[r] >> 6) & 0x03030303u), a0.w, sumi);
                sumi = ggml_cuda_dp4a((int) ((w1[r] >> 0) & 0x03030303u), a1.x, sumi);
                sumi = ggml_cuda_dp4a((int) ((w1[r] >> 2) & 0x03030303u), a1.y, sumi);
                sumi = ggml_cuda_dp4a((int) ((w1[r] >> 4) & 0x03030303u), a1.z, sumi);
                sumi = ggml_cuda_dp4a((int) ((w1[r] >> 6) & 0x03030303u), a1.w, sumi);
                sumi -= qs;
                v[r] += d2[r] * d8 * sumi;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s[r] = w == 0 ? v[r] : s[r] + v[r];
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float sum = warp_reduce_sum<32>(s[r]);
        if (lane == 0 && row0 + r < nrows_x) {
            dst[row0 + r] = sum;
        }
    }
}

extern "C" void launch_pq2_gemv_q8(
    const void * vx,
    const void * vy,
    float * dst,
    int M,
    int K,
    cudaStream_t stream
) {
    const int blocks = (M + 15) / 16;
    const int threads = 128;
    mul_mat_vec_pq2_0_ordered_kernel<<<blocks, threads, 0, stream>>>(
        vx, vy, dst, K, M, K / QK_PQ2_0, K / QK8_1
    );
}
