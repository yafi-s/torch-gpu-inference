// Aligned prompt GEMM for the same [N/8, K/128, 32, 4] packed weight as
// linear.cu. X is matrix A, the packed projection is matrix B. The K order
// in the MMA fragments is identical on both sides.
// Only active output rows are stored. See torch_gpu/prefill_linear.py.
#include <cuda_fp16.h>

using u32 = unsigned;
#define INLINE __device__ __forceinline__

// The compact layout stores four pairs of scale bit patterns, followed
// by eight zero-point nibbles in logical row order. Recover exactly the
// same scale and 1024-biased zero as the original layout in registers.
template<bool Compact>
INLINE u32 read_meta(const u32* meta, int tile, int row) {
    if constexpr (Compact) {
        const u32* p = meta + tile * 5;
        u32 scale = (p[row / 2] >> (16 * (row & 1))) & 0xffffu;
        u32 zero = (p[4] >> (4 * row)) & 15u;
        return scale | ((0x6400u + zero) << 16);
    } else {
        return meta[tile * 8 + row];
    }
}

INLINE u32 dequantize_pair(u32 bits, int shift, u32 zero, u32 scale) {
    u32 biased = ((bits >> shift) & 0x000f000fu) | 0x64006400u;
    u32 d, q;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(biased), "r"(zero));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(q) : "r"(d), "r"(scale));
    return q;
}

// Segment = 0 keeps each dot product in FP32. Experiments with Segment > 0
// periodically flush FP16 tensor-core partials into separate FP32 totals.
template<int Segment>
struct Acc {
    float out[4];
    u32 temp[2];

    INLINE void step(u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
        if constexpr (Segment == 0) {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        } else {
            asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                : "+r"(temp[0]), "+r"(temp[1])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    INLINE void flush() {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            out[i*2] += __half2float(__ushort_as_half(temp[i] & 65535));
            out[i*2+1] += __half2float(__ushort_as_half(temp[i] >> 16));
            temp[i] = 0;
        }
    }
};

template<int M, int W>
INLINE void stage(uint4* dst, const uint4* x, int groups, int g, int rows) {
    // Swizzle the shared layout to [K/32, M, 4] vectors. Each group of
    // eight lanes occupies 32 consecutive words for a conflict-free LDS.128.
    #pragma unroll
    for (int i = 0; i < M * 16 / (32 * W); ++i) {
        int id = threadIdx.x + i * 32 * W;
        // Duplicate the last valid activation for inactive MMA rows. Padded
        // results are discarded and cannot affect any real output row.
        int row = min((id / 4) % M, rows - 1);
        int vec = (id / (4 * M)) * 4 + (id & 3);
        u32 sm = static_cast<u32>(__cvta_generic_to_shared(dst + id));
        const uint4* p = x + (row * groups + g) * 16 + vec;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(p) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int M, int N, int W, int Segment, bool Compact>
INLINE void project_tile(const uint4* __restrict__ data, const u32* __restrict__ meta,
                         const uint4* __restrict__ x, half2* __restrict__ y,
                         int groups, int n, int m) {
    constexpr int B = N / 8;   // output octets per warp
    constexpr int A = M / 16;  // 16-token fragments per warp
    constexpr int SZ = M * 16; // 128-bit activation vectors per K-group
    __shared__ uint4 tile[2][SZ];
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.x * M;
    int n0 = (blockIdx.y * W + threadIdx.x / 32) * N;
    x += m0 * groups * 16;
    int start = (n0 / 8) * groups;
    Acc<Segment> c[A][B] = {};

    stage<M,W>(tile[0], x, groups, 0, m - m0);
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        u32 q[B][4], s[B], z[B];
        #pragma unroll
        for (int v = 0; v < B; ++v) {
            int at = start + v * groups + g;
            uint4 d = data[at * 32 + lane];
            u32 info = read_meta<Compact>(meta, at, lane / 4);
            q[v][0] = d.x;
            q[v][1] = d.y;
            q[v][2] = d.z;
            q[v][3] = d.w;
            s[v] = (info & 65535u) * 0x10001u;
            z[v] = (info >> 16) * 0x10001u;
        }

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (g + 1 < groups) stage<M,W>(tile[(g+1)&1], x, groups, g+1, m - m0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            u32 b[B][4];
            #pragma unroll
            for (int v = 0; v < B; ++v)
                #pragma unroll
                for (int p = 0; p < 4; ++p)
                    b[v][p] = dequantize_pair(q[v][i], p * 4, z[v], s[v]);

            #pragma unroll
            for (int u = 0; u < A; ++u) {
                const uint4* src = tile[g&1] + i * M * 4 + u * 64 + lane;
                uint4 a = src[0], d = src[32];
                #pragma unroll
                for (int v = 0; v < B; ++v) {
                    c[u][v].step(a.x,d.x,a.y,d.y,b[v][0],b[v][1]);
                    c[u][v].step(a.z,d.z,a.w,d.w,b[v][2],b[v][3]);
                }
                if constexpr (Segment > 0) {
                    // The tile loop is fully unrolled; this condition vanishes
                    // at compile time for all supported segment lengths.
                    if ((i + 1) % (Segment / 32) == 0) {
                        #pragma unroll
                        for (int v = 0; v < B; ++v) c[u][v].flush();
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int u = 0; u < A; ++u)
        #pragma unroll
        for (int v = 0; v < B; ++v)
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                int row = m0 + u * 16 + t * 8 + lane / 4;
                int col = n0 / 2 + v * 4 + (lane & 3);
                if (row < m) {
                    y[row * (n / 2) + col] =
                        __floats2half2_rn(c[u][v].out[t*2], c[u][v].out[t*2+1]);
                }
            }
}

#define LAUNCH_LAYOUT(NAME, M, N, W, S, COMPACT)                                \
extern "C" __global__ __launch_bounds__(W*32) void NAME(                       \
    const uint4* data, const u32* meta, const uint4* x, half2* y,              \
    int groups, int n, int m) {                                                \
    project_tile<M,N,W,S,COMPACT>(data, meta, x, y, groups, n, m);             \
}
#define LAUNCH(M,N,W,S)                                                           \
    LAUNCH_LAYOUT(prefill_##M##_##N##_##W##_##S, M, N, W, S, false)              \
    LAUNCH_LAYOUT(prefill_##M##_##N##_##W##_##S##_compact, M, N, W, S, true)

LAUNCH(16,16,4,0)
LAUNCH(32,16,4,0)
LAUNCH(32,32,4,0)
LAUNCH(64,32,4,0)
LAUNCH(16,16,4,32)
LAUNCH(32,16,4,32)
LAUNCH(32,32,4,32)
LAUNCH(64,32,4,32)
LAUNCH(16,16,4,64)
LAUNCH(32,16,4,64)
LAUNCH(32,32,4,64)
LAUNCH(64,32,4,64)
LAUNCH(16,16,4,128)
LAUNCH(32,16,4,128)
LAUNCH(32,32,4,128)
LAUNCH(64,32,4,128)
