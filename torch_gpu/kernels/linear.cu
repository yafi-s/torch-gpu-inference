// Grouped W4A16, SM80+. The storage unit is eight output rows by 128 inputs.
// Each of 32 lanes owns four words of eight nibbles and one shared scale/zero
// per group of four lanes. Adjacent lanes within this group span K.
// See docs/INT4.md for the public checkpoint format and the MMA mapping.
#include <cuda_fp16.h>

using u32 = unsigned;
#define INLINE __device__ __forceinline__

INLINE u32 field_shift(int col) {
    // Physical nibble order 0,2,4,6,1,3,5,7 for both AWQ and our K words.
    return ((col >> 1) + (col & 1) * 4) * 4;
}

INLINE u32 metadata(half scale, u32 zero) {
    // 0x6400 + q is exactly 1024 + q in binary16 for q in [0,15].
    return __half_as_ushort(scale) | ((0x6400u + zero) << 16);
}

extern "C" __global__ void linear_repack(
    const u32* __restrict__ qw, const u32* __restrict__ qz,
    const half* __restrict__ scales, uint4* __restrict__ data,
    u32* __restrict__ meta, int groups, int octets
) {
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (tile >= groups * octets) return;
    int lane = threadIdx.x & 31;
    int row = lane / 4;
    int n8 = tile / groups;
    int g = tile % groups;
    int shift = field_shift(row);
    if ((lane & 3) == 0) {
        int src = g * octets + n8;
        meta[tile * 8 + row] = metadata(scales[src * 8 + row], (qz[src] >> shift) & 15);
    }
    u32 words[4] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int k0 = g * 128 + i * 32 + (lane & 3) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            u32 v = (qw[(k0 + j) * octets + n8] >> shift) & 15;
            words[i] |= v << field_shift(j);
        }
    }
    data[tile * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);
}

// Quantize a bounded chunk of an unpacked output projection. No calibration
// data is needed. Compute ranges in float and round to the stored scale first.
extern "C" __global__ void linear_quantize(
    const half* __restrict__ src, uint4* __restrict__ data,
    u32* __restrict__ meta, int groups, int rows
) {
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (tile >= groups * ((rows + 7) / 8)) return;
    int lane = threadIdx.x & 31;
    int row = (tile / groups) * 8 + lane / 4;
    int base = row * groups * 128 + (tile % groups) * 128 + (lane & 3) * 8;
    float vals[32];
    float low = 0.0f, high = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v = row < rows ? __half2float(src[base + i / 8 * 32 + i % 8]) : 0.0f;
        low = fminf(low, v);
        high = fmaxf(high, v);
        vals[i] = v;
    }
    #pragma unroll
    for (int d = 1; d <= 2; d *= 2) {
        low = fminf(low, __shfl_xor_sync(0xffffffff, low, d, 4));
        high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, d, 4));
    }
    half scale = __float2half_rn(fmaxf((high - low) / 15.0f, 0x1p-24f));
    float s = __half2float(scale);
    int z = min(15, __float2int_rn(-low / s));
    if ((lane & 3) == 0) meta[tile * 8 + lane / 4] = metadata(scale, z);
    u32 words[4] = {};
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = min(15, max(0, __float2int_rn(vals[i] / s) + z));
        words[i / 8] |= u32(q) << field_shift(i % 8);
    }
    data[tile * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);
}

// One thread handles one metadata tile. Only the final five-word tensor
// is allocated. The low four bits of each biased zero hold its exact code.
extern "C" __global__ void linear_compact_meta(
    const u32* __restrict__ src, u32* __restrict__ dst, int count
) {
    int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= count) return;
    u32 zeros = 0;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        u32 a = src[tile * 8 + pair * 2];
        u32 b = src[tile * 8 + pair * 2 + 1];
        dst[tile * 5 + pair] = (a & 0xffffu) | (b << 16);
        zeros |= ((a >> 16) & 15u) << (pair * 8);
        zeros |= ((b >> 16) & 15u) << (pair * 8 + 4);
    }
    dst[tile * 5 + 4] = zeros;
}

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

struct Group {
    u32 scale, zero;
    INLINE explicit Group(u32 info) {
        scale = (info & 0xffff) * 0x10001u;
        zero = (info >> 16) * 0x10001u;
    }
    // Shift a new nibble into each half of the register. Subtracting the
    // biased zero before multiplying preserves even the smallest AWQ scales.
    INLINE u32 pair(u32 bits, int shift) const {
        u32 x = ((bits >> shift) & 0x000f000fu) | 0x64006400u;
        u32 diff, result;
        asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(diff) : "r"(x), "r"(zero));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(result) : "r"(diff), "r"(scale));
        return result;
    }
};

template<bool Compact>
INLINE void expand_weights(
    const uint4* __restrict__ data, const u32* __restrict__ meta,
    uint4* __restrict__ out, int groups, int rows
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = idx / 32;
    int lane = idx & 31;
    int row = (tile / groups) * 8 + lane / 4;
    if (row >= rows) return;
    Group group(read_meta<Compact>(meta, tile, lane / 4));
    uint4 packed = data[idx];
    u32 words[4] = {packed.x, packed.y, packed.z, packed.w};
    int base = row * groups * 16 + (tile % groups) * 16 + (lane & 3);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        u32 q = words[i];
        out[base + i * 4] = make_uint4(group.pair(q, 0), group.pair(q, 4),
                                        group.pair(q, 8), group.pair(q, 12));
    }
}

extern "C" __global__ void linear_expand(
    const uint4* data, const u32* meta, uint4* out, int groups, int rows
) {
    expand_weights<false>(data, meta, out, groups, rows);
}

extern "C" __global__ void linear_expand_compact(
    const uint4* data, const u32* meta, uint4* out, int groups, int rows
) {
    expand_weights<true>(data, meta, out, groups, rows);
}

INLINE void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Compute W @ X.T for 16 output features and up to 8 * B tokens. The implicit
// K permutation is the same on both sides, so every activation load is 128 bit.
// Each warp streams different 128-wide groups. Reduction is local to the CTA.
template<int B, int W, bool SINGLE, bool Compact>
INLINE void project(const uint4* __restrict__ data, const u32* __restrict__ meta,
                    const uint4* __restrict__ x, half* __restrict__ y,
                    int groups, int n, int m) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x / 32;
    int n0 = blockIdx.x * 16;
    int m0 = blockIdx.y * (8 * B);
    int t0 = (n0 / 8) * groups;
    int t1 = n0 + 8 < n ? t0 + groups : t0;
    float sums[B][4] = {};
    int token[B];
    #pragma unroll
    for (int b = 0; b < B; ++b)
        token[b] = SINGLE ? 0 : min(m - 1, m0 + b * 8 + lane / 4);

    for (int g = warp; g < groups; g += W) {
        uint4 a = data[(t0 + g) * 32 + lane];
        uint4 d = data[(t1 + g) * 32 + lane];
        Group lo(read_meta<Compact>(meta, t0 + g, lane / 4));
        Group hi(read_meta<Compact>(meta, t1 + g, lane / 4));
        u32 first[4] = {a.x, a.y, a.z, a.w};
        u32 second[4] = {d.x, d.y, d.z, d.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            u32 p = first[i], q = second[i];
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                uint4 v = x[(token[b] * groups + g) * 16 + 4 * i + (lane & 3)];
                mma(sums[b], lo.pair(p, 0), hi.pair(q, 0),
                    lo.pair(p, 4), hi.pair(q, 4), v.x, v.y);
                mma(sums[b], lo.pair(p, 8), hi.pair(q, 8),
                    lo.pair(p, 12), hi.pair(q, 12), v.z, v.w);
            }
        }
    }

    // Stripe the final reduction over all threads. Store only the first MMA
    // column in the single-token specialization.
    constexpr int C = SINGLE ? 2 : 4;
    constexpr int stride = B * C * 32;
    __shared__ float tmp[W * stride];
    #pragma unroll
    for (int b = 0; b < B; ++b)
        #pragma unroll
        for (int c = 0; c < C; ++c)
            tmp[warp * stride + (b * C + c) * 32 + lane] = sums[b][SINGLE ? c * 2 : c];
    __syncthreads();
    for (int i = threadIdx.x; i < stride; i += W * 32) {
        int part = i / 32;
        int row = n0 + lane / 4 + (SINGLE ? part : (part / 2) & 1) * 8;
        int col = m0 + (lane & 3) * 2 + (SINGLE ? 0 : (part / 4) * 8 + (part & 1));
        if (row < n && col < m) {
            float v = tmp[i];
            #pragma unroll
            for (int w = 1; w < W; ++w) v += tmp[i + w * stride];
            y[col * n + row] = __float2half_rn(v);
        }
    }
}

#define PROJECT_LAYOUT(NAME, B, W, ONE, COMPACT)                         \
extern "C" __global__ void NAME(const uint4* data, const u32* meta,     \
                                const uint4* x, half* y,                 \
                                int groups, int n, int m) {             \
    project<B, W, ONE, COMPACT>(data, meta, x, y, groups, n, m);        \
}
#define PROJECT(NAME, B, W, ONE)                          \
    PROJECT_LAYOUT(NAME, B, W, ONE, false)                \
    PROJECT_LAYOUT(NAME##_compact, B, W, ONE, true)

PROJECT(linear_m1_w4, 1, 4, true)
PROJECT(linear_m1_w8, 1, 8, true)
PROJECT(linear_m8_w4, 1, 4, false)
PROJECT(linear_m8_w8, 1, 8, false)
PROJECT(linear_m16_w4, 2, 4, false)
PROJECT(linear_m16_w8, 2, 8, false)
PROJECT(linear_m32_w4, 4, 4, false)
PROJECT(linear_m32_w8, 4, 8, false)
PROJECT(linear_m32_w2, 4, 2, false)
