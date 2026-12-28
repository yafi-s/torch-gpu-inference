// End-aligned causal attention for gathered 7B KV. Each block owns 64
// queries of one head. Each warp keeps 16 query rows and all of their
// FP32 output accumulators in registers across the assigned key range.
#include <cuda_fp16.h>

#define INLINE __device__ __forceinline__
using u32 = unsigned;
constexpr int T = 64;
constexpr float SCALE = 0.12751743082459868f;  // log2(e) / sqrt(128)
constexpr int VECTORS = 128 / 8;  // 16 bytes per vector

// Rows are 256 bytes. XOR each group of eight rows into the vector
// index so ldmatrix sees eight nonoverlapping sets of four banks.
INLINE u32 address(uint4* tile, int row, int vec) {
    return (u32)__cvta_generic_to_shared(tile + row * VECTORS + (vec ^ (row & 7)));
}

template<int Heads>
INLINE void copy_tile(uint4* tile, const uint4* src, int rows) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = threadIdx.x / 16 + i * 8;
        int vec = threadIdx.x % 16;
        // Zero-fill the tail without forming an out-of-bounds global pointer.
        const uint4* p = src + ((row < rows ? row : 0) * Heads * VECTORS) + vec;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(address(tile, row, vec)), "l"(p), "r"(row < rows ? 16 : 0)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Return four 8x8 matrices. Q and K are in [row,feature] order. For
// Q the second matrix advances the row, for K it advances the feature.
// The transposed V load converts [token,feature] to the MMA B layout.
struct Fragment {
    u32 a, b, c, d;
};

template<bool Transpose = false>
INLINE Fragment load(u32 addr) {
    Fragment f;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f.a), "=r"(f.b), "=r"(f.c), "=r"(f.d) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f.a), "=r"(f.b), "=r"(f.c), "=r"(f.d) : "r"(addr) : "memory");
    }
    return f;
}

struct Acc {
    float x[2][2];
    INLINE void mma(Fragment f, u32 b0, u32 b1) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(x[0][0]), "+f"(x[0][1]), "+f"(x[1][0]), "+f"(x[1][1])
            : "r"(f.a), "r"(f.b), "r"(f.c), "r"(f.d), "r"(b0), "r"(b1));
    }
};

INLINE u32 pack(float a, float b) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(out) : "f"(b), "f"(a));
    return out;
}

INLINE float exp2_fast(float x) {
    float v;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(v) : "f"(x));
    return v;
}

template<bool Split>
INLINE void attend(const uint4* q, const uint4* k, const uint4* v, half2* output,
                   float2* partial, int n, int length) {
    __shared__ uint4 keys[T * VECTORS], values[T * VECTORS];
    const int head = blockIdx.y;
    const int start = blockIdx.x * T;
    const int lane = threadIdx.x % 32;
    const int warp_row = (threadIdx.x / 32) * 16;
    const int row0 = start + warp_row + lane / 4;
    const int prefix = length - n;
    int begin = 0, end = min(length, prefix + start + T);
    if constexpr (Split) {
        // Each shard starts on a key tile. For the long prefixes used
        // here every shard includes a valid key for every active query.
        int tiles = (end + T - 1) / T;
        begin = (tiles * blockIdx.z / gridDim.z) * T;
        end = min(end, int(tiles * (blockIdx.z + 1) / gridDim.z) * T);
    }
    k += (head / 7) * VECTORS;
    v += (head / 7) * VECTORS;

    // Reuse the V buffer to distribute the Q tile once.
    copy_tile<28>(values, q + (start * 28 + head) * VECTORS, n - start);
    copy_tile<4>(keys, k + begin * 4 * VECTORS, end - begin);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    Fragment query[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        query[i] = load(address(values, warp_row + lane % 16, 2 * i + lane / 16));

    Acc out[16] = {};
    float maximum[2] = {-3.402823466e+38F, -3.402823466e+38F};
    // Keep a partial sum per lane and reduce the four lanes just once.
    float sum[2] = {};
    #pragma unroll 1
    for (int base = begin; base < end; base += T) {
        // Wait for K and the previous use of V. The two buffers alternate:
        // V loads overlap QK, then next K loads overlap softmax and PV.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        copy_tile<4>(values, v + base * 4 * VECTORS, end - base);
        Acc score[8] = {};
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                Fragment b = load(address(keys, j * 16 + lane % 8 + (lane / 16) * 8,
                                          2 * d + (lane / 8) % 2));
                score[2*j].mma(query[d], b.a, b.b);
                score[2*j+1].mma(query[d], b.c, b.d);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base + T < end)
            copy_tile<4>(keys, k + (base + T) * 4 * VECTORS, end - base - T);

        if (base + T > prefix + start + 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    #pragma unroll
                    for (int c = 0; c < 2; ++c)
                        if (base + 8*j + 2*(lane % 4) + c > prefix + row0 + 8*r)
                            score[j].x[r][c] = -3.402823466e+38F;
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = maximum[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                m = fmaxf(m, fmaxf(score[j].x[r][0], score[j].x[r][1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            float rescale = exp2_fast((maximum[r] - m) * SCALE);
            maximum[r] = m;
            float total = sum[r] * rescale;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float a = exp2_fast((score[j].x[r][0] - m) * SCALE);
                float b = exp2_fast((score[j].x[r][1] - m) * SCALE);
                score[j].x[r][0] = a;
                score[j].x[r][1] = b;
                total += a + b;
            }
            sum[r] = total;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                out[j].x[r][0] *= rescale;
                out[j].x[r][1] *= rescale;
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            Acc a = score[2*j], b = score[2*j+1];
            Fragment weights = {pack(a.x[0][0], a.x[0][1]), pack(a.x[1][0], a.x[1][1]),
                                pack(b.x[0][0], b.x[0][1]), pack(b.x[1][0], b.x[1][1])};
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                Fragment vals = load<true>(address(values, j*16 + lane % 16, 2*d + lane / 16));
                out[2*d].mma(weights, vals.a, vals.b);
                out[2*d+1].mma(weights, vals.c, vals.d);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float denom = sum[r];
        denom += __shfl_xor_sync(0xffffffff, denom, 1);
        denom += __shfl_xor_sync(0xffffffff, denom, 2);
        int row = row0 + r*8;
        if (row >= n) continue;
        if constexpr (Split) {
            int idx = ((blockIdx.z * n + row) * 28 + head) * 66;
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                partial[idx + d * 4 + lane % 4] = make_float2(out[d].x[r][0], out[d].x[r][1]);
            if ((lane % 4) == 0) partial[idx + 64] = make_float2(maximum[r], denom);
        } else {
            float norm = 1.f / denom;
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                output[(row * 28 + head) * 64 + d * 4 + lane % 4] =
                    __floats2half2_rn(out[d].x[r][0] * norm, out[d].x[r][1] * norm);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void prompt_gqa(const uint4* q, const uint4* k, const uint4* v, half2* out,
                int n, int length) {
    attend<false>(q, k, v, out, nullptr, n, length);
}

extern "C" __global__ __launch_bounds__(128, 2)
void prompt_gqa_split(const uint4* q, const uint4* k, const uint4* v, float2* partial,
                      int n, int length) {
    attend<true>(q, k, v, nullptr, partial, n, length);
}

// One warp merges the partials for a single (query,head) pair. Row
// stride 132 floats keeps the vector loads 16-byte aligned.
extern "C" __global__ void merge_gqa(const float4* partial, half2* output, int n, int splits) {
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    float2 stats[8];
    float4 values[8];
    float maximum = -3.402823466e+38F;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < splits) {
            const float4* p = partial + (i * n * 28 + row) * 33;
            values[i] = p[lane];
            stats[i] = *reinterpret_cast<const float2*>(p + 32);
            maximum = fmaxf(maximum, stats[i].x);
        }
    }
    float4 out = {};
    float denom = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < splits) {
            float u = exp2_fast((stats[i].x - maximum) * SCALE);
            denom += u * stats[i].y;
            out.x += u * values[i].x;
            out.y += u * values[i].y;
            out.z += u * values[i].z;
            out.w += u * values[i].w;
        }
    }
    float norm = 1.f / denom;
    output[row * 64 + lane * 2] = __floats2half2_rn(norm * out.x, norm * out.y);
    output[row * 64 + lane * 2 + 1] = __floats2half2_rn(norm * out.z, norm * out.w);
}
