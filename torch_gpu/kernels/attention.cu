// Paged causal decode for SM80+. Each MMA warp reads a 16-token tile once
// for up to 8 query heads. No sequence-sized matrix of scores or K/V copies.
#include <cuda_fp16.h>

using byte = unsigned char;
using index_t = unsigned long long;
constexpr unsigned MASK = 0xffffffffu;
constexpr float EMPTY = -3.402823466e38f;

#define DEVICE __device__ __forceinline__

DEVICE unsigned pair_bits(half x, half y) {
    return unsigned(__half_as_ushort(x)) | (unsigned(__half_as_ushort(y)) << 16);
}

DEVICE unsigned pack(float x, float y) {
    return pair_bits(__float2half_rn(x), __float2half_rn(y));
}

// The exact convex combination is bounded by the largest representable
// input. Rounding MMA weights to FP16 can overshoot by one output ULP.
DEVICE unsigned result_pair(float x, float y) {
    return pack(fmaxf(-65504.f, fminf(65504.f, x)), fmaxf(-65504.f, fminf(65504.f, y)));
}

// A packet stores (d,d+1,d+8,d+9), where d = 16*chunk + 2*(lane%4).
// Successive lanes within a 4-lane group cover the 16 channels of a chunk.
// Successive groups cover successive tokens, making whole warp loads contiguous.
template<int D>
DEVICE index_t packet_index(index_t tile_head, int token, int chunk, int col) {
    return ((tile_head * (D / 16) + chunk) * 16 + token) * 4 + col;
}

template<int B>
DEVICE unsigned quant(half h, float inv) {
    constexpr int limit = (1 << (B - 1)) - 1;
    int x = __float2int_rn(__half2float(h) * inv);
    return unsigned(max(-limit, min(x, limit))) & ((1u << B) - 1);
}

template<int D, int B>
DEVICE void save_packet(half a, half b, half c, half d, byte* dst, float* scales,
                        index_t idx, index_t row, int channel) {
    if constexpr (B == 16) {
        reinterpret_cast<uint2*>(dst)[idx] = make_uint2(pair_bits(a,b), pair_bits(c,d));
    } else {
        constexpr int width = D / 4;  // one independent (half-)warp per KV row
        constexpr int limit = (1 << (B - 1)) - 1;
        float peak = fmaxf(fmaxf(fabsf(__half2float(a)), fabsf(__half2float(b))),
                           fmaxf(fabsf(__half2float(c)), fabsf(__half2float(d))));
        // The last warp may contain only its first 16 lanes.
        const unsigned mask = width == 32 ? MASK :
            ((threadIdx.x & 16) ? 0xffff0000u : 0xffffu);
        #pragma unroll
        for (int delta = width / 2; delta; delta >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(mask, peak, delta, width));
        if (!channel) scales[row] = peak / float(limit);
        float inv = peak > 0.f ? float(limit) / peak : 0.f;
        unsigned bits = quant<B>(a,inv) | (quant<B>(b,inv) << B)
                      | (quant<B>(c,inv) << (2*B)) | (quant<B>(d,inv) << (3*B));
        if constexpr (B == 8) reinterpret_cast<unsigned*>(dst)[idx] = bits;
        else reinterpret_cast<unsigned short*>(dst)[idx] = (unsigned short)bits;
    }
}

template<int B, int I>
DEVICE float unpack(unsigned bits, float scale) {
    // Sign-extend each two's complement field, including packed INT4.
    return float(int(bits << (32 - B*(I+1))) >> (32-B)) * scale;
}

template<int B>
DEVICE uint2 load_packet(const byte* src, index_t idx, float scale) {
    if constexpr (B == 16) {
        return reinterpret_cast<const uint2*>(src)[idx];
    } else {
        unsigned bits;
        if constexpr (B == 8) bits = reinterpret_cast<const unsigned*>(src)[idx];
        else bits = reinterpret_cast<const unsigned short*>(src)[idx];
        return make_uint2(pack(unpack<B,0>(bits,scale), unpack<B,1>(bits,scale)),
                          pack(unpack<B,2>(bits,scale), unpack<B,3>(bits,scale)));
    }
}

// K projection biases in Qwen can be hundreds of times larger than the
// token-dependent residual. Compute their position-dependent trajectory from
// the shared RoPE table and the existing bias tensor, not a second KV cache.
// Do this at *logical* positions. Physical slots move when prefixes are reused.
template<int D>
DEVICE half2 key_center(const half* bias, const float* trig, int channel) {
    int j = channel % (D/2);
    float2 a = __half22float2(*reinterpret_cast<const half2*>(bias+j));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(bias+j+D/2));
    float2 cs = *reinterpret_cast<const float2*>(trig+j);
    float2 sn = *reinterpret_cast<const float2*>(trig+j+D/2);
    if (channel < D/2)
        return __floats2half2_rn(a.x*cs.x-b.x*sn.x, a.y*cs.y-b.y*sn.y);
    return __floats2half2_rn(a.x*sn.x+b.x*cs.x, a.y*sn.y+b.y*cs.y);
}

template<int D>
DEVICE uint2 restore(uint2 packet, const half* bias, const float* trig, int channel) {
    half2 a = __hadd2(*reinterpret_cast<const half2*>(&packet.x),key_center<D>(bias,trig,channel));
    half2 b = __hadd2(*reinterpret_cast<const half2*>(&packet.y),key_center<D>(bias,trig,channel+8));
    return make_uint2(pair_bits(a.x,a.y),pair_bits(b.x,b.y));
}

template<int D, int B, bool Center = false>
DEVICE void store_rows(const half* key, const half* val, const int* slots,
                       byte* k, byte* v, float* ks, float* vs,
                       int n, int heads, int capacity, const half* bias = nullptr,
                       const float* trig = nullptr, const int* positions = nullptr,
                       int maxpos = 0) {
    index_t tid = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int channel = tid % (D / 4), row = int(tid / (D / 4));
    int token = row / heads;
    if (token >= n) return;
    int slot = slots[token];
    if (unsigned(slot) >= unsigned(capacity)) return;
    index_t tile = index_t(slot / 16) * heads + row % heads;
    int local = slot & 15;
    int chunk = channel >> 2, col = channel & 3;
    index_t idx = packet_index<D>(tile, local, chunk, col);
    index_t src = index_t(row) * D + 16*chunk + 2*col;
    half2 a = __halves2half2(key[src],key[src+1]);
    half2 b = __halves2half2(key[src+8],key[src+9]);
    if constexpr (Center) {
        int pos = positions[token];
        if (unsigned(pos) >= unsigned(maxpos)) return;
        const half* bh = bias+(row%heads)*D;
        const float* angle = trig+index_t(pos)*D;
        a = __hsub2(a,key_center<D>(bh,angle,16*chunk+2*col));
        b = __hsub2(b,key_center<D>(bh,angle,16*chunk+2*col+8));
    }
    save_packet<D,B>(a.x,a.y,b.x,b.y, k, ks, idx, tile*16+local, channel);
    val += src;
    save_packet<D,B>(val[0],val[1],val[8],val[9], v, vs, idx, tile*16+local, channel);
}

template<int D, int B, bool Center = false>
DEVICE void gather_rows(const byte* k, const byte* v, const float* ks, const float* vs,
                        const int* table, unsigned* key, unsigned* val, int n, int heads,
                        int pages, int shift, const half* bias = nullptr,
                        const float* trig = nullptr) {
    index_t tid = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int channel = tid % (D / 4), row = int(tid / (D / 4));
    int token = row / heads;
    if (token >= n) return;
    int page = table[token >> (4+shift)];
    int chunk = channel >> 2, col = channel & 3;
    uint2 a = make_uint2(0,0), b = make_uint2(0,0);
    if (unsigned(page) < unsigned(pages)) {
        int physical = (page << shift) + ((token >> 4) & shift);
        index_t tile = index_t(physical) * heads + row % heads;
        int local = token & 15;
        index_t idx = packet_index<D>(tile, local, chunk, col);
        a = load_packet<B>(k, idx, B == 16 ? 1.f : ks[tile*16+local]);
        if constexpr (Center)
            a = restore<D>(a,bias+(row%heads)*D,trig+index_t(token)*D,16*chunk+2*col);
        b = load_packet<B>(v, idx, B == 16 ? 1.f : vs[tile*16+local]);
    }
    index_t dst = index_t(row) * (D/2) + 8*chunk + col;
    key[dst] = a.x; key[dst+4] = a.y;
    val[dst] = b.x; val[dst+4] = b.y;
}

// Tensor Core primitives. For K*Q^T, rows are tokens and columns are heads.
// For V^T*P, rows are channels and columns are the same heads.
DEVICE unsigned transpose8(unsigned x) {
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

DEVICE void mma(float4& acc, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVICE float column_max(float x) {
    #pragma unroll
    for (int delta = 16; delta >= 4; delta >>= 1)
        x = fmaxf(x, __shfl_xor_sync(MASK, x, delta));
    return x;
}

DEVICE float column_sum(float x) {
    #pragma unroll
    for (int delta = 16; delta >= 4; delta >>= 1)
        x += __shfl_xor_sync(MASK, x, delta);
    return x;
}

template<int D, int B, bool Center = false>
DEVICE void attend(const half* q, const byte* k, const byte* v, const float* ks,
                   const float* vs, const int* table, const int* lengths, unsigned* out,
                   float* partial, float2* stats, int heads, int ratio, int blocks,
                   int pages, int shift, int parts, const half* bias = nullptr,
                   const float* trig = nullptr, int maxpos = 0) {
    int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
    int batch = blockIdx.y;
    int part = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int chunks = (ratio + 7) >> 3;
    int kv = blockIdx.z / chunks, first = (blockIdx.z % chunks) * 8;
    int active = min(8, ratio - first);
    index_t base_head = (index_t(batch) * heads + kv) * ratio + first;
    int len = min(max(lengths[batch], 0), blocks << (4+shift));
    if constexpr (Center) len = min(len,maxpos);
    int tiles = (len + 15) >> 4;  // capacity is a multiple of 16
    int span = (tiles + parts - 1) / parts;
    int start = part * span, stop = min(tiles, start + span);
    // Each column lane owns two heads. A missing split requires no partial read.
    if (parts > 1 && start >= stop) {
        if (r == 0) {
            if (2*c < active) stats[(base_head + 2*c)*parts + part] = make_float2(EMPTY,0.f);
            if (2*c+1 < active) stats[(base_head + 2*c+1)*parts + part] = make_float2(EMPTY,0.f);
        }
        return;
    }

    constexpr int N = D / 16;
    constexpr float scale = D == 64 ? 0.125f : 0.08838834764831844f;
    uint2 query[N];
    float4 acc[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        query[i] = make_uint2(0,0);
        if (r < active) {
            const half* p = q + (base_head+r)*D + 16*i + 2*c;
            query[i] = make_uint2(pair_bits(p[0],p[1]), pair_bits(p[8],p[9]));
        }
        acc[i] = make_float4(0,0,0,0);
    }
    float mx = EMPTY, my = EMPTY, sx = 0.f, sy = 0.f;
    for (int t = start; t < stop; ++t) {
        int page = table[index_t(batch)*blocks + (t >> shift)];
        if (unsigned(page) >= unsigned(pages)) continue;
        int physical = (page << shift) + (t & shift);
        index_t tile = index_t(physical)*heads + kv;
        bool lo = t*16 + r < len, hi = t*16 + r + 8 < len;
        // Predication matters for the last tile. Even multiplying an unwritten
        // FP16 value by a masked zero could propagate a NaN into the output.
        float kl = (B != 16 && lo) ? ks[tile*16+r] : 1.f;
        float kh = (B != 16 && hi) ? ks[tile*16+r+8] : 1.f;
        float vl = (B != 16 && lo) ? vs[tile*16+r] : 1.f;
        float vh = (B != 16 && hi) ? vs[tile*16+r+8] : 1.f;
        float4 z = make_float4(0,0,0,0);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            index_t idx = packet_index<D>(tile, r, i, c);
            uint2 a = lo ? load_packet<B>(k,idx,B == 4 && !Center ? 1.f : kl) : make_uint2(0,0);
            uint2 b = hi ? load_packet<B>(k,idx+32,B == 4 && !Center ? 1.f : kh) : make_uint2(0,0);
            if constexpr (Center) {
                const half* bh = bias+kv*D;
                if (lo) a=restore<D>(a,bh,trig+index_t(t*16+r)*D,16*i+2*c);
                if (hi) b=restore<D>(b,bh,trig+index_t(t*16+r+8)*D,16*i+2*c);
            }
            mma(z, a.x,b.x,a.y,b.y, query[i].x,query[i].y);
        }

        // INT4 codes are exactly representable in FP16. Factor each scale
        // out of the channel loop: K scales the FP32 dot, V the softmax
        // numerator. The denominator must always use the unscaled weights.
        if constexpr (B == 4 && !Center) {
            z.x *= kl; z.y *= kl; z.z *= kh; z.w *= kh;
        }
        z.x = lo ? z.x * scale : EMPTY; z.y = lo ? z.y * scale : EMPTY;
        z.z = hi ? z.z * scale : EMPTY; z.w = hi ? z.w * scale : EMPTY;
        float nx = fmaxf(mx, column_max(fmaxf(z.x,z.z)));
        float ny = fmaxf(my, column_max(fmaxf(z.y,z.w)));
        float rx = __expf(mx-nx), ry = __expf(my-ny);
        float px = __expf(z.x-nx), py = __expf(z.y-ny);
        float pz = __expf(z.z-nx), pw = __expf(z.w-ny);
        sx = sx*rx + column_sum(px+pz);
        sy = sy*ry + column_sum(py+pw);
        mx = nx; my = ny;
        if constexpr (B == 4) {
            px *= vl; py *= vl; pz *= vh; pw *= vh;
        }
        unsigned p0 = transpose8(pack(px,py)), p1 = transpose8(pack(pz,pw));
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            index_t idx = packet_index<D>(tile, r, i, c);
            uint2 a = lo ? load_packet<B>(v,idx,B == 4 ? 1.f : vl) : make_uint2(0,0);
            uint2 b = hi ? load_packet<B>(v,idx+32,B == 4 ? 1.f : vh) : make_uint2(0,0);
            acc[i].x *= rx; acc[i].y *= ry; acc[i].z *= rx; acc[i].w *= ry;
            mma(acc[i], transpose8(a.x),transpose8(a.y),transpose8(b.x),transpose8(b.y),
                p0,p1);
        }
    }

    if (parts == 1) {
        float ix = sx > 0.f ? 1.f/sx : 0.f, iy = sy > 0.f ? 1.f/sy : 0.f;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            unsigned a = transpose8(result_pair(acc[i].x*ix,acc[i].y*iy));
            unsigned b = transpose8(result_pair(acc[i].z*ix,acc[i].w*iy));
            if (r < active) {
                index_t dst = (base_head+r)*(D/2) + 8*i + c;
                out[dst] = a; out[dst+4] = b;
            }
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (2*c+j >= active) continue;
        index_t row = (base_head + 2*c+j)*parts + part;
        if (r == 0) stats[row] = make_float2(j ? my : mx, j ? sy : sx);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            index_t dst = row * D + i*16 + r;
            partial[dst] = j ? acc[i].y : acc[i].x;
            partial[dst+8] = j ? acc[i].w : acc[i].z;
        }
    }
}

// One CTA per query head. Recombine the independent normalization frames in
// FP32. Inactive partitions have zero denominator and no initialized payload.
template<int D>
DEVICE void merge(const float* partial, const float2* stats, unsigned* out, int parts) {
    __shared__ float weights[128];
    __shared__ float sums[4][D];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    index_t head = index_t(blockIdx.y)*gridDim.x + blockIdx.x;
    if (!warp) {
        float2 state[4];
        float peak = EMPTY;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int p = i*32+lane;
            state[i] = p < parts ? stats[head*parts+p] : make_float2(EMPTY,0.f);
            peak = fmaxf(peak, state[i].x);
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(MASK,peak,d));
        float denom = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float w = state[i].y > 0.f ? __expf(state[i].x-peak) : 0.f;
            denom += w * state[i].y;
            state[i].x = w;
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) denom += __shfl_xor_sync(MASK,denom,d);
        float inv = denom > 0.f ? 1.f/denom : 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) weights[i*32+lane] = state[i].x * inv;
    }
    __syncthreads();
    constexpr int W = D / 32;
    float a[W] = {};
    for (int p = warp; p < parts; p += 4) {
        float w = weights[p];
        if (w == 0.f) continue;
        index_t idx = (head*parts+p)*D + lane;
        #pragma unroll
        for (int i = 0; i < W; ++i)
            a[i] = fmaf(partial[idx+i*32], w, a[i]);
    }
    #pragma unroll
    for (int i = 0; i < W; ++i) sums[warp][lane+i*32] = a[i];
    __syncthreads();
    if (threadIdx.x < D/2) {
        float x = 0.f, y = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x += sums[i][threadIdx.x*2]; y += sums[i][threadIdx.x*2+1];
        }
        out[head*(D/2) + threadIdx.x] = result_pair(x,y);
    }
}

#define CACHE_KERNELS(D,B)                                                                  \
extern "C" __global__ void store_##D##_##B(                                                 \
        const half* key, const half* val, const int* slots, byte* k, byte* v,                \
        float* ks, float* vs, int n, int heads, int capacity) {                              \
    store_rows<D,B>(key,val,slots,k,v,ks,vs,n,heads,capacity);                               \
}                                                                                            \
extern "C" __global__ void gather_##D##_##B(                                                \
        const byte* k, const byte* v, const float* ks, const float* vs, const int* table,     \
        unsigned* key, unsigned* val, int n, int heads, int pages, int shift) {               \
    gather_rows<D,B>(k,v,ks,vs,table,key,val,n,heads,pages,shift);                           \
}                                                                                            \
extern "C" __global__ void attend_##D##_##B(                                                \
        const half* q, const byte* k, const byte* v, const float* ks, const float* vs,        \
        const int* table, const int* lengths, unsigned* out, float* partial, float2* stats,   \
        int heads, int ratio, int blocks, int pages, int shift, int parts) {                 \
    attend<D,B>(q,k,v,ks,vs,table,lengths,out,partial,stats,heads,ratio,blocks,pages,shift,parts); \
}

CACHE_KERNELS(64,16)
CACHE_KERNELS(64,8)
CACHE_KERNELS(64,4)
CACHE_KERNELS(128,16)
CACHE_KERNELS(128,8)
CACHE_KERNELS(128,4)

#define ROTATED_KERNELS(D,B)                                                                 \
extern "C" __global__ void store_##D##_##B##_rot(                                              \
        const half* key, const half* val, const int* slots, byte* k, byte* v,                  \
        float* ks, float* vs, int n, int heads, int capacity, const half* bias,                 \
        const float* trig, const int* pos, int limit) {                                       \
    store_rows<D,B,true>(key,val,slots,k,v,ks,vs,n,heads,capacity,bias,trig,pos,limit);         \
}                                                                                             \
extern "C" __global__ void gather_##D##_##B##_rot(                                            \
        const byte* k, const byte* v, const float* ks, const float* vs, const int* table,      \
        unsigned* key, unsigned* val, int n, int heads, int pages, int shift,                  \
        const half* bias, const float* trig) {                                                \
    gather_rows<D,B,true>(k,v,ks,vs,table,key,val,n,heads,pages,shift,bias,trig);             \
}                                                                                             \
extern "C" __global__ void attend_##D##_##B##_rot(                                             \
        const half* q, const byte* k, const byte* v, const float* ks, const float* vs,        \
        const int* table, const int* lengths, unsigned* out, float* partial, float2* stats,    \
        int heads, int ratio, int blocks, int pages, int shift, int parts,                    \
        const half* bias, const float* trig, int limit) {                                     \
    attend<D,B,true>(q,k,v,ks,vs,table,lengths,out,partial,stats,heads,ratio,blocks,           \
                     pages,shift,parts,bias,trig,limit);                                     \
}
ROTATED_KERNELS(64,8)
ROTATED_KERNELS(64,4)
ROTATED_KERNELS(128,8)
ROTATED_KERNELS(128,4)

extern "C" __global__ void merge_64(const float* p, const float2* s, unsigned* out, int n) {
    merge<64>(p,s,out,n);
}
extern "C" __global__ void merge_128(const float* p, const float2* s, unsigned* out, int n) {
    merge<128>(p,s,out,n);
}
