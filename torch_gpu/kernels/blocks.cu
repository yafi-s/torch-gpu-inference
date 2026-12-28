// Qwen2 elementwise kernels, one CTA per residual row. All accumulations FP32.
#include <cuda_fp16.h>

// Check each mixed-precision projection before publishing its cache lines.
// Flags accumulate on the stream and cost one small readback per chunk.
extern "C" __global__ void check_half8(const uint4* data, int count, int* failed) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= count) return;
    uint4 v = data[idx];
    bool bad = false;
    unsigned w[4] = {v.x,v.y,v.z,v.w};
    #pragma unroll
    for (int i=0; i<4; ++i) {
        bad |= ((w[i]&0x7c00u)==0x7c00u) | ((w[i]&0x7c000000u)==0x7c000000u);
    }
    if (bad) atomicExch(failed,1);
}

__device__ __forceinline__ float sum_warp(float x) {
    #pragma unroll
    for (int i=16; i; i>>=1) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

extern "C" __global__ void rms(const half* x, const half* weight, half* out, int dim, float eps) {
    const int t = threadIdx.x, base = blockIdx.x * dim;
    float ss = 0;
    for (int i=t; i<dim/2; i+=blockDim.x) {
        float2 a = __half22float2(reinterpret_cast<const half2*>(x+base)[i]);
        ss += a.x*a.x + a.y*a.y;
    }
    ss = sum_warp(ss);
    __shared__ float acc[32];
    if ((t&31) == 0) acc[t>>5] = ss;
    __syncthreads();
    if (t < 32) {
        float v = sum_warp(t < blockDim.x/32 ? acc[t] : 0.0f);
        if (t == 0) acc[0] = rsqrtf(v/dim + eps);
    }
    __syncthreads();
    const float inv = acc[0];
    for (int i=t; i<dim/2; i+=blockDim.x) {
        float2 a = __half22float2(reinterpret_cast<const half2*>(x+base)[i]);
        const half2 w = reinterpret_cast<const half2*>(weight)[i];
        reinterpret_cast<half2*>(out+base)[i] = __hmul2(__floats2half2_rn(a.x*inv,a.y*inv), w);
    }
}

// Fused Q/K split-half rotary embedding and V copy. Precomputed cos & sin
// are FP32 so positions above the FP16 integer precision limit remain distinct.
extern "C" __global__ void split_rope(const half* qkv, const half* bias,
        const float* trig, const int* pos, half* q, half* k, half* v,
        int nq, int nk, int dim) {
    const int n = blockIdx.y;
    const int i = (blockIdx.x*blockDim.x + threadIdx.x)*2;
    const int width = nq + 2*nk;
    if (i >= width) return;
    const int halfd = dim / 2;
    int j = i % dim;
    if (j >= halfd) return;
    const half* src = qkv + n*width;
    half2 a = __hadd2(*reinterpret_cast<const half2*>(src+i), *reinterpret_cast<const half2*>(bias+i));
    half2 b = __hadd2(*reinterpret_cast<const half2*>(src+i+halfd), *reinterpret_cast<const half2*>(bias+i+halfd));
    if (i >= nq+nk) {
        half* dst = v + n*nk + i-nq-nk;
        *reinterpret_cast<half2*>(dst) = a;
        *reinterpret_cast<half2*>(dst+halfd) = b;
        return;
    }
    half* dst = i < nq ? q+n*nq+i : k+n*nk+i-nq;
    const float* angle = trig + max(0,pos[n])*dim + j;
    const float2 c = *reinterpret_cast<const float2*>(angle);
    const float2 s = *reinterpret_cast<const float2*>(angle+halfd);
    const float2 x = __half22float2(a), y = __half22float2(b);
    *reinterpret_cast<half2*>(dst) = __floats2half2_rn(
        x.x*c.x-y.x*s.x, x.y*c.y-y.y*s.y);
    *reinterpret_cast<half2*>(dst+halfd) = __floats2half2_rn(
        x.x*s.x+y.x*c.x, x.y*s.y+y.y*c.y);
}

extern "C" __global__ void swiglu(const half* gu, half* out, int width) {
    int n = blockIdx.y;
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= width/2) return;
    float2 g = __half22float2(reinterpret_cast<const half2*>(gu)[n*width+i]);
    float2 u = __half22float2(reinterpret_cast<const half2*>(gu)[n*width+width/2+i]);
    reinterpret_cast<half2*>(out)[n*width/2+i] = __floats2half2_rn(
       (g.x / (1.0f + __expf(-g.x))) * u.x, (g.y / (1.0f + __expf(-g.y))) * u.y);
}
