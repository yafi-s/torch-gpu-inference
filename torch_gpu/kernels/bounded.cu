// Greedy vocabulary projection with an inclusive error envelope.
// See docs/BOUNDED_HEAD.md. The output preserves the maximum and lowest-index
// tie of the exhaustive FP16-weight reducer below. Tail logits are approximate.
#include <cuda_fp16.h>

#define INLINE __device__ __forceinline__
using u32 = unsigned;
constexpr u32 FULL = 0xffffffffu;

INLINE float up_sum(float v) {
    #pragma unroll
    for (int off=16; off; off>>=1)
        v = __fadd_ru(v,__shfl_down_sync(FULL,v,off));
    return v;
}

INLINE float sum_rn(float v) {
    #pragma unroll
    for (int off=16; off; off>>=1)
        v = __fadd_rn(v,__shfl_down_sync(FULL,v,off));
    return v;
}

// One warp owns a complete row. Eight lanes share a 128-element scale.
// d is a multiple of 512. All errors and norm squares accumulate upwards.
extern "C" __global__ void pack_envelope(
    const half* __restrict__ w, uint4* __restrict__ q, half* __restrict__ scales,
    float* __restrict__ radius, int* __restrict__ invalid, int d, int n) {
    const int row = (blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if (row>=n) return;
    const int lane = threadIdx.x&31;
    float ew=0.f, nw=0.f, nq=0.f;
    for (int i=lane*16; i<d; i+=512) {
        float val[16], mx=0.f;
        #pragma unroll
        for (int j=0;j<16;++j) {
            val[j] = __half2float(w[row*d+i+j]);
            if (!isfinite(val[j])) {
                atomicExch(invalid,1);
                val[j] = 0;
            }
            mx=fmaxf(mx,fabsf(val[j]));
        }
        #pragma unroll
        for (int off=4;off;off>>=1)
            mx=fmaxf(mx,__shfl_xor_sync(FULL,mx,off,8));
        const half scale=__float2half_rn(fmaxf(mx/127.f,0x1p-24f));
        if ((lane&7)==0) scales[(row*d+i)/128]=scale;
        const float s = __half2float(scale);
        unsigned words[4]={};
        #pragma unroll
        for (int j=0;j<16;++j) {
            const int a = max(-127,min(127,__float2int_rn(val[j]/s)));
            words[j/4] |= unsigned(a&255)<<((j%4)*8);
            // At most 18 significant bits, so this product is exact in FP32.
            const float approx = float(a)*s;
            const float diff = __fsub_ru(fmaxf(val[j],approx),fminf(val[j],approx));
            ew=__fmaf_ru(diff,diff,ew);
            nw=__fmaf_ru(val[j],val[j],nw);
            nq=__fmaf_ru(approx,approx,nq);
        }
        q[(row*d+i)/16]=make_uint4(words[0],words[1],words[2],words[3]);
    }
    ew=up_sum(ew); nw=up_sum(nw); nq=up_sum(nq);
    if (lane==0) {
        const float size=__fadd_ru(__fsqrt_ru(nw),__fsqrt_ru(nq));
        // Conservative rounding allowance for both fixed-depth dot products.
        radius[row]=__fmaf_ru(0x1p-15f,size,__fsqrt_ru(ew));
    }
}

extern "C" __global__ void input_radius(
    const half* __restrict__ x, float* __restrict__ norm, int d) {
    float sq=0.f;
    for (int i=threadIdx.x;i<d;i+=256) {
        const float v=__half2float(x[blockIdx.x*d+i]);
        sq=__fmaf_ru(v,v,sq);
    }
    __shared__ float partial[8];
    sq=up_sum(sq);
    if (!(threadIdx.x&31)) partial[threadIdx.x>>5]=sq;
    __syncthreads();
    if (threadIdx.x<32) {
        sq=up_sum(threadIdx.x<8?partial[threadIdx.x]:0.f);
        if (!threadIdx.x) norm[blockIdx.x]=__fsqrt_ru(sq);
    }
}

INLINE float dot8(uint4 a, u32 lo, u32 hi) {
    const u32 v[4]={a.x,a.y,a.z,a.w};
    float l=0.f, r=0.f;
    #pragma unroll
    for (int j=0;j<4;++j) {
        const float2 pair=__half22float2(*reinterpret_cast<const half2*>(&v[j]));
        const int q0=(signed char)((j<2?lo:hi)>>((2*j%4)*8));
        const int q1=(signed char)((j<2?lo:hi)>>((2*j%4+1)*8));
        l=__fmaf_rn(pair.x,float(q0),l);
        r=__fmaf_rn(pair.y,float(q1),r);
    }
    return __fadd_rn(l,r);
}

// One warp per vocabulary row, B independent hidden states per traversal.
// Keep the integer coefficients unscaled in the inner loop. Scaling a row
// subtotal is covered by the rounding allowance in pack_envelope.
template<int B>
INLINE void evaluate(
    const uint4* __restrict__ x, const uint4* __restrict__ q,
    const half* __restrict__ scales, const float* __restrict__ radius,
    const float* __restrict__ norm, half* __restrict__ logits,
    half* __restrict__ low, half* __restrict__ high, int d, int n, int m) {
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if (row>=n) return;
    const int lane=threadIdx.x&31;
    const int start=blockIdx.y*B;
    float acc[B]={};
    for (int i=16*lane;i<d;i+=512) {
        const uint4 w=q[(row*d+i)/16];
        const float s=__half2float(scales[(row*d+i)/128]);
        #pragma unroll
        for (int b=0;b<B;++b) {
            const int ix=(min(m-1,start+b)*d+i)/8;
            const float v=__fadd_rn(dot8(x[ix],w.x,w.y),dot8(x[ix+1],w.z,w.w));
            acc[b]=__fmaf_rn(v,s,acc[b]);
        }
    }
    #pragma unroll
    for (int b=0;b<B;++b) {
        float approx=sum_rn(acc[b]);
        if (!lane && start+b<m) {
            int ix=(start+b)*n+row;
            float r=__fmul_ru(radius[row],norm[start+b]);
            low[ix]=__float2half_rn(__fsub_rd(approx,r));
            high[ix]=__float2half_rn(__fadd_ru(approx,r));
            logits[ix]=__float2half_rn(approx);
        }
    }
}

#define SCREEN(B) \
extern "C" __global__ void screen_##B( \
    const uint4* x, const uint4* q, const half* scales, const float* radius, \
    const float* norm, half* logits, half* low, half* high, int d, int n, int m) { \
        evaluate<B>(x,q,scales,radius,norm,logits,low,high,d,n,m); \
}
SCREEN(1)
SCREEN(2)
SCREEN(4)
SCREEN(8)

// Equality is intentional. Both endpoints are rounded to the final FP16
// format, and two distinct FP32 values can round to an exact tie.
extern "C" __global__ void shortlist(
    const half* __restrict__ low, const half* __restrict__ high,
    const half* __restrict__ best, const float* __restrict__ norm,
    int* __restrict__ ids, int* __restrict__ counts, int n) {
    const int row=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.y, lane=threadIdx.x&31;
    bool candidate=false;
    if (row<n && norm[b]>0.f && isfinite(norm[b])) {
        const float u=__half2float(high[b*n+row]), l=__half2float(low[b*n+row]);
        candidate=(u>=__half2float(best[b])) || !isfinite(u) || !isfinite(l);
    }
    const unsigned mask=__ballot_sync(FULL,candidate);
    if (!mask) return;
    int base=0;
    if (!lane) base=atomicAdd(counts+b,__popc(mask));
    base=__shfl_sync(FULL,base,0);
    if (candidate) ids[b*n+base+__popc(mask&((1u<<lane)-1))]=row;
}

// The exhaustive validator and the sparse production path use identical
// products, accumulation order, reductions and final binary16 rounding.
template<bool ALL>
INLINE void exact_rows(
    const half2* __restrict__ x, const half2* const* __restrict__ mapped,
    const half2* __restrict__ weights, const int* __restrict__ ids,
    const int* __restrict__ counts, const float* __restrict__ norm,
    half* __restrict__ logits, int d, int n) {
    const int b=blockIdx.y, lane=threadIdx.x&31;
    const int count=ALL?n:counts[b];
    if (!ALL && (!isfinite(norm[b]) || (!count && norm[b]!=0.f))) {
        if (!blockIdx.x && !threadIdx.x) logits[b*n]=__ushort_as_half(0x7e00);
        return;
    }
    __shared__ float partial[8];
    for (int j=blockIdx.x;j<count;j+=gridDim.x) {
        const int row=ALL?j:ids[b*n+j];
        float dot=0.f;
        for (int i=threadIdx.x;i<d/2;i+=256) {
            const int p=row*(d/2)+i;
            const float2 w=__half22float2(ALL?weights[p]:mapped[p>>22][p&0x3fffff]);
            const float2 a=__half22float2(x[b*(d/2)+i]);
            dot=__fmaf_rn(a.x,w.x,dot);
            dot=__fmaf_rn(a.y,w.y,dot);
        }
        dot=sum_rn(dot);
        if (!lane) partial[threadIdx.x>>5]=dot;
        __syncthreads();
        if (threadIdx.x<32) {
            dot=lane<8?partial[lane]:0.f;
            #pragma unroll
            for (int off=4;off;off>>=1)
                dot=__fadd_rn(dot,__shfl_down_sync(FULL,dot,off));
            if (!lane) logits[b*n+row]=__float2half_rn(dot);
        }
        __syncthreads();
    }
}

extern "C" __global__ void retry_candidates(
    const half2* x,const half2* const* mapped,const int* ids,const int* counts,
    const float* norm,half* logits,int d,int n) {
    exact_rows<false>(x,mapped,nullptr,ids,counts,norm,logits,d,n);
}

extern "C" __global__ void exhaustive(
    const half2* x,const half2* weights,half* logits,int d,int n) {
    exact_rows<true>(x,nullptr,weights,nullptr,nullptr,nullptr,logits,d,n);
}
