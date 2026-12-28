// Sparse readback of selected output rows through GPU-mapped host memory.
// One CTA per candidate and request. Only selected rows cross PCIe.
#include <cuda_fp16.h>

extern "C" __global__ void refine_rows(
        const half* __restrict__ x, const half2* const* __restrict__ mapped,
        const long long* __restrict__ ids, half* __restrict__ logits,
        int hidden, int vocab, int count) {
    const int b = blockIdx.y;
    const long long row = ids[b*count + blockIdx.x];
    if (row < 0 || row >= vocab) return;
    const half2* input = reinterpret_cast<const half2*>(x+b*hidden);
    const long long base = row*hidden/2;
    float sum = 0.f;
    for (int i=threadIdx.x; i<hidden/2; i+=blockDim.x) {
        const float2 a = __half22float2(input[i]);
        const long long offset = base+i;
        const float2 v = __half22float2(mapped[offset >> 22][offset & ((1<<22)-1)]);
        sum = fmaf(a.x,v.x,sum);
        sum = fmaf(a.y,v.y,sum);
    }
    #pragma unroll
    for (int offset=16; offset; offset>>=1)
        sum += __shfl_down_sync(0xffffffff,sum,offset);
    __shared__ float partial[8];
    const int lane = threadIdx.x & 31;
    if (lane == 0) partial[threadIdx.x/32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = lane<8 ? partial[lane] : 0.f;
        #pragma unroll
        for (int offset=4; offset; offset>>=1)
            sum += __shfl_down_sync(0xffffffff,sum,offset);
        if (lane == 0)
            logits[(long long)b*vocab + row] = __float2half_rn(sum);
    }
}
