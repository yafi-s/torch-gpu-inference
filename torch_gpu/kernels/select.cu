// Fused finite check and lowest-index maximum over FP16 vocabulary rows.
// One 64-bit reduction record per row. Low bits contain a reverse index.
using rank_t = unsigned long long;
__device__ __forceinline__ rank_t rank_score(unsigned x, unsigned idx) {
    unsigned mag=x&0x7fff;
    // Treat both encodings of zero identically. Give nonfinite values the
    // highest possible ordering so the caller can reject the entire row.
    unsigned score=mag>=0x7c00u ? 0xffffu :
                   (x&0x8000u ? 0x8000u-mag : 0x8000u+mag);
    return (rank_t(score)<<32) | rank_t(~idx);
}

__device__ __forceinline__ rank_t reduce(rank_t x) {
    #pragma unroll
    for (int d=16;d>0;d/=2) {
        rank_t y=__shfl_down_sync(0xffffffffu,x,d);
        x=x>y ? x:y;
    }
    return x;
}

extern "C" __global__ void select_rows(const uint4* input, rank_t* results, int width) {
    unsigned lane=threadIdx.x&31;
    unsigned vec=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned row=blockIdx.y;
    rank_t best=0;
    if (vec<width/8) {
        uint4 v=input[rank_t(row)*(width/8)+vec];
        unsigned packed[4]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for (int i=0;i<4;i++) {
            unsigned idx=8*vec+2*i;
            rank_t a=rank_score(packed[i]&65535u,idx);
            rank_t b=rank_score(packed[i]>>16,idx+1);
            best=best>a ? best:a;
            best=best>b ? best:b;
        }
    }
    best=reduce(best);
    __shared__ rank_t partial[8];
    if (lane==0) partial[threadIdx.x/32]=best;
    __syncthreads();
    if (threadIdx.x<32) {
        best=reduce(lane<8 ? partial[lane]:rank_t(0));
        if (lane==0) atomicMax(results+row,best);
    }
}
