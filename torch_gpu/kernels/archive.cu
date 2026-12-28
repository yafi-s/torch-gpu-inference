// Move every layer of a ragged page list to/from one bounded mapped slab.
// Packed integer payloads and scales travel verbatim. No dequantization and
// no intermediate device copy. Each vector is naturally 16-byte aligned.
struct Components {
    uint4* k;
    uint4* v;
    uint4* ks;
    uint4* vs;
};

template<bool ReadHost>
__device__ __forceinline__ void transfer(Components device, uint4* host,
                                         const int2* pairs, int layers,
                                         int gpu_pages, int cpu_pages,
                                         int payload, int scale) {
    const int2 pair = pairs[blockIdx.y];
    if (unsigned(pair.x) >= unsigned(gpu_pages) ||
        unsigned(pair.y) >= unsigned(cpu_pages)) return;
    const int lane = blockDim.x*blockIdx.x + threadIdx.x;
    const int width = 2*(payload+scale);
    if (lane >= width) return;
    const long long source = (long long)blockIdx.z*gpu_pages + pair.x;
    uint4* line = host + ((long long)pair.y*layers + blockIdx.z)*width + lane;
    uint4* at;
    if (lane < payload)
        at = device.k + source*payload + lane;
    else if (lane < 2*payload)
        at = device.v + source*payload + lane-payload;
    else if (lane < 2*payload+scale)
        at = device.ks + source*scale + lane-2*payload;
    else
        at = device.vs + source*scale + lane-2*payload-scale;
    if constexpr (ReadHost) *at = *line;
    else *line = *at;
}

#define MOVE(NAME,READ)                                                        \
extern "C" __global__ void NAME(uint4* k, uint4* v, uint4* ks, uint4* vs,       \
                                 uint4* host, const int2* pairs,                \
                                 int layers, int gpu_pages, int cpu_pages,     \
                                 int payload, int scale) {                     \
    transfer<READ>({k,v,ks,vs},host,pairs,layers,gpu_pages,cpu_pages,           \
                   payload,scale);                                             \
}
MOVE(recall,true)
MOVE(save_pages,false)
