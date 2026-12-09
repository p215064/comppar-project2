// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

// reducao de soma dentro de um warp
__device__ static inline float warp_reduce_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;
    float mean = 0.0f;
    for (int c = 0; c < C; c++) mean += x[c];
    mean /= (float)C;
    float var = 0.0f;
    for (int c = 0; c < C; c++) {
        float d = x[c] - mean;
        var += d * d;
    }
    var /= (float)C;
    float rstd = rsqrtf(var + eps);
    for (int c = 0; c < C; c++) y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
}

// versao 2: um bloco por linha; a linha fica em shared memory e as
// reducoes (media, variancia) fazem-se com warp shuffles
__global__ static void layernorm_forward_kernel2(float* out, const float* inp,
                                            const float* weight, const float* bias,
                                            int C, float eps) {
    extern __shared__ float buf[];   // copia da linha (C floats)
    __shared__ float s_red[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x;
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    float partial = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = x[c];
        buf[c] = v;
        partial += v;
    }
    partial = warp_reduce_sum(partial);
    if (lane == 0) s_red[warp] = partial;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; i++) s += s_red[i];
        s_red[0] = s;
    }
    __syncthreads();
    const float mean = s_red[0] / (float)C;
    __syncthreads();

    float pv = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = buf[c] - mean;
        pv += d * d;
    }
    pv = warp_reduce_sum(pv);
    if (lane == 0) s_red[warp] = pv;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; i++) s += s_red[i];
        s_red[0] = s;
    }
    __syncthreads();
    const float rstd = rsqrtf(s_red[0] / (float)C + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] = (buf[c] - mean) * rstd * weight[c] + bias[c];
    }
}

void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }
        case 2: {
            if (C > 12288) {
                std::cerr << "layernorm_forward v2: C=" << C << " demasiado grande para a shared memory"
                          << std::endl;
                std::exit(1);
            }
            // bloco 64: o melhor na varredura de tamanhos (C = 256)
            int block = C < 64 ? C : 64;
            layernorm_forward_kernel2<<<rows, block, C * sizeof(float)>>>(d_out, d_inp, d_weight, d_bias, C, eps);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
