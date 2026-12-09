// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

__device__ static inline float warp_reduce_sum2(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ static inline float warp_reduce_max(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        float oth = __shfl_down_sync(0xffffffff, v, o);
        if (oth > v) v = oth;
    }
    return v;
}

__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;
    float maxv = x[0];
    for (int c = 1; c < C; c++) if (x[c] > maxv) maxv = x[c];
    float sum = 0.0f;
    for (int c = 0; c < C; c++) {
        float e = expf(x[c] - maxv);
        y[c] = e;
        sum += e;
    }
    for (int c = 0; c < C; c++) y[c] /= sum;
}

// fusao de dois pares (max, soma) em online softmax
__device__ static inline void merge_online(float& m, float& s, float m2, float s2) {
    float m_new = fmaxf(m, m2);
    s = s * expf(m - m_new) + s2 * expf(m2 - m_new);
    m = m_new;
}

// versao 2: um bloco por linha, online softmax de passagem unica
// (max e soma calculados no mesmo passe sobre a linha)
__global__ static void softmax_forward_kernel2(float* out, const float* inp, int C) {
    __shared__ float s_m[32];
    __shared__ float s_s[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x;
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    float m = -INFINITY;
    float s = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = x[c];
        merge_online(m, s, v, 1.0f);
    }
    // reducao por warp do par (max, soma)
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_down_sync(0xffffffff, m, o);
        float s2 = __shfl_down_sync(0xffffffff, s, o);
        merge_online(m, s, m2, s2);
    }
    if (lane == 0) { s_m[warp] = m; s_s[warp] = s; }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float m_t = s_m[0], s_t = s_s[0];
        for (int i = 1; i < nw; i++) merge_online(m_t, s_t, s_m[i], s_s[i]);
        s_m[0] = m_t;
        s_s[0] = s_t;
    }
    __syncthreads();
    const float m_tot = s_m[0];
    const float s_tot = s_s[0];

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] = expf(x[c] - m_tot) / s_tot;
    }
}

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }
        case 2: {
            // bloco 64: o melhor na varredura de tamanhos
            int block = C < 64 ? C : 64;
            softmax_forward_kernel2<<<rows, block>>>(d_out, d_inp, C);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
