
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

__device__ static inline float gelu_one(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
}

__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = gelu_one(inp[i]);
}

// versao 2: cada thread trata 4 elementos com float4
__global__ static void gelu_forward_kernel2(float4* out, const float4* inp, int N4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N4) {
        float4 x = inp[i];
        float4 y;
        y.x = gelu_one(x.x);
        y.y = gelu_one(x.y);
        y.z = gelu_one(x.z);
        y.w = gelu_one(x.w);
        out[i] = y;
    }
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    switch (version) {
        case 1: {
            constexpr int block = 256;
            const int grid = (N + block - 1) / block;
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;
        }
        case 2: {
            const int N4 = N / 4;
            constexpr int block = 256;
            const int grid = (N4 + block - 1) / block;
            gelu_forward_kernel2<<<grid, block>>>(
                reinterpret_cast<float4*>(d_out), reinterpret_cast<const float4*>(d_inp), N4);
            // resto que nao cabe num float4
            const int rem = N % 4;
            if (rem > 0) {
                gelu_forward_kernel<<<1, rem>>>(d_out + (size_t)N4 * 4, d_inp + (size_t)N4 * 4, rem);
            }
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
