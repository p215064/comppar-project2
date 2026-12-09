
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

// versao 2: cada thread soma 4 elementos com float4
__global__ static void residual_forward_kernel2(float4* out, const float4* a, const float4* b, int N4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N4) {
        float4 x = a[i];
        float4 y = b[i];
        float4 r;
        r.x = x.x + y.x;
        r.y = x.y + y.y;
        r.z = x.z + y.z;
        r.w = x.w + y.w;
        out[i] = r;
    }
}

void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    switch (version) {
        case 1: {
            constexpr int block = 256;
            const int grid = (N + block - 1) / block;
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;
        }
        case 2: {
            const int N4 = N / 4;
            constexpr int block = 256;
            const int grid = (N4 + block - 1) / block;
            residual_forward_kernel2<<<grid, block>>>(
                reinterpret_cast<float4*>(d_out),
                reinterpret_cast<const float4*>(d_a),
                reinterpret_cast<const float4*>(d_b), N4);
            const int rem = N % 4;
            if (rem > 0) {
                residual_forward_kernel<<<1, rem>>>(d_out + (size_t)N4 * 4,
                                                    d_a + (size_t)N4 * 4, d_b + (size_t)N4 * 4, rem);
            }
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
