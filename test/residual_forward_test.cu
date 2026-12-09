#include <cstdio>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

static void residual_forward_test(const int version) {
    constexpr int N = 1 << 20;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_a = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_b = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_a, N, -2.0f, 2.0f);
    fill_random(h_b, N, -2.0f, 2.0f);
    residual_forward_cpu(h_ref, h_a, h_b, N);

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice));

    residual_forward(version, d_out, d_a, d_b, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-4f, "residual_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        residual_forward(version, d_out, d_a, d_b, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_a); std::free(h_b); std::free(h_out); std::free(h_ref);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
}


TEST(ResidualForward, V1) {
    constexpr auto version = 1;
    residual_forward_test(version);
}



TEST(ResidualForward, V2) {
    constexpr auto version = 2;
    residual_forward_test(version);
}
