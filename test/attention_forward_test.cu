#include <algorithm>
#include <cstdio>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

static void attention_forward_test(const int version) {
    constexpr int B = 8;
    constexpr int T = 128;
    constexpr int NH = 4;
    constexpr int HS = 64; // C = 256, matches the assignment's reference model
    constexpr int C = NH * HS;
    constexpr int N = B * T * C;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_q = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_k = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_v = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_q, N, -1.0f, 1.0f);
    fill_random(h_k, N, -1.0f, 1.0f);
    fill_random(h_v, N, -1.0f, 1.0f);
    attention_forward_cpu(h_ref, h_q, h_k, h_v, B, T, NH, HS);

    float *d_q, *d_k, *d_v, *d_out;
    CUDA_CHECK(cudaMalloc(&d_q, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v, N * sizeof(float), cudaMemcpyHostToDevice));

    attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "attention_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 20;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_q); std::free(h_k); std::free(h_v); std::free(h_out); std::free(h_ref);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
}


TEST(AttentionForward, V1) {
    constexpr auto version = 1;
    attention_forward_test(version);
}


TEST(AttentionForward, V2) {
    constexpr auto version = 2;
    attention_forward_test(version);
}

// V3 le directamente do buffer QKV intercalado [ROWS, 3C] usado no
// pipeline (pitch 3C): constrói-se esse buffer, passam-se os ponteiros
// das tres fatias e compara-se com a referencia CPU sobre as mesmas fatias.
TEST(AttentionForward, V3) {
    constexpr int B = 8;
    constexpr int T = 128;
    constexpr int NH = 4;
    constexpr int HS = 64;
    constexpr int C = NH * HS;
    constexpr int ROWS = B * T;
    constexpr int N = ROWS * C;
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_q = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_k = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_v = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_qkv = static_cast<float*>(std::malloc(3 * N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_q, N, -1.0f, 1.0f);
    fill_random(h_k, N, -1.0f, 1.0f);
    fill_random(h_v, N, -1.0f, 1.0f);
    // intercalar: linha r = [q_r | k_r | v_r]
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(h_q + (size_t)r * C, C, h_qkv + (size_t)r * 3 * C);
        std::copy_n(h_k + (size_t)r * C, C, h_qkv + (size_t)r * 3 * C + C);
        std::copy_n(h_v + (size_t)r * C, C, h_qkv + (size_t)r * 3 * C + 2 * C);
    }
    attention_forward_cpu(h_ref, h_q, h_k, h_v, B, T, NH, HS);

    float *d_qkv, *d_out;
    CUDA_CHECK(cudaMalloc(&d_qkv, 3 * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv, 3 * N * sizeof(float), cudaMemcpyHostToDevice));

    // d_k = d_qkv + C, d_v = d_qkv + 2C (uma linha de C floats dentro das 3C)
    attention_forward(3, d_out, d_qkv, d_qkv + C, d_qkv + 2 * C, B, T, NH, HS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "attention_forward v3 (qkv intercalado)"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 20;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        attention_forward(3, d_out, d_qkv, d_qkv + C, d_qkv + 2 * C, B, T, NH, HS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version 3: %.4f ms/launch (avg over %d)\n", ms / static_cast<float>(reps), reps);

    std::free(h_q); std::free(h_k); std::free(h_v);
    std::free(h_qkv); std::free(h_out); std::free(h_ref);
    cudaFree(d_qkv); cudaFree(d_out);
}
