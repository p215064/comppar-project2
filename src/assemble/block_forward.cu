// Pipeline for one pre-LN transformer block, GPT-2/llm.c style
// (causal self-attention, not a bidirectional/BERT-style encoder):
//
//   LN1 -> QKV projection (cuBLAS) -> attention -> output projection (cuBLAS)
//       -> residual add -> LN2 -> FFN (linear -> GELU -> linear, cuBLAS + gelu kernel)
//       -> residual add
//
// This links against the kernel launcher functions declared in
// project.h. Once you've implemented and validated your optimized kernels
// individually, swap them in here by changing the version argument.
//
// Usage: block_forward [version] [gpu|cpu]
//   version  1: kernels base (v1) + separacao QKV por memcpy2D
//            2: kernels otimizados (v2) + separacao QKV por memcpy2D
//            3: kernels otimizados, atencao v3 le o QKV direto (sem memcpy2D)
//            4: como 3, mas com 2 streams (GEMMs em streams paralelos)
//   gpu      (default) time the GPU forward pass, then check its output
//            against the CPU reference chain (the check is not timed)
//   cpu      time the CPU reference chain only (the baseline for speedups)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"

// Model sizes (the assignment's reference model).
static constexpr int B = 8, T = 128, C = 256, NH = 4, HS = C / NH, FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes (after one untimed warm-up pass,
// which absorbs one-off costs such as cuBLAS initialization).
static constexpr int GPU_REPS = 10;

// Input and weights, shared by the GPU and CPU pipelines.
namespace {
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};
}

static float *to_device(const float *h, std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static float *device_alloc(std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

static float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// ----------------------------------------------------------------------
// GPU pipeline
// ----------------------------------------------------------------------

// Intermediate device buffers of the GPU forward pass.
namespace {
struct GpuBuffers {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};
}

static GpuBuffers make_gpu_buffers() {
    GpuBuffers b{
        device_alloc(ROWS * C),
        device_alloc(ROWS * 3 * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C)
    };
    return b;
}

static void free_gpu_buffers(const GpuBuffers &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p: all) CUDA_CHECK(cudaFree(p));
}

// Cadeia de operacoes para um sub-conjunto de linhas (row0..row0+rows) e
// de sequencias (b0..b0+Bn). Todas as chamadas vao para a stream atual;
// os kernels (que usam a stream legacy por omissao) e o cuBLAS (cujo
// stream e configurado no handle) ficam ordenados entre si pelos eventos
// da versao 4.
//
// kv: versao dos kernels elementwise/reducao (1 ou 2)
// attn_version: 1, 2 (q/k/v separados) ou 3 (QKV intercalado, sem splits)
static void forward_range(const int kv, const int attn_version, cublasHandle_t cublas,
                          const Params &d, const GpuBuffers &b,
                          const int row0, const int rows, const int b0, const int Bn) {
    const size_t off = (size_t)row0 * C;
    const size_t off3 = (size_t)row0 * 3 * C;
    const size_t offF = (size_t)row0 * FFN;

    layernorm_forward(kv, b.ln1_out + off, d.x + off, d.ln1_w, d.ln1_b, rows, C, EPS);
    linear_forward_cublas(cublas, b.qkv + off3, b.ln1_out + off, d.qkv_w, rows, C, 3 * C);

    // b.qkv e [ROWS, 3*C] (Q, K, V concatenados por linha). A versao 3 da
    // atencao le diretamente deste buffer (pitch 3C); nas outras, cada um
    // de Q/K/V e copiado para o seu buffer contiguo com um cudaMemcpy2D.
    if (attn_version != 3) {
        CUDA_CHECK(cudaMemcpy2D(b.q + off, C * sizeof(float), b.qkv + off3, 3 * C * sizeof(float),
                                C * sizeof(float), rows, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy2D(b.k + off, C * sizeof(float), b.qkv + off3 + C, 3 * C * sizeof(float),
                                C * sizeof(float), rows, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy2D(b.v + off, C * sizeof(float), b.qkv + off3 + 2 * C, 3 * C * sizeof(float),
                                C * sizeof(float), rows, cudaMemcpyDeviceToDevice));
        attention_forward(attn_version, b.attn_out + off, b.q + off, b.k + off, b.v + off,
                          Bn, T, NH, HS);
    } else {
        attention_forward(3, b.attn_out + off, b.qkv + off3, b.qkv + off3 + C, b.qkv + off3 + 2 * C,
                          Bn, T, NH, HS);
    }
    linear_forward_cublas(cublas, b.attn_proj_out + off, b.attn_out + off, d.attn_proj_w, rows, C, C);
    residual_forward(kv, b.resid1 + off, d.x + off, b.attn_proj_out + off, rows * C);
    layernorm_forward(kv, b.ln2_out + off, b.resid1 + off, d.ln2_w, d.ln2_b, rows, C, EPS);
    linear_forward_cublas(cublas, b.ffn1_out + offF, b.ln2_out + off, d.ffn1_w, rows, C, FFN);
    gelu_forward(kv, b.gelu_out + offF, b.ffn1_out + offF, rows * FFN);
    linear_forward_cublas(cublas, b.ffn2_out + off, b.gelu_out + offF, d.ffn2_w, rows, FFN, C);
    residual_forward(kv, b.resid2 + off, b.resid1 + off, b.ffn2_out + off, rows * C);
    (void)b0;
}

// Versoes 1 a 3: pipeline sequencial na stream por omissao.
// v1 = kernels base + splits; v2 = kernels otimizados + splits;
// v3 = kernels otimizados, atencao v3 (sem splits).
static void gpu_forward(int version, cublasHandle_t cublas, const Params &d, const GpuBuffers &b) {
    switch (version) {
        case 1: forward_range(1, 1, cublas, d, b, 0, ROWS, 0, B); break;
        case 2: forward_range(2, 2, cublas, d, b, 0, ROWS, 0, B); break;
        case 3: forward_range(2, 3, cublas, d, b, 0, ROWS, 0, B); break;
        default: std::cerr << "unknown pipeline version " << version << std::endl; std::exit(1);
    }
}

// Versao 4: o batch e dividido ao meio e os dois ramos executam em
// paralelo. Os kernels lancados pelos launchers (stream legacy) seguem na
// stream por omissao; os GEMMs do cuBLAS correm em duas streams
// non-blocking (s0, s1), sobrepondo-se aos kernels e entre si. As
// dependencias entre kernels e GEMMs sao garantidas com eventos.
static void gpu_forward_streams(cublasHandle_t cublas, const Params &d, const GpuBuffers &b) {
    static cudaStream_t s0 = nullptr, s1 = nullptr;
    if (s0 == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    }
    constexpr int HB = B / 2;          // sequencias por ramo
    constexpr int HROWS = ROWS / 2;    // linhas por ramo

    cudaEvent_t ev[8];
    for (auto &e : ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

    // helper: espera que um evento fique concluido (numa stream ou na
    // stream legacy quando stream == 0), depois grava outro evento
    auto step = [&](cudaStream_t stream, cudaEvent_t wait, cudaEvent_t record) {
        if (wait != nullptr) CUDA_CHECK(cudaStreamWaitEvent(stream, wait, 0));
        if (record != nullptr) CUDA_CHECK(cudaEventRecord(record, stream));
    };

    // Ramo 0 (linhas 0..HROWS) e ramo 1 (HROWS..ROWS). Os GEMMs de cada
    // ramo sao alternados entre s0 e s1; os kernels correm na stream
    // legacy, que fica ordenada face a s0/s1 atraves dos eventos.
    const struct { size_t off, off3, offF; } half[2] = {
        {0, 0, 0},
        {(size_t)HROWS * C, (size_t)HROWS * 3 * C, (size_t)HROWS * FFN}
    };

    for (int i = 0; i < 2; i++) {
        cudaStream_t gs = (i == 0) ? s0 : s1;
        const size_t off = half[i].off, off3 = half[i].off3, offF = half[i].offF;

        // LN1 (kernels, legacy) -> evento; QKV GEMM nessa stream
        layernorm_forward(2, b.ln1_out + off, d.x + off, d.ln1_w, d.ln1_b, HROWS, C, EPS);
        step(0, nullptr, ev[0]);
        CUDA_CHECK(cublasSetStream(cublas, gs));
        step(gs, ev[0], nullptr);
        linear_forward_cublas(cublas, b.qkv + off3, b.ln1_out + off, d.qkv_w, HROWS, C, 3 * C);
        step(gs, nullptr, ev[1]);

        // atencao v3 (kernels, legacy) espera o QKV do seu ramo
        step(0, ev[1], nullptr);
        attention_forward(3, b.attn_out + off, b.qkv + off3, b.qkv + off3 + C,
                          b.qkv + off3 + 2 * C, HB, T, NH, HS);
        step(0, nullptr, ev[2]);

        // projecao de atencao (GEMM na stream do ramo) espera a atencao
        step(gs, ev[2], nullptr);
        linear_forward_cublas(cublas, b.attn_proj_out + off, b.attn_out + off, d.attn_proj_w, HROWS, C, C);
        step(gs, nullptr, ev[3]);

        // residual + LN2 (kernels, legacy) esperam a projecao
        step(0, ev[3], nullptr);
        residual_forward(2, b.resid1 + off, d.x + off, b.attn_proj_out + off, HROWS * C);
        layernorm_forward(2, b.ln2_out + off, b.resid1 + off, d.ln2_w, d.ln2_b, HROWS, C, EPS);
        step(0, nullptr, ev[4]);

        // FFN1 (GEMM) -> GELU (kernel) -> FFN2 (GEMM) -> residual
        step(gs, ev[4], nullptr);
        linear_forward_cublas(cublas, b.ffn1_out + offF, b.ln2_out + off, d.ffn1_w, HROWS, C, FFN);
        step(gs, nullptr, ev[5]);
        step(0, ev[5], nullptr);
        gelu_forward(2, b.gelu_out + offF, b.ffn1_out + offF, HROWS * FFN);
        step(0, nullptr, ev[6]);
        step(gs, ev[6], nullptr);
        linear_forward_cublas(cublas, b.ffn2_out + off, b.gelu_out + offF, d.ffn2_w, HROWS, FFN, C);
        step(gs, nullptr, ev[7]);
        step(0, ev[7], nullptr);
        residual_forward(2, b.resid2 + off, b.resid1 + off, b.ffn2_out + off, HROWS * C);
    }
    // o resultado final fica em resid2 (stream legacy)
    CUDA_CHECK(cublasSetStream(cublas, 0));
    for (auto &e : ev) CUDA_CHECK(cudaEventDestroy(e));
}

// Copies the inputs to the device, times the GPU forward pass and copies
// the result back into `out` (ROWS*C floats). The timed region is the
// forward pass only (device input -> device output): allocation, the
// host<->device transfers and the warm-up pass are excluded.
static void run_gpu(int version, const Params &h, float *out) {
    Params d{
        to_device(h.x, ROWS * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, 3 * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, FFN * C),
        to_device(h.ffn2_w, C * FFN)
    };
    GpuBuffers b = make_gpu_buffers();

    cublasHandle_t cublas;
    cublasCreate(&cublas);

    // Warm-up (untimed).
    if (version == 4) gpu_forward_streams(cublas, d, b);
    else gpu_forward(version, cublas, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < GPU_REPS; i++) {
        if (version == 4) gpu_forward_streams(cublas, d, b);
        else gpu_forward(version, cublas, d, b);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (version %d): %.4f ms/forward pass (avg over %d)\n", version, ms / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    cublasDestroy(cublas);
    free_gpu_buffers(b);
    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [1|2|3|4] [gpu|cpu]" << std::endl;
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc > 3) usage(argv[0]);
    const int version = (argc > 1) ? std::stoi(argv[1]) : 1;
    std::string device = (argc > 2) ? argv[2] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu") usage(argv[0]);
    if (version < 1 || version > 4) usage(argv[0]);

    // Keep the pipeline inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(ROWS * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else {
        float *gpu_out = host_alloc(ROWS * C);
        run_gpu(version, h, gpu_out);

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        ok = check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
