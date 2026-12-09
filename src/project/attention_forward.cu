// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define MAX_T 256   // limite da versao 1 (array local de scores)
#define MAX_HS 64   // limite das versoes 2/3 (acumulador em registos)
#define TILE_K 32   // tamanho do tile de keys/values em shared memory

// versao 1: uma thread por (b, h, t); cada thread percorre todas as
// keys causais, guarda os scores num array local e faz softmax
__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T) return;
    const int t = idx % T;
    const int bh = idx / T;
    const int h = bh % NH;
    const int b = bh / NH;
    const int C = NH * HS;
    const float scale = rsqrtf((float)HS);

    const float* qt = q + ((size_t)(b * T + t)) * C + h * HS;
    float scores[MAX_T];
    float m = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* kt = k + ((size_t)(b * T + t2)) * C + h * HS;
        float dot = 0.0f;
        for (int i = 0; i < HS; i++) dot += qt[i] * kt[i];
        dot *= scale;
        scores[t2] = dot;
        if (dot > m) m = dot;
    }
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        float e = expf(scores[t2] - m);
        scores[t2] = e;
        sum += e;
    }
    float* ot = out + ((size_t)(b * T + t)) * C + h * HS;
    for (int i = 0; i < HS; i++) ot[i] = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* vt = v + ((size_t)(b * T + t2)) * C + h * HS;
        const float w = scores[t2] / sum;
        for (int i = 0; i < HS; i++) ot[i] += w * vt[i];
    }
}

// versoes 2 e 3: um bloco por (b, h), uma thread por query.
// As keys/values avançam em tiles carregados para shared memory e o
// softmax e feito online, acumulando o output em registos.
//   pitch: stride entre linhas consecutivas (C se q/k/v separados,
//   3C se for o buffer QKV intercalado [ROWS, 3C]).
__global__ static void attention_forward_kernel2(float* out, const float* q, const float* k,
                                            const float* v, int B, int T, int NH, int HS,
                                            int pitch) {
    __shared__ float s_k[TILE_K * MAX_HS];
    __shared__ float s_v[TILE_K * MAX_HS];
    const int bh = blockIdx.x;
    const int h = bh % NH;
    const int b = bh / NH;
    const int C = NH * HS;
    const float scale = rsqrtf((float)HS);
    const int t = threadIdx.x;
    if (t >= T) return;

    const float* qt = q + ((size_t)(b * T + t)) * pitch + h * HS;

    float m = -INFINITY;
    float s = 0.0f;
    float acc[MAX_HS];
    for (int i = 0; i < HS; i++) acc[i] = 0.0f;

    // todas as threads percorrem as mesmas tiles (barreiras uniformes);
    // cada thread so faz trabalho nas keys <= t (lim <= 0 nas tiles
    // causais que ainda nao alcancou)
    const int last_tile = (T - 1) / TILE_K;
    for (int tile = 0; tile <= last_tile; tile++) {
        const int kbase = tile * TILE_K;
        // carregar o tile de K e de V para shared memory
        for (int i = threadIdx.x; i < TILE_K * HS; i += blockDim.x) {
            const int row = kbase + i / HS;
            if (row < T) {
                const int col = h * HS + i % HS;
                const size_t off = (size_t)(b * T + row) * pitch + col;
                s_k[i] = k[off];
                s_v[i] = v[off];
            }
        }
        __syncthreads();
        const int lim = min(TILE_K, t - kbase + 1);
        for (int j = 0; j < lim; j++) {
            const float* kj = &s_k[j * HS];
            float dot = 0.0f;
            for (int i = 0; i < HS; i++) dot += qt[i] * kj[i];
            dot *= scale;
            // atualizacao online: nova massa de probabilidade p, factor
            // de correcao corr para a soma e para o acumulador
            const float m_new = fmaxf(m, dot);
            const float corr = expf(m - m_new);
            const float p = expf(dot - m_new);
            s = s * corr + p;
            const float* vj = &s_v[j * HS];
            for (int i = 0; i < HS; i++) acc[i] = acc[i] * corr + p * vj[i];
            m = m_new;
        }
        __syncthreads();
    }

    float* ot = out + ((size_t)(b * T + t)) * C + h * HS;
    const float inv = 1.0f / s;
    for (int i = 0; i < HS; i++) ot[i] = acc[i] * inv;
}

void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    if (version == 1 && T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    if (version >= 2) {
        if (T > 1024) {
            std::cerr << "attention_forward: T=" << T << " too large for one block per (b,h)"
                      << std::endl;
            std::exit(1);
        }
        if (HS > MAX_HS) {
            std::cerr << "attention_forward: HS=" << HS << " exceeds MAX_HS=" << MAX_HS
                      << std::endl;
            std::exit(1);
        }
    }
    const int C = NH * HS;
    switch (version) {
        case 1: {
            const int total = B * NH * T;
            const int block = 128;
            const int grid = (total + block - 1) / block;
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        }
        case 2: {
            attention_forward_kernel2<<<B * NH, T>>>(d_out, d_q, d_k, d_v, B, T, NH, HS, C);
            break;
        }
        case 3: {
            // buffer QKV intercalado [ROWS, 3C]: d_q aponta para o inicio,
            // d_k/d_q = C, d_v/d_q = 2C, e o pitch entre linhas e 3C
            const long koff = d_k - d_q;
            const long voff = d_v - d_q;
            if (koff <= 0 || voff != 2 * koff) {
                std::cerr << "attention_forward v3: expected d_q, d_q+C, d_q+2C (QKV interleaved)"
                          << std::endl;
                std::exit(1);
            }
            attention_forward_kernel2<<<B * NH, T>>>(d_out, d_q, d_k, d_v, B, T, NH, HS,
                                                     (int)(3 * koff));
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
