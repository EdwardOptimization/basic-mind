#include "av2_core.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

using namespace av2;

__global__ void eval_av2_kernel(const float *d_dnas, const int *d_arms,
                                const uint64_t *d_seeds, int n_lives,
                                int full_blind, int cap_override,
                                AV2Brain *d_br, AV2Brain *d_br_c,
                                AV2World *d_w, AV2World *d_w_c,
                                AV2Result *d_out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_lives) return;
  d_out[idx] = evaluate_av2_buf(d_br[idx], d_br_c[idx], d_w[idx], d_w_c[idx],
                                d_dnas + idx * G_PAD, d_arms[idx], d_seeds[idx],
                                full_blind != 0, cap_override, false, false, false, false, false);
}

struct GpuPool2 {
  int max_lives = 0;
  float *d_dnas = nullptr;
  int *d_arms = nullptr;
  uint64_t *d_seeds = nullptr;
  AV2Brain *d_br = nullptr, *d_br_c = nullptr;
  AV2World *d_w = nullptr, *d_w_c = nullptr;
  AV2Result *d_out = nullptr;
};
static GpuPool2 g_p;

static void chk(cudaError_t e, const char *m) {
  if (e != cudaSuccess) { std::fprintf(stderr, "CUDA err %s: %s\n", m, cudaGetErrorString(e)); std::exit(1); }
}

extern "C" {
int av2_gpu_init(int max_lives) {
  if (g_p.max_lives >= max_lives) return 0;
  g_p.max_lives = max_lives;
  chk(cudaMalloc(&g_p.d_dnas, size_t(max_lives) * G_PAD * sizeof(float)), "dnas");
  chk(cudaMalloc(&g_p.d_arms, size_t(max_lives) * sizeof(int)), "arms");
  chk(cudaMalloc(&g_p.d_seeds, size_t(max_lives) * sizeof(uint64_t)), "seeds");
  chk(cudaMalloc(&g_p.d_br, size_t(max_lives) * sizeof(AV2Brain)), "br");
  chk(cudaMalloc(&g_p.d_br_c, size_t(max_lives) * sizeof(AV2Brain)), "br_c");
  chk(cudaMalloc(&g_p.d_w, size_t(max_lives) * sizeof(AV2World)), "w");
  chk(cudaMalloc(&g_p.d_w_c, size_t(max_lives) * sizeof(AV2World)), "w_c");
  chk(cudaMalloc(&g_p.d_out, size_t(max_lives) * sizeof(AV2Result)), "out");
  return 0;
}

int av2_gpu_eval_batch(const float *h_dnas, const int *h_arms, const uint64_t *h_seeds,
                       int n_lives, int full_blind, int cap_override, AV2Result *h_out) {
  if (n_lives > g_p.max_lives) av2_gpu_init(n_lives);
  chk(cudaMemcpy(g_p.d_dnas, h_dnas, size_t(n_lives) * G_PAD * sizeof(float), cudaMemcpyHostToDevice), "H2D dna");
  chk(cudaMemcpy(g_p.d_arms, h_arms, size_t(n_lives) * sizeof(int), cudaMemcpyHostToDevice), "H2D arm");
  chk(cudaMemcpy(g_p.d_seeds, h_seeds, size_t(n_lives) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D seed");
  int threads = 128;
  int blocks = (n_lives + threads - 1) / threads;
  eval_av2_kernel<<<blocks, threads>>>(g_p.d_dnas, g_p.d_arms, g_p.d_seeds, n_lives,
                                       full_blind, cap_override, g_p.d_br, g_p.d_br_c,
                                       g_p.d_w, g_p.d_w_c, g_p.d_out);
  chk(cudaGetLastError(), "launch");
  chk(cudaDeviceSynchronize(), "sync");
  chk(cudaMemcpy(h_out, g_p.d_out, size_t(n_lives) * sizeof(AV2Result), cudaMemcpyDeviceToHost), "D2H");
  return 0;
}
int av2_sizeof_result() { return int(sizeof(AV2Result)); }
}
