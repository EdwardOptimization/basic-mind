#include "av2c_core.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

using namespace av2c;

__global__ void eval_av2c_kernel(const float *d_dnas, const int *d_arms,
                                 const uint64_t *d_seeds, int n_lives,
                                 int cap_override,
                                 AV2CBrain *d_br, AV2CBrain *d_br_c,
                                 CompWorld *d_w, CompWorld *d_w_c,
                                 AV2CResult *d_out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_lives) return;
  d_out[idx] = evaluate_av2c_buf(d_br[idx], d_br_c[idx], d_w[idx], d_w_c[idx],
                                 d_dnas + idx * G_PAD, d_arms[idx], d_seeds[idx],
                                 cap_override, false);
}

struct Pool2C {
  int cap = 0;
  float *d_dnas = nullptr;
  int *d_arms = nullptr;
  uint64_t *d_seeds = nullptr;
  AV2CBrain *d_br = nullptr, *d_br_c = nullptr;
  CompWorld *d_w = nullptr, *d_w_c = nullptr;
  AV2CResult *d_out = nullptr;
};
static Pool2C g_p;

static void chk(cudaError_t e, const char *m) {
  if (e != cudaSuccess) { std::fprintf(stderr, "CUDA err %s: %s\n", m, cudaGetErrorString(e)); std::exit(1); }
}

extern "C" {
int av2c_gpu_init(int max_lives) {
  if (g_p.cap >= max_lives) return 0;
  g_p.cap = max_lives;
  chk(cudaMalloc(&g_p.d_dnas, size_t(max_lives) * G_PAD * sizeof(float)), "dnas");
  chk(cudaMalloc(&g_p.d_arms, size_t(max_lives) * sizeof(int)), "arms");
  chk(cudaMalloc(&g_p.d_seeds, size_t(max_lives) * sizeof(uint64_t)), "seeds");
  chk(cudaMalloc(&g_p.d_br, size_t(max_lives) * sizeof(AV2CBrain)), "br");
  chk(cudaMalloc(&g_p.d_br_c, size_t(max_lives) * sizeof(AV2CBrain)), "br_c");
  chk(cudaMalloc(&g_p.d_w, size_t(max_lives) * sizeof(CompWorld)), "w");
  chk(cudaMalloc(&g_p.d_w_c, size_t(max_lives) * sizeof(CompWorld)), "w_c");
  chk(cudaMalloc(&g_p.d_out, size_t(max_lives) * sizeof(AV2CResult)), "out");
  return 0;
}

int av2c_gpu_eval_batch(const float *h_dnas, const int *h_arms, const uint64_t *h_seeds,
                        int n_lives, int cap_override, AV2CResult *h_out) {
  if (n_lives > g_p.cap) av2c_gpu_init(n_lives);
  chk(cudaMemcpy(g_p.d_dnas, h_dnas, size_t(n_lives) * G_PAD * sizeof(float), cudaMemcpyHostToDevice), "H2D d");
  chk(cudaMemcpy(g_p.d_arms, h_arms, size_t(n_lives) * sizeof(int), cudaMemcpyHostToDevice), "H2D a");
  chk(cudaMemcpy(g_p.d_seeds, h_seeds, size_t(n_lives) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D s");
  int threads = 128;
  int blocks = (n_lives + threads - 1) / threads;
  eval_av2c_kernel<<<blocks, threads>>>(g_p.d_dnas, g_p.d_arms, g_p.d_seeds, n_lives, cap_override,
                                        g_p.d_br, g_p.d_br_c, g_p.d_w, g_p.d_w_c, g_p.d_out);
  chk(cudaGetLastError(), "launch");
  chk(cudaDeviceSynchronize(), "sync");
  chk(cudaMemcpy(h_out, g_p.d_out, size_t(n_lives) * sizeof(AV2CResult), cudaMemcpyDeviceToHost), "D2H");
  return 0;
}
int av2c_sizeof_result() { return int(sizeof(AV2CResult)); }
}
