#include "av_core.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

using namespace av1;

__global__ void eval_batch_kernel(const float *d_dnas, const int *d_arms,
                                  const uint64_t *d_seeds, int n_lives,
                                  int full_blind, int cap_override,
                                  int freeze_after_babble, int shuffle_demo,
                                  AVBrain *d_br, AVBrain *d_br_clone,
                                  AVWorld *d_w, AVWorld *d_w_clone,
                                  LifeResult *d_out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_lives) return;
  const float *dna = d_dnas + idx * G_PAD;
  d_out[idx] = evaluate_life_buf(d_br[idx], d_br_clone[idx], d_w[idx], d_w_clone[idx],
                                 dna, d_arms[idx], d_seeds[idx],
                                 full_blind != 0, cap_override,
                                 freeze_after_babble != 0, shuffle_demo != 0);
}

struct GpuPool {
  int max_lives = 0;
  float *d_dnas = nullptr;
  int *d_arms = nullptr;
  uint64_t *d_seeds = nullptr;
  AVBrain *d_br = nullptr;
  AVBrain *d_br_clone = nullptr;
  AVWorld *d_w = nullptr;
  AVWorld *d_w_clone = nullptr;
  LifeResult *d_out = nullptr;
};

static GpuPool g_pool;

static void check_cuda(cudaError_t err, const char *where) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(err));
    std::exit(1);
  }
}

extern "C" {

int av_gpu_init(int max_lives) {
  if (g_pool.max_lives >= max_lives) return 0;
  if (g_pool.max_lives > 0) {
    cudaFree(g_pool.d_dnas);
    cudaFree(g_pool.d_arms);
    cudaFree(g_pool.d_seeds);
    cudaFree(g_pool.d_br);
    cudaFree(g_pool.d_br_clone);
    cudaFree(g_pool.d_w);
    cudaFree(g_pool.d_w_clone);
    cudaFree(g_pool.d_out);
  }
  g_pool.max_lives = max_lives;
  check_cuda(cudaMalloc(&g_pool.d_dnas, size_t(max_lives) * G_PAD * sizeof(float)), "d_dnas");
  check_cuda(cudaMalloc(&g_pool.d_arms, size_t(max_lives) * sizeof(int)), "d_arms");
  check_cuda(cudaMalloc(&g_pool.d_seeds, size_t(max_lives) * sizeof(uint64_t)), "d_seeds");
  check_cuda(cudaMalloc(&g_pool.d_br, size_t(max_lives) * sizeof(AVBrain)), "d_br");
  check_cuda(cudaMalloc(&g_pool.d_br_clone, size_t(max_lives) * sizeof(AVBrain)), "d_br_clone");
  check_cuda(cudaMalloc(&g_pool.d_w, size_t(max_lives) * sizeof(AVWorld)), "d_w");
  check_cuda(cudaMalloc(&g_pool.d_w_clone, size_t(max_lives) * sizeof(AVWorld)), "d_w_clone");
  check_cuda(cudaMalloc(&g_pool.d_out, size_t(max_lives) * sizeof(LifeResult)), "d_out");
  return 0;
}

int av_gpu_eval_batch(const float *h_dnas, const int *h_arms, const uint64_t *h_seeds,
                      int n_lives, int full_blind, int cap_override,
                      int freeze_after_babble, int shuffle_demo,
                      LifeResult *h_out) {
  if (n_lives > g_pool.max_lives) av_gpu_init(n_lives);
  check_cuda(cudaMemcpy(g_pool.d_dnas, h_dnas, size_t(n_lives) * G_PAD * sizeof(float), cudaMemcpyHostToDevice), "H2D dna");
  check_cuda(cudaMemcpy(g_pool.d_arms, h_arms, size_t(n_lives) * sizeof(int), cudaMemcpyHostToDevice), "H2D arm");
  check_cuda(cudaMemcpy(g_pool.d_seeds, h_seeds, size_t(n_lives) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D seed");
  int threads = 128;
  int blocks = (n_lives + threads - 1) / threads;
  eval_batch_kernel<<<blocks, threads>>>(g_pool.d_dnas, g_pool.d_arms, g_pool.d_seeds,
                                         n_lives, full_blind, cap_override,
                                         freeze_after_babble, shuffle_demo,
                                         g_pool.d_br, g_pool.d_br_clone,
                                         g_pool.d_w, g_pool.d_w_clone, g_pool.d_out);
  check_cuda(cudaGetLastError(), "kernel launch");
  check_cuda(cudaDeviceSynchronize(), "kernel sync");
  check_cuda(cudaMemcpy(h_out, g_pool.d_out, size_t(n_lives) * sizeof(LifeResult), cudaMemcpyDeviceToHost), "D2H out");
  return 0;
}

int av_sizeof_result() { return int(sizeof(LifeResult)); }

} // extern "C"
