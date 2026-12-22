#include "omni1_core.hpp"
#include <cuda_runtime.h>
#include <cstdio>

namespace omni1 {

__global__ void omni1_eval_kernel(const float *dnas, const uint64_t *seeds,
                                  int n_pop, int n_seeds, int arm_id, int cap_override,
                                  Omni1EvalBuf *bufs, float *out_metrics) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_pop * n_seeds;
  if (idx >= total) return;
  int p = idx / n_seeds;
  int s = idx % n_seeds;
  Omni1Metrics m;
  evaluate_omni1_buf(dnas + p * G_PAD, arm_id, seeds[s], cap_override, bufs[idx], m);
  float *dst = out_metrics + idx * 16;
  dst[0]  = float(m.fitness);
  dst[1]  = float(m.skill_raw);
  dst[2]  = float(m.vis_shift_cos);
  dst[3]  = float(m.vis_onset_cos);
  dst[4]  = float(m.vis_vowel_cos);
  dst[5]  = float(m.vis_id_acc);
  dst[6]  = float(m.onset_id_acc);
  dst[7]  = float(m.unseen_echo_cos);
  dst[8]  = float(m.chain_acc);
  dst[9]  = float(m.chain_cos);
  dst[10] = float(m.chain_hops);
  dst[11] = float(m.direct_hops);
  dst[12] = float(m.ood_amp);
  dst[13] = float(m.ood_silence);
  dst[14] = float(m.think_max_u);
  dst[15] = float(m.active_cols);
}

} // namespace omni1

static int g_cap = 0, g_dna_cap = 0, g_seed_cap = 0;
static float *d_dnas = nullptr;
static uint64_t *d_seeds = nullptr;
static float *d_out = nullptr;
static omni1::Omni1EvalBuf *d_bufs = nullptr;

extern "C" int omni1_gpu_eval(const float *h_dnas, const uint64_t *h_seeds,
                              int n_pop, int n_seeds, int arm_id, int cap_override, float *h_out) {
  static bool stack_set = false;
  if (!stack_set) {
    cudaDeviceSetLimit(cudaLimitStackSize, 8192);
    stack_set = true;
  }
  int total = n_pop * n_seeds;
  if (n_pop > g_dna_cap) {
    if (d_dnas) cudaFree(d_dnas);
    if (cudaMalloc(&d_dnas, size_t(n_pop) * omni1::G_PAD * sizeof(float)) != cudaSuccess) return -1;
    g_dna_cap = n_pop;
  }
  if (n_seeds > g_seed_cap) {
    if (d_seeds) cudaFree(d_seeds);
    if (cudaMalloc(&d_seeds, size_t(n_seeds) * sizeof(uint64_t)) != cudaSuccess) return -2;
    g_seed_cap = n_seeds;
  }
  if (total > g_cap) {
    if (d_bufs) cudaFree(d_bufs);
    if (d_out) cudaFree(d_out);
    if (cudaMalloc(&d_bufs, size_t(total) * sizeof(omni1::Omni1EvalBuf)) != cudaSuccess) return -3;
    if (cudaMalloc(&d_out, size_t(total) * 16 * sizeof(float)) != cudaSuccess) return -4;
    g_cap = total;
  }
  if (cudaMemcpy(d_dnas, h_dnas, size_t(n_pop) * omni1::G_PAD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -5;
  if (cudaMemcpy(d_seeds, h_seeds, size_t(n_seeds) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) return -6;

  int blk = 32;
  int grd = (total + blk - 1) / blk;
  omni1::omni1_eval_kernel<<<grd, blk>>>(d_dnas, d_seeds, n_pop, n_seeds, arm_id, cap_override, d_bufs, d_out);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error in omni1_eval_kernel: %s\n", cudaGetErrorString(err));
    return -7;
  }
  if (cudaMemcpy(h_out, d_out, size_t(total) * 16 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
  return 0;
}
