#include "omni9_core.hpp"
#include <cuda_runtime.h>
#include <cstdio>

namespace omni9 {

__global__ void omni9_eval_batch_kernel(const float *dnas, const uint64_t *seeds,
                                        const int *arm_ids, int total_lives, int cap_override,
                                        Omni9EvalBuf *bufs, float *out_metrics) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_lives) return;
  Omni9Metrics m;
  evaluate_omni9_buf(dnas + size_t(idx) * G_PAD, arm_ids[idx], seeds[idx], cap_override, bufs[idx], m);
  float *dst = out_metrics + size_t(idx) * 22;
  dst[0]  = float(m.fitness);
  dst[1]  = float(m.vis_id_acc);
  dst[2]  = float(m.unseen_echo_cos);
  dst[3]  = float(m.ood_silence);
  dst[4]  = float(m.turn_listen_prob);
  dst[5]  = float(m.turn_echo_prob);
  dst[6]  = float(m.social_early_acc);
  dst[7]  = float(m.social_late_acc);
  dst[8]  = float(m.ring_acc_2s);
  dst[9]  = float(m.ring_acc_35s);
  dst[10] = float(m.acc_hop0);
  dst[11] = float(m.acc_hop1);
  dst[12] = float(m.acc_hop2);
  dst[13] = float(m.hops_d0);
  dst[14] = float(m.hops_d1);
  dst[15] = float(m.hops_d2);
  dst[16] = float(m.cols_grown);
  dst[17] = float(m.new_obj_dir_acc);
  dst[18] = float(m.new_obj_think_acc);
  dst[19] = float(m.new_obj_think_hops);
  dst[20] = float(m.think_max_u);
  dst[21] = float(m.slow_cols);
}

} // namespace omni9

static int g_cap = 0;
static float *d_dnas = nullptr;
static uint64_t *d_seeds = nullptr;
static int *d_arms = nullptr;
static float *d_out = nullptr;
static omni9::Omni9EvalBuf *d_bufs = nullptr;

extern "C" int omni9_gpu_eval_multi(const float *h_dnas, const uint64_t *h_seeds,
                                    const int *h_arms, int total_lives, int cap_override, float *h_out) {
  static bool stack_set = false;
  if (!stack_set) {
    cudaDeviceSetLimit(cudaLimitStackSize, 16384);
    stack_set = true;
  }
  if (total_lives > g_cap) {
    if (d_dnas) cudaFree(d_dnas);
    if (d_seeds) cudaFree(d_seeds);
    if (d_arms) cudaFree(d_arms);
    if (d_bufs) cudaFree(d_bufs);
    if (d_out) cudaFree(d_out);
    if (cudaMalloc(&d_dnas,  size_t(total_lives) * omni9::G_PAD * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_seeds, size_t(total_lives) * sizeof(uint64_t)) != cudaSuccess) return -2;
    if (cudaMalloc(&d_arms,  size_t(total_lives) * sizeof(int)) != cudaSuccess) return -3;
    if (cudaMalloc(&d_bufs,  size_t(total_lives) * sizeof(omni9::Omni9EvalBuf)) != cudaSuccess) return -4;
    if (cudaMalloc(&d_out,   size_t(total_lives) * 22 * sizeof(float)) != cudaSuccess) return -5;
    g_cap = total_lives;
  }
  if (cudaMemcpy(d_dnas,  h_dnas,  size_t(total_lives) * omni9::G_PAD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -6;
  if (cudaMemcpy(d_seeds, h_seeds, size_t(total_lives) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) return -7;
  if (cudaMemcpy(d_arms,  h_arms,  size_t(total_lives) * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return -8;

  int blk = 32;
  int grd = (total_lives + blk - 1) / blk;
  omni9::omni9_eval_batch_kernel<<<grd, blk>>>(d_dnas, d_seeds, d_arms, total_lives, cap_override, d_bufs, d_out);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error in omni9_eval_batch_kernel: %s\n", cudaGetErrorString(err));
    return -9;
  }
  if (cudaMemcpy(h_out, d_out, size_t(total_lives) * 22 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -10;
  return 0;
}
