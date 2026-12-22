#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include "av7_core.hpp"

namespace {
av7::AV7Brain *d_br = nullptr;
av7::UnifiedWorld *d_w = nullptr;
float *d_dna = nullptr;
uint64_t *d_seeds = nullptr;
float *d_out = nullptr;
int g_cap = 0;

__global__ void eval_kernel(const float *dna_batch, const uint64_t *seeds,
                            int n_pop, int n_seeds, int arm, int cap_override, int eval_4hop,
                            av7::AV7Brain *br_buf, av7::UnifiedWorld *w_buf,
                            float *out_metrics) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_pop * n_seeds;
  if (idx >= total) return;
  int p = idx / n_seeds;
  int s = idx % n_seeds;
  const float *dna = dna_batch + p * av7::G_PAD;
  av7::AV7Result r = av7::evaluate_av7_buf(
      br_buf[idx], w_buf[idx], dna, arm, seeds[s], cap_override, eval_4hop != 0);
  float *o = out_metrics + idx * 23;
  o[0]  = float(r.fitness);
  o[1]  = float(r.skill_raw);
  o[2]  = float(r.hop1_acc);
  o[3]  = float(r.hop2_acc);
  o[4]  = float(r.hop3_acc);
  o[5]  = float(r.hop4_unseen_acc);
  o[6]  = float(r.hop3_match);
  o[7]  = float(r.hop4_unseen_match);
  o[8]  = float(r.steps_hop1);
  o[9]  = float(r.steps_hop2);
  o[10] = float(r.steps_hop3);
  o[11] = float(r.steps_hop4);
  o[12] = float(r.rel_acc);
  o[13] = float(r.rel_match);
  o[14] = float(r.trap_safe_match);
  o[15] = float(r.trap_bad_match);
  o[16] = float(r.trap_avoid_rate);
  o[17] = float(r.cur_coverage);
  o[18] = float(r.cur_mean_match);
  o[19] = float(r.cur_mastered);
  o[20] = float(r.ood_silence);
  o[21] = float(r.mean_atp);
  o[22] = float(r.active_cols);
}
} // namespace

extern "C" {
int av7_gpu_init(int max_total) {
  if (max_total <= g_cap) return 0;
  cudaDeviceSetLimit(cudaLimitStackSize, 8192);
  if (d_br) cudaFree(d_br);
  if (d_w) cudaFree(d_w);
  if (d_dna) cudaFree(d_dna);
  if (d_seeds) cudaFree(d_seeds);
  if (d_out) cudaFree(d_out);
  cudaError_t e1 = cudaMalloc(&d_br, sizeof(av7::AV7Brain) * max_total);
  cudaError_t e2 = cudaMalloc(&d_w, sizeof(av7::UnifiedWorld) * max_total);
  cudaError_t e3 = cudaMalloc(&d_dna, sizeof(float) * av7::G_PAD * max_total);
  cudaError_t e4 = cudaMalloc(&d_seeds, sizeof(uint64_t) * 64);
  cudaError_t e5 = cudaMalloc(&d_out, sizeof(float) * 23 * max_total);
  if (e1 || e2 || e3 || e4 || e5) return -1;
  g_cap = max_total;
  return 0;
}

int av7_gpu_eval(const float *h_dna, const uint64_t *h_seeds,
                 int n_pop, int n_seeds, int arm, int cap_override, int eval_4hop, float *h_out) {
  int total = n_pop * n_seeds;
  if (av7_gpu_init(total) != 0) return -1;
  cudaMemcpy(d_dna, h_dna, sizeof(float) * av7::G_PAD * n_pop, cudaMemcpyHostToDevice);
  cudaMemcpy(d_seeds, h_seeds, sizeof(uint64_t) * n_seeds, cudaMemcpyHostToDevice);
  int blk = 32;
  int grd = (total + blk - 1) / blk;
  eval_kernel<<<grd, blk>>>(d_dna, d_seeds, n_pop, n_seeds, arm, cap_override, eval_4hop,
                            d_br, d_w, d_out);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    return -2;
  }
  cudaMemcpy(h_out, d_out, sizeof(float) * 23 * total, cudaMemcpyDeviceToHost);
  return 0;
}
}
