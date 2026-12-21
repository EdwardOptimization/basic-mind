#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include "av5_core.hpp"

namespace {
av5::AV5Brain *d_br = nullptr;
av5::OpenLibraryWorld *d_w = nullptr;
float *d_dna = nullptr;
uint64_t *d_seeds = nullptr;
float *d_out = nullptr;
int g_cap = 0;

__global__ void eval_kernel(const float *dna_batch, const uint64_t *seeds,
                            int n_pop, int n_seeds, int arm, int cap_override,
                            av5::AV5Brain *br_buf, av5::OpenLibraryWorld *w_buf,
                            float *out_metrics) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_pop * n_seeds;
  if (idx >= total) return;
  int p = idx / n_seeds;
  int s = idx % n_seeds;
  const float *dna = dna_batch + p * av5::G_PAD;
  av5::AV5Result r = av5::evaluate_av5_buf(br_buf[idx], w_buf[idx], dna, arm, seeds[s], cap_override, false);
  float *o = out_metrics + idx * 10;
  o[0] = float(r.fitness);
  o[1] = float(r.skill_raw);
  o[2] = float(r.lib24_mean_match);
  o[3] = float(r.lib24_mastered_cnt);
  o[4] = float(r.lib24_unique_queried);
  o[5] = float(r.ood_amp);
  o[6] = float(r.ood_silence);
  o[7] = float(r.study_max_u);
  o[8] = float(r.mean_atp);
  o[9] = float(r.active_cols);
}
} // namespace

extern "C" {
int av5_gpu_init(int max_total) {
  if (max_total <= g_cap) return 0;
  if (d_br) cudaFree(d_br);
  if (d_w) cudaFree(d_w);
  if (d_dna) cudaFree(d_dna);
  if (d_seeds) cudaFree(d_seeds);
  if (d_out) cudaFree(d_out);
  cudaError_t e1 = cudaMalloc(&d_br, sizeof(av5::AV5Brain) * max_total);
  cudaError_t e2 = cudaMalloc(&d_w, sizeof(av5::OpenLibraryWorld) * max_total);
  cudaError_t e3 = cudaMalloc(&d_dna, sizeof(float) * av5::G_PAD * max_total);
  cudaError_t e4 = cudaMalloc(&d_seeds, sizeof(uint64_t) * 64);
  cudaError_t e5 = cudaMalloc(&d_out, sizeof(float) * 10 * max_total);
  if (e1 || e2 || e3 || e4 || e5) return -1;
  g_cap = max_total;
  return 0;
}

int av5_gpu_eval(const float *h_dna, const uint64_t *h_seeds,
                 int n_pop, int n_seeds, int arm, int cap_override, float *h_out) {
  int total = n_pop * n_seeds;
  if (av5_gpu_init(total) != 0) return -1;
  cudaMemcpy(d_dna, h_dna, sizeof(float) * av5::G_PAD * n_pop, cudaMemcpyHostToDevice);
  cudaMemcpy(d_seeds, h_seeds, sizeof(uint64_t) * n_seeds, cudaMemcpyHostToDevice);
  int blk = 64;
  int grd = (total + blk - 1) / blk;
  eval_kernel<<<grd, blk>>>(d_dna, d_seeds, n_pop, n_seeds, arm, cap_override, d_br, d_w, d_out);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    return -2;
  }
  cudaMemcpy(h_out, d_out, sizeof(float) * 10 * total, cudaMemcpyDeviceToHost);
  return 0;
}
}
