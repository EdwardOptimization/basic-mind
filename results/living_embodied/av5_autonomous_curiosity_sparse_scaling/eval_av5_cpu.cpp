#ifndef AV_USE_DOUBLE
#define AV_USE_DOUBLE
#endif
#include "av5_core.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

void av5_cpu_eval(const float *dna, int arm, uint64_t seed, int cap_override,
                  int run_scaling_suite, double *out16, uint64_t *out_hash) {
  av5::AV5Result r = av5::evaluate_av5(dna, arm, seed, cap_override, run_scaling_suite != 0);
  out16[0]  = r.fitness;
  out16[1]  = r.skill_raw;
  out16[2]  = r.lib24_mean_match;
  out16[3]  = r.lib24_mastered_cnt;
  out16[4]  = r.lib24_unique_queried;
  out16[5]  = r.ood_amp;
  out16[6]  = r.ood_silence;
  out16[7]  = r.study_max_u;
  out16[8]  = r.mean_atp;
  out16[9]  = r.active_cols;
  out16[10] = r.lib128_mastered;
  out16[11] = r.lib128_unique;
  out16[12] = r.life512_mastered;
  out16[13] = r.life512_early64;
  out16[14] = r.life512_cols;
  out16[15] = double(cap_override);
  *out_hash = r.trace_hash;
}

void av5_math_audit(const float *dna, int arm, double *out4) {
  double max_perm = 0.0;
  std::array<int, 4> perm = {0, 1, 2, 3};
  av5::Rng rng(202650ULL);
  auto *b1 = new av5::AV5Brain();
  auto *b2 = new av5::AV5Brain();
  for (int p = 0; p < 48; p++) {
    if (p < 24) { if (p > 0) std::next_permutation(perm.begin(), perm.end()); }
    else { for (int k = 3; k > 0; k--) std::swap(perm[k], perm[int(rng.next_u64() % uint64_t(k + 1))]); }
    b1->init(dna, arm, 32);
    b2->init(dna, arm, 32);
    for (int t = 0; t < 40; t++) {
      double vis[8], aud[8], mp[4], mv[4], nz[4], mp2[4], mv2[4], nz2[4], u1[4], u2[4];
      for (int j = 0; j < 8; j++) { vis[j] = 0.6 * rng.normal(); aud[j] = std::fabs(0.4 * rng.normal()); }
      for (int i = 0; i < 4; i++) { mp[i] = 0.3*rng.normal(); mv[i] = 0.5*rng.normal(); nz[i] = rng.normal(); }
      for (int i = 0; i < 4; i++) { mp2[i] = mp[perm[i]]; mv2[i] = mv[perm[i]]; nz2[i] = nz[perm[i]]; }
      bool listen = (t % 10 < 3);
      b1->tick(vis, aud, mp, mv, nz, true, true, listen, false, u1);
      b2->tick(vis, aud, mp2, mv2, nz2, true, true, listen, false, u2);
      for (int i = 0; i < 4; i++) max_perm = std::max(max_perm, std::fabs(u2[i] - u1[perm[i]]));
    }
  }
  av5::Gene g; g.load(dna, arm);
  double max_odd = 0.0, max_zero = 0.0;
  for (int i = 0; i < 100000; i++) {
    double w = 2.0 * rng.normal(), s1 = rng.normal(), s2 = rng.normal(), ue = 0.2 * rng.normal();
    double dw1, ds1a, ds2a, dw2, ds1b, ds2b;
    g.change(w, s1, s2, ue, 1.0, 1.0, dw1, ds1a, ds2a);
    g.change(-w, -s1, -s2, -ue, 1.0, 1.0, dw2, ds1b, ds2b);
    max_odd = std::max(max_odd, std::fabs(dw1 + dw2));
    double dwz, ds1z, ds2z;
    g.change(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, dwz, ds1z, ds2z);
    max_zero = std::max(max_zero, std::fabs(dwz));
  }
  // EXTREME latency benchmark with ALL 4,096 sparse cortical columns populated!
  b1->init(dna, arm, 4096);
  b1->active = 4096;
  for (int k = 0; k < 4096; k++) {
    double f[8];
    for (int j = 0; j < 8; j++) { f[j] = 0.35 * rng.normal(); b1->center[k][j] = f[j]; }
    b1->beta[k] = 2.0;
    b1->index_column(k, f);
  }
  double vis[8]{0.2,-0.1,0.3,0.1,-0.2,0.4,0.1,-0.3}, aud[8]{0.1,0.2,0.3,0.1,0.2,0.1,0.1,0.1};
  double mp[4]{}, mv[4]{}, nz[4]{}, u[4]{};
  std::vector<double> lat; lat.reserve(1000);
  for (int t = 0; t < 1000; t++) {
    auto t0 = std::chrono::steady_clock::now();
    b1->tick(vis, aud, mp, mv, nz, false, false, false, false, u);
    auto t1 = std::chrono::steady_clock::now();
    lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(lat.begin(), lat.end());
  delete b1; delete b2;
  out4[0] = max_perm; out4[1] = max_odd; out4[2] = max_zero; out4[3] = lat[990];
}
}
