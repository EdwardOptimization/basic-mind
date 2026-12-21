#ifndef AV_USE_DOUBLE
#define AV_USE_DOUBLE
#endif
#include "av4_core.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

void av4_cpu_eval(const float *dna, int arm, uint64_t seed, int cap_override,
                  int run_scaling_suite, double *out22, uint64_t *out_hash) {
  av4::AV4Result r = av4::evaluate_av4(dna, arm, seed, cap_override, run_scaling_suite != 0);
  out22[0]  = r.fitness;
  out22[1]  = r.skill_raw;
  out22[2]  = r.sent_seen_syl1;
  out22[3]  = r.sent_seen_syl2;
  out22[4]  = r.sent_seen_full;
  out22[5]  = r.sent_unseen_syl1;
  out22[6]  = r.sent_unseen_syl2;
  out22[7]  = r.sent_unseen_full;
  out22[8]  = r.inner_chain_match;
  out22[9]  = r.inner_max_u;
  out22[10] = r.glyph_retain;
  out22[11] = r.ood_amp;
  out22[12] = r.ood_silence;
  out22[13] = r.mean_atp;
  out22[14] = r.active_cols1;
  out22[15] = r.active_cols2;
  out22[16] = r.glyph64_mean;
  out22[17] = r.glyph64_early16;
  out22[18] = r.glyph64_mastered;
  out22[19] = r.glyph64_cols;
  out22[20] = r.sent6x6_unseen_full;
  out22[21] = double(cap_override);
  *out_hash = r.trace_hash;
}

void av4_math_audit(const float *dna, int arm, double *out4) {
  double max_perm = 0.0;
  std::array<int, 4> perm = {0, 1, 2, 3};
  av4::Rng rng(202640ULL);
  for (int p = 0; p < 48; p++) {
    if (p < 24) { if (p > 0) std::next_permutation(perm.begin(), perm.end()); }
    else { for (int k = 3; k > 0; k--) std::swap(perm[k], perm[int(rng.next_u64() % uint64_t(k + 1))]); }
    av4::AV4Brain b1, b2;
    b1.init(dna, arm, 24);
    b2.init(dna, arm, 24);
    for (int t = 0; t < 40; t++) {
      double vis[8], aud[8], mp[4], mv[4], nz[4], mp2[4], mv2[4], nz2[4], u1[4], u2[4];
      for (int j = 0; j < 8; j++) { vis[j] = 0.6 * rng.normal(); aud[j] = std::fabs(0.4 * rng.normal()); }
      for (int i = 0; i < 4; i++) { mp[i] = 0.3*rng.normal(); mv[i] = 0.5*rng.normal(); nz[i] = rng.normal(); }
      for (int i = 0; i < 4; i++) { mp2[i] = mp[perm[i]]; mv2[i] = mv[perm[i]]; nz2[i] = nz[perm[i]]; }
      bool listen = (t % 10 < 3);
      b1.tick(vis, aud, aud, mp, mv, nz, true, true, listen, true, false, u1);
      b2.tick(vis, aud, aud, mp2, mv2, nz2, true, true, listen, true, false, u2);
      for (int i = 0; i < 4; i++) max_perm = std::max(max_perm, std::fabs(u2[i] - u1[perm[i]]));
    }
  }
  av4::Gene g; g.load(dna, arm);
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
  av4::AV4Brain bt;
  bt.init(dna, arm, 128);
  bt.active1 = 16; bt.active2 = 128;
  for (int k = 0; k < 16; k++) for (int j = 0; j < 8; j++) bt.c1[k][j] = 0.3 * rng.normal();
  for (int k = 0; k < 128; k++) { for (int j = 0; j < 16; j++) bt.c2[k][j] = 0.3 * rng.normal(); bt.beta2[k] = 1.5; }
  double vis[8]{0.2,-0.1,0.3,0.1,-0.2,0.4,0.1,-0.3}, aud[8]{0.1,0.2,0.3,0.1,0.2,0.1,0.1,0.1};
  double mp[4]{}, mv[4]{}, nz[4]{}, u[4]{};
  std::vector<double> lat; lat.reserve(1000);
  for (int t = 0; t < 1000; t++) {
    auto t0 = std::chrono::steady_clock::now();
    bt.tick(vis, aud, aud, mp, mv, nz, false, false, false, false, false, u);
    auto t1 = std::chrono::steady_clock::now();
    lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(lat.begin(), lat.end());
  out4[0] = max_perm; out4[1] = max_odd; out4[2] = max_zero; out4[3] = lat[990];
}
}
