#define AV_USE_DOUBLE
#include "av2e_core.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

void av2e_cpu_eval(const float *dna, int arm, uint64_t seed, int cap_override,
                   int run_blind_suite, double *out28, uint64_t *out_hash) {
  av2e::AV2EResult r = av2e::evaluate_av2e(dna, arm, seed, cap_override, run_blind_suite != 0);
  out28[0]  = r.fitness;
  out28[1]  = r.skill_raw;
  out28[2]  = r.seen_b1_retain;
  out28[3]  = r.seen_b2_match;
  out28[4]  = r.unseen_combo;
  out28[5]  = r.ood_amp;
  out28[6]  = r.ood_silence;
  out28[7]  = r.gaze_acuity;
  out28[8]  = r.social_match;
  out28[9]  = r.dream_before;
  out28[10] = r.dream_after;
  out28[11] = r.dream_gain;
  out28[12] = r.dream_max_u;
  out28[13] = r.injury_before;
  out28[14] = r.injury_after;
  out28[15] = r.injury_gain;
  out28[16] = r.mean_atp;
  out28[17] = r.mean_atp_remodel;
  out28[18] = r.active_cols;
  out28[19] = r.life64_mean_match;
  out28[20] = r.life64_early16_retain;
  out28[21] = r.life64_mastered_cnt;
  out28[22] = r.life64_active_cols;
  out28[23] = r.grid6x6_seen;
  out28[24] = r.grid6x6_unseen;
  out28[25] = r.dialogue_acc;
  out28[26] = r.dialogue_cos;
  out28[27] = double(cap_override);
  *out_hash = r.trace_hash;
}

void av2e_math_audit(const float *dna, int arm, double *out4) {
  // 1) 48 random vocal-channel permutations (exact equivariance)
  double max_perm = 0.0;
  std::array<int, 4> perm = {0, 1, 2, 3};
  av2e::Rng rng(202624ULL);
  for (int p = 0; p < 48; p++) {
    if (p < 24) {
      if (p > 0) std::next_permutation(perm.begin(), perm.end());
    } else {
      for (int k = 3; k > 0; k--) std::swap(perm[k], perm[int(rng.next_u64() % uint64_t(k + 1))]);
    }
    av2e::AV2EBrain b1, b2;
    b1.init(dna, arm, 16);
    b2.init(dna, arm, 16);
    for (int t = 0; t < 40; t++) {
      double vis[8], aud[8], mp[4], mv[4], nz[4], mp2[4], mv2[4], nz2[4], u1[4], u2[4];
      for (int j = 0; j < 8; j++) { vis[j] = 0.6 * rng.normal(); aud[j] = std::fabs(0.4 * rng.normal()); }
      for (int i = 0; i < 4; i++) { mp[i] = 0.3*rng.normal(); mv[i] = 0.5*rng.normal(); nz[i] = rng.normal(); }
      for (int i = 0; i < 4; i++) { mp2[i] = mp[perm[i]]; mv2[i] = mv[perm[i]]; nz2[i] = nz[perm[i]]; }
      bool listen = (t % 10 < 3);
      b1.tick(vis, aud, mp, mv, nz, true, true, listen, 0.0, false, false, u1);
      b2.tick(vis, aud, mp2, mv2, nz2, true, true, listen, 0.0, false, false, u2);
      for (int i = 0; i < 4; i++) {
        double d = std::fabs(u2[i] - u1[perm[i]]);
        if (d > max_perm) max_perm = d;
      }
    }
  }

  // 2) 100k odd symmetry + zero drift of local plasticity core
  av2e::Gene g;
  g.load(dna, arm);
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

  // 3) Single-tick p99 latency at EXTREME cap=128 (with 128 active columns!)
  av2e::AV2EBrain bt;
  bt.init(dna, arm, 128);
  bt.active = 128;
  for (int k = 0; k < 128; k++) {
    for (int j = 0; j < 8; j++) bt.center[k][j] = 0.3 * rng.normal();
    bt.beta[k] = 1.5;
  }
  double vis[8]{0.2,-0.1,0.3,0.1,-0.2,0.4,0.1,-0.3}, aud[8]{0.1,0.2,0.3,0.1,0.2,0.1,0.1,0.1};
  double mp[4]{}, mv[4]{}, nz[4]{}, u[4]{};
  std::vector<double> lat;
  lat.reserve(1000);
  for (int t = 0; t < 1000; t++) {
    auto t0 = std::chrono::steady_clock::now();
    bt.tick(vis, aud, mp, mv, nz, false, false, false, 0.0, false, false, u);
    auto t1 = std::chrono::steady_clock::now();
    lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(lat.begin(), lat.end());
  out4[0] = max_perm;
  out4[1] = max_odd;
  out4[2] = max_zero;
  out4[3] = lat[990];
}
}
