#define AV_USE_DOUBLE
#include "av7_core.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

void av7_cpu_eval(const float *dna, int arm, uint64_t seed, int cap_override,
                  double *out25, uint64_t *hash_out) {
  av7::AV7Result r = av7::evaluate_av7(dna, arm, seed, cap_override, true);
  out25[0]  = r.fitness;
  out25[1]  = r.skill_raw;
  out25[2]  = r.hop1_acc;
  out25[3]  = r.hop2_acc;
  out25[4]  = r.hop3_acc;
  out25[5]  = r.hop4_unseen_acc;
  out25[6]  = r.hop3_match;
  out25[7]  = r.hop4_unseen_match;
  out25[8]  = r.steps_hop1;
  out25[9]  = r.steps_hop2;
  out25[10] = r.steps_hop3;
  out25[11] = r.steps_hop4;
  out25[12] = r.rel_acc;
  out25[13] = r.rel_match;
  out25[14] = r.trap_safe_match;
  out25[15] = r.trap_bad_match;
  out25[16] = r.trap_avoid_rate;
  out25[17] = r.cur_coverage;
  out25[18] = r.cur_mean_match;
  out25[19] = r.cur_mastered;
  out25[20] = r.ood_amp;
  out25[21] = r.ood_silence;
  out25[22] = r.think_max_u;
  out25[23] = r.mean_atp;
  out25[24] = r.active_cols;
  *hash_out = r.trace_hash;
}

void av7_sparse_eval(const float *dna, int arm, uint64_t seed, int cap_override, double *out3) {
  av7::SparseScaleResult sr = av7::evaluate_sparse_512(dna, arm, seed, cap_override);
  out3[0] = sr.mean_match;
  out3[1] = sr.mastered_512;
  out3[2] = sr.active_cols;
}

void av7_math_audit(const float *dna, int arm, double *out5) {
  av7::Gene g;
  g.load(dna, arm);
  av7::Rng rng(20267001ULL + uint64_t(arm));

  double max_odd = 0.0, max_zero = 0.0;
  for (int i = 0; i < 100000; i++) {
    double w = 4.0 * (rng.uniform() * 2.0 - 1.0);
    double s1 = 2.0 * (rng.uniform() * 2.0 - 1.0);
    double s2 = 2.0 * (rng.uniform() * 2.0 - 1.0);
    double ue = 0.4 * (rng.uniform() * 2.0 - 1.0);
    double ctx = 0.2 + 1.8 * rng.uniform();
    double tau = 0.1 + 0.9 * rng.uniform();
    double dw1, ds1a, ds2a, dw2, ds1b, ds2b;
    g.change(w, s1, s2, ue, ctx, tau, dw1, ds1a, ds2a);
    g.change(-w, -s1, -s2, -ue, ctx, tau, dw2, ds1b, ds2b);
    double eo = std::max({std::fabs(dw1 + dw2), std::fabs(ds1a + ds1b), std::fabs(ds2a + ds2b)});
    if (eo > max_odd) max_odd = eo;
    double dw0, d10, d20;
    g.change(0.0, 0.0, 0.0, 0.0, ctx, tau, dw0, d10, d20);
    double ez = std::max({std::fabs(dw0), std::fabs(d10), std::fabs(d20)});
    if (ez > max_zero) max_zero = ez;
  }

  double max_perm_err = 0.0;
  auto *b1 = new av7::AV7Brain();
  auto *b2 = new av7::AV7Brain();
  for (int trial = 0; trial < 48; trial++) {
    int perm[av7::N_VOC] = {0, 1, 2, 3};
    av7::Rng prng(99500ULL + uint64_t(trial * 7919));
    for (int k = av7::N_VOC - 1; k > 0; k--) {
      int sw = int(prng.next_u64() % uint64_t(k + 1));
      std::swap(perm[k], perm[sw]);
    }
    b1->init(dna, arm, 32);
    b2->init(dna, arm, 32);
    for (int step = 0; step < 80; step++) {
      double cue[av7::B_AUD], aud[av7::B_AUD], sa[av7::B_AUD];
      for (int b = 0; b < av7::B_AUD; b++) {
        cue[b] = 0.4 * prng.uniform();
        aud[b] = 0.4 * prng.uniform();
        sa[b]  = 0.3 * prng.uniform();
      }
      double mp1[av7::N_VOC], mv1[av7::N_VOC], nz1[av7::N_VOC];
      double mp2[av7::N_VOC], mv2[av7::N_VOC], nz2[av7::N_VOC];
      for (int i = 0; i < av7::N_VOC; i++) {
        mp1[i] = prng.normal() * 0.4;
        mv1[i] = prng.normal() * 0.4;
        nz1[i] = prng.normal();
      }
      for (int i = 0; i < av7::N_VOC; i++) {
        mp2[i] = mp1[perm[i]];
        mv2[i] = mv1[perm[i]];
        nz2[i] = nz1[perm[i]];
      }
      bool listen = (step < 18);
      bool silent = (step >= 65 && step < 75);
      if (step == 70 && arm >= 2) {
        b1->has_inhib = b2->has_inhib = true;
        for (int i = 0; i < av7::N_VOC; i++) b1->inhib_u[i] = mp1[i];
        for (int i = 0; i < av7::N_VOC; i++) b2->inhib_u[i] = mp2[i];
      }
      double u1[av7::N_VOC], u2[av7::N_VOC];
      b1->tick(cue, aud, sa, mp1, mv1, nz1, !silent, !silent, listen, silent, step >= 45, u1);
      b2->tick(cue, aud, sa, mp2, mv2, nz2, !silent, !silent, listen, silent, step >= 45, u2);
      for (int i = 0; i < av7::N_VOC; i++) {
        double e = std::fabs(u2[i] - u1[perm[i]]);
        if (e > max_perm_err) max_perm_err = e;
      }
      double p1[av7::B_AUD], p2[av7::B_AUD];
      b1->predict_aud_from_u(mp1, p1);
      b2->predict_aud_from_u(mp2, p2);
      for (int b = 0; b < av7::B_AUD; b++) {
        double e = std::fabs(p2[b] - p1[b]);
        if (e > max_perm_err) max_perm_err = e;
      }
      double c1 = b1->curiosity_score(cue), c2 = b2->curiosity_score(cue);
      double ce = std::fabs(c1 - c2);
      if (ce > max_perm_err) max_perm_err = ce;
    }
  }

  // Timing at cap=32 AND full SparseCortex cap=4,096 populated!
  auto measure_p99 = [&](int cap_n) -> double {
    b1->init(dna, arm, cap_n);
    av7::Rng trng(777 + uint64_t(cap_n));
    for (int k = 0; k < cap_n; k++) {
      for (int j = 0; j < av7::B_AUD; j++) b1->center[k][j] = trng.uniform() * 1.2;
      b1->center[k][av7::B_AUD] = 0.0;
      b1->index_column(k, b1->center[k]);
    }
    b1->active = cap_n;
    b1->fwd_active = av7::M_FWD;
    double cue[av7::B_AUD]{0.3,0.2,0.1,0.4,0.2,0.5,0.1,0.3};
    double aud[av7::B_AUD]{0.2,0.3,0.4,0.1,0.3,0.2,0.4,0.1};
    double mp[av7::N_VOC]{0.1,-0.2,0.3,-0.1}, mv[av7::N_VOC]{}, nz[av7::N_VOC]{}, u[av7::N_VOC]{};
    std::vector<double> ts;
    ts.reserve(1500);
    for (int i = 0; i < 1500; i++) {
      auto t0 = std::chrono::steady_clock::now();
      b1->tick(cue, aud, aud, mp, mv, nz, true, true, false, false, true, u);
      auto t1 = std::chrono::steady_clock::now();
      ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[int(ts.size() * 0.99)];
  };
  double p99_32 = measure_p99(32);
  double p99_4096 = measure_p99(4096);
  delete b1;
  delete b2;

  out5[0] = max_perm_err;
  out5[1] = max_odd;
  out5[2] = max_zero;
  out5[3] = p99_32;
  out5[4] = p99_4096;
}
}
