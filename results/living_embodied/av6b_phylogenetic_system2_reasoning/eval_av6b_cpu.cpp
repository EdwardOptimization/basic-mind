#define AV_USE_DOUBLE
#include "av6b_core.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

void av6b_cpu_eval(const float *dna, int arm, uint64_t seed, int cap_override,
                   double *out22, uint64_t *hash_out) {
  av6b::AV6BResult r = av6b::evaluate_av6b(dna, arm, seed, cap_override, true);
  out22[0]  = r.fitness;
  out22[1]  = r.skill_raw;
  out22[2]  = r.hop1_acc;
  out22[3]  = r.hop2_acc;
  out22[4]  = r.hop3_acc;
  out22[5]  = r.hop4_unseen_acc;
  out22[6]  = r.hop3_match;
  out22[7]  = r.hop4_unseen_match;
  out22[8]  = r.steps_hop1;
  out22[9]  = r.steps_hop2;
  out22[10] = r.steps_hop3;
  out22[11] = r.steps_hop4;
  out22[12] = r.rel_acc;
  out22[13] = r.rel_match;
  out22[14] = r.trap_safe_match;
  out22[15] = r.trap_bad_match;
  out22[16] = r.trap_avoid_rate;
  out22[17] = r.ood_amp;
  out22[18] = r.ood_silence;
  out22[19] = r.think_max_u;
  out22[20] = r.mean_atp;
  out22[21] = r.active_cols;
  *hash_out = r.trace_hash;
}

void av6b_math_audit(const float *dna, int arm, double *out4) {
  av6b::Gene g;
  g.load(dna, arm);
  av6b::Rng rng(20266701ULL + uint64_t(arm));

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
  for (int trial = 0; trial < 48; trial++) {
    int perm[av6b::N_VOC] = {0, 1, 2, 3};
    av6b::Rng prng(99200ULL + uint64_t(trial * 7919));
    for (int k = av6b::N_VOC - 1; k > 0; k--) {
      int sw = int(prng.next_u64() % uint64_t(k + 1));
      std::swap(perm[k], perm[sw]);
    }
    av6b::AV6BBrain b1, b2;
    b1.init(dna, arm, 24);
    b2.init(dna, arm, 24);
    for (int step = 0; step < 90; step++) {
      double cue[av6b::B_AUD], aud[av6b::B_AUD], sa[av6b::B_AUD];
      for (int b = 0; b < av6b::B_AUD; b++) {
        cue[b] = 0.4 * prng.uniform();
        aud[b] = 0.4 * prng.uniform();
        sa[b]  = 0.3 * prng.uniform();
      }
      double mp1[av6b::N_VOC], mv1[av6b::N_VOC], nz1[av6b::N_VOC];
      double mp2[av6b::N_VOC], mv2[av6b::N_VOC], nz2[av6b::N_VOC];
      for (int i = 0; i < av6b::N_VOC; i++) {
        mp1[i] = prng.normal() * 0.4;
        mv1[i] = prng.normal() * 0.4;
        nz1[i] = prng.normal();
      }
      for (int i = 0; i < av6b::N_VOC; i++) {
        mp2[i] = mp1[perm[i]];
        mv2[i] = mv1[perm[i]];
        nz2[i] = nz1[perm[i]];
      }
      bool listen = (step < 18);
      bool silent = (step >= 70 && step < 80);
      if (step == 75 && arm == 3) {
        b1.has_inhib = b2.has_inhib = true;
        for (int i = 0; i < av6b::N_VOC; i++) b1.inhib_u[i] = mp1[i];
        for (int i = 0; i < av6b::N_VOC; i++) b2.inhib_u[i] = mp2[i];
      }
      double u1[av6b::N_VOC], u2[av6b::N_VOC];
      b1.tick(cue, aud, sa, mp1, mv1, nz1, !silent, !silent, listen, silent, step >= 50, u1);
      b2.tick(cue, aud, sa, mp2, mv2, nz2, !silent, !silent, listen, silent, step >= 50, u2);
      for (int i = 0; i < av6b::N_VOC; i++) {
        double e = std::fabs(u2[i] - u1[perm[i]]);
        if (e > max_perm_err) max_perm_err = e;
      }
      double p1[av6b::B_AUD], p2[av6b::B_AUD];
      b1.predict_aud_from_u(mp1, p1);
      b2.predict_aud_from_u(mp2, p2);
      for (int b = 0; b < av6b::B_AUD; b++) {
        double e = std::fabs(p2[b] - p1[b]);
        if (e > max_perm_err) max_perm_err = e;
      }
    }
  }

  av6b::AV6BBrain bt;
  bt.init(dna, arm, 32);
  bt.active = 32;
  bt.fwd_active = av6b::M_FWD;
  double cue[av6b::B_AUD]{0.3,0.2,0.1,0.4,0.2,0.5,0.1,0.3};
  double aud[av6b::B_AUD]{0.2,0.3,0.4,0.1,0.3,0.2,0.4,0.1};
  double mp[av6b::N_VOC]{0.1,-0.2,0.3,-0.1}, mv[av6b::N_VOC]{}, nz[av6b::N_VOC]{}, u[av6b::N_VOC]{};
  std::vector<double> ts;
  ts.reserve(2000);
  for (int i = 0; i < 2000; i++) {
    auto t0 = std::chrono::steady_clock::now();
    bt.tick(cue, aud, aud, mp, mv, nz, true, true, false, false, true, u);
    auto t1 = std::chrono::steady_clock::now();
    ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(ts.begin(), ts.end());
  double p99_ms = ts[int(ts.size() * 0.99)];

  out4[0] = max_perm_err;
  out4[1] = max_odd;
  out4[2] = max_zero;
  out4[3] = p99_ms;
}
}
