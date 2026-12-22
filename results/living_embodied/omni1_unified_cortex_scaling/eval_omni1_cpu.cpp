#define OMNI_USE_DOUBLE
#include "omni1_core.hpp"
#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>

using namespace omni1;

extern "C" void omni1_cpu_eval(const float *dna, int arm_id, uint64_t seed, int cap_override,
                               double *out16, uint64_t *out_hash) {
  auto buf = std::make_unique<Omni1EvalBuf>();
  Omni1Metrics m;
  evaluate_omni1_buf(dna, arm_id, seed, cap_override, *buf, m);
  out16[0]  = m.fitness;
  out16[1]  = m.skill_raw;
  out16[2]  = m.vis_shift_cos;
  out16[3]  = m.vis_onset_cos;
  out16[4]  = m.vis_vowel_cos;
  out16[5]  = m.vis_id_acc;
  out16[6]  = m.onset_id_acc;
  out16[7]  = m.unseen_echo_cos;
  out16[8]  = m.chain_acc;
  out16[9]  = m.chain_cos;
  out16[10] = m.chain_hops;
  out16[11] = m.direct_hops;
  out16[12] = m.ood_amp;
  out16[13] = m.ood_silence;
  out16[14] = m.think_max_u;
  out16[15] = m.active_cols;
  if (out_hash) *out_hash = m.trace_hash;
}

extern "C" void omni1_sparse256_eval(const float *dna, int arm_id, uint64_t seed, int cap_n, double *out3) {
  auto buf = std::make_unique<Omni1EvalBuf>();
  evaluate_omni1_sparse256(dna, arm_id, seed, cap_n, *buf, out3);
}

// Engineering & Mathematical Invariance Audit on the SINGLE zero-switch 50 Hz step() interface!
extern "C" void omni1_math_audit(const float *dna, int arm_id, double *out5) {
  Gene g;
  g.load(dna, arm_id);
  Rng rng(20260909ULL);

  double max_odd = 0.0, max_zero = 0.0;
  for (int i = 0; i < 100000; i++) {
    double w = rng.normal(), s1 = rng.normal(), s2 = rng.normal(), ue = rng.normal();
    double ctx = 0.5 + rng.uniform(), tau = rng.uniform();
    double dw1, ds1a, ds2a, dw2, ds1b, ds2b;
    g.change(w, s1, s2, ue, ctx, tau, dw1, ds1a, ds2a);
    g.change(-w, -s1, -s2, -ue, ctx, tau, dw2, ds1b, ds2b);
    max_odd = std::max(max_odd, std::fabs(dw1 + dw2));
    max_odd = std::max(max_odd, std::fabs(ds1a + ds1b));
    max_odd = std::max(max_odd, std::fabs(ds2a + ds2b));
    double dw0, d10, d20;
    g.change(0.0, 0.0, 0.0, 0.0, ctx, tau, dw0, d10, d20);
    max_zero = std::max(max_zero, std::fabs(dw0) + std::fabs(d10) + std::fabs(d20));
  }

  // 48 random 10-channel permutations through the FULL zero-switch 50 Hz step()!
  double max_perm = 0.0;
  auto b_ref = std::make_unique<OmniBrain>();
  auto b_prm = std::make_unique<OmniBrain>();
  Retina24 ret;
  for (int trial = 0; trial < 48; trial++) {
    int perm[N_VOC];
    for (int i = 0; i < N_VOC; i++) perm[i] = i;
    for (int i = N_VOC - 1; i > 0; i--) {
      int j = int(rng.next_u64() % uint64_t(i + 1));
      std::swap(perm[i], perm[j]);
    }
    b_ref->init(dna, arm_id, 24);
    b_prm->init(dna, arm_id, 24);
    b_ref->g.eps0 = 0.0;
    b_prm->g.eps0 = 0.0;

    double aud[B_AUD], paud[B_AUD], mref[N_VOC], mprm[N_VOC];
    for (int b = 0; b < B_AUD; b++) paud[b] = 0.0;
    for (int t = 0; t < 16; t++) {
      for (int b = 0; b < B_AUD; b++) aud[b] = 0.1 + 0.4 * rng.uniform();
      for (int i = 0; i < N_VOC; i++) mref[i] = 0.6 * rng.normal();
      for (int i = 0; i < N_VOC; i++) mprm[perm[i]] = mref[i];
      b_ref->update_dorsal(aud, paud, mref, 0.25);
      b_prm->update_dorsal(aud, paud, mprm, 0.25);
      b_ref->update_forward(mref, aud, 0.25);
      b_prm->update_forward(mprm, aud, 0.25);
      for (int b = 0; b < B_AUD; b++) paud[b] = aud[b];
    }
    Rng r1(888), r2(888);
    ret.render_object(trial % 6, 10.0, 10.0, rng);
    double uref[N_VOC], uprm[N_VOC];
    // Listen phase (16 ticks external sound) + imitate phase (16 ticks!)
    for (int t = 0; t < 32; t++) {
      for (int b = 0; b < B_AUD; b++) aud[b] = (t < 16) ? (0.12 + 0.3 * rng.uniform()) : 0.0;
      for (int i = 0; i < N_VOC; i++) mref[i] = (t < 16) ? 0.0 : (0.4 * rng.normal());
      for (int i = 0; i < N_VOC; i++) mprm[perm[i]] = mref[i];
      b_ref->step(ret, aud, mref, true, r1, uref);
      b_prm->step(ret, aud, mprm, true, r2, uprm);
      for (int i = 0; i < N_VOC; i++) max_perm = std::max(max_perm, std::fabs(uref[i] - uprm[perm[i]]));
    }
  }

  auto bench_cap = [&](int cap_n) -> double {
    auto bt = std::make_unique<OmniBrain>();
    bt->init(dna, arm_id, cap_n);
    Retina24 r_img;
    r_img.render_object(0, 12.0, 12.0, rng);
    double aud[B_AUD], uout[N_VOC], mpos[N_VOC];
    for (int b = 0; b < B_AUD; b++) aud[b] = 0.0;
    for (int i = 0; i < N_VOC; i++) mpos[i] = 0.2;
    if (cap_n == 4096) {
      bt->active = 4096;
      for (int k = 0; k < 4096; k++) {
        for (int j = 0; j < L3_DIM; j++) bt->center[k][j] = rng.uniform();
        bt->index_column(k, bt->center[k]);
      }
    }
    bt->speaking_cycle = true;
    std::vector<double> lat(800);
    for (int t = 0; t < 800; t++) {
      bt->speaking_cycle = true;
      auto t0 = std::chrono::steady_clock::now();
      bt->step(r_img, aud, mpos, false, rng, uout);
      auto t1 = std::chrono::steady_clock::now();
      lat[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(lat.begin(), lat.end());
    return lat[size_t(lat.size() * 0.99)];
  };

  out5[0] = max_perm;
  out5[1] = max_odd;
  out5[2] = max_zero;
  out5[3] = bench_cap(32);
  out5[4] = bench_cap(4096);
}
