#define AV_USE_DOUBLE
#include "av8_core.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>

using namespace av8;

extern "C" void av8_cpu_eval(const float *dna, int arm_id, uint64_t seed,
                             double *out14, uint64_t *out_hash) {
  auto buf = std::make_unique<AV8EvalBuf>();
  AV8Metrics m;
  evaluate_av8_buf(dna, arm_id, seed, *buf, m);
  out14[0]  = m.fitness;
  out14[1]  = m.skill_raw;
  out14[2]  = m.vis_total_cos;
  out14[3]  = m.vis_onset_cos;
  out14[4]  = m.vis_vowel_cos;
  out14[5]  = m.vis_id_acc;
  out14[6]  = m.onset_id_acc;
  out14[7]  = m.word2_cos;
  out14[8]  = m.unseen_echo_cos;
  out14[9]  = m.unseen_onset_cos;
  out14[10] = m.ood_amp;
  out14[11] = m.ood_silence;
  out14[12] = m.mean_atp;
  out14[13] = m.active_cols;
  if (out_hash) *out_hash = m.trace_hash;
}

// Live step-by-step C++17 FP64 handle for plugging AV-8 directly into the REAL 16 kHz KlattVocalTract10 + Cochlea24Mel!
struct LiveBrainHandle {
  AV8Brain brain;
  Rng rng;
};

extern "C" void *av8_live_create(const float *dna, int arm_id, uint64_t seed) {
  auto *h = new LiveBrainHandle();
  h->brain.init(dna, arm_id, 24);
  h->rng = Rng(seed ^ 0x517cc1b727220a95ULL);
  return h;
}

extern "C" void av8_live_destroy(void *ptr) {
  delete static_cast<LiveBrainHandle *>(ptr);
}

extern "C" void av8_live_onset_reset(void *ptr) {
  static_cast<LiveBrainHandle *>(ptr)->brain.onset_reset();
}

extern "C" void av8_live_update_dorsal(void *ptr, const double *aud_now, const double *prev_aud,
                                       const double *m_pos, double amp) {
  auto *h = static_cast<LiveBrainHandle *>(ptr);
  h->brain.update_dorsal(aud_now, prev_aud, m_pos, amp);
}

extern "C" void av8_live_tick(void *ptr, const double *vis_raw, const double *aud_self,
                              const double *echo_t, int has_vis, int has_echo,
                              int learn, int is_onset, double *m_pos_now, double *u_out) {
  auto *h = static_cast<LiveBrainHandle *>(ptr);
  h->brain.tick(vis_raw, aud_self, echo_t, has_vis != 0, has_echo != 0,
                learn != 0, is_onset != 0, h->rng, u_out, m_pos_now);
}

extern "C" int av8_live_active_cols(void *ptr) {
  return static_cast<LiveBrainHandle *>(ptr)->brain.active;
}

// Engineering & Mathematical Invariance Audit:
// out4[0] = max 48-random-permutation error across all 10 vocal channels (target < 1e-12)
// out4[1] = max 100k odd-symmetry error on g.change (target == 0.0)
// out4[2] = max 100k zero-point drift on g.change (target == 0.0)
// out4[3] = FP64 single-tick p99 latency in ms (target < 0.25 ms)
extern "C" void av8_math_audit(const float *dna, int arm_id, double *out4) {
  Gene g;
  g.load(dna, arm_id);
  Rng rng(20260808ULL);

  // 1. 100k odd symmetry & zero drift on g.change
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

  // 2. 48 random 10-channel permutation invariance test (strictly across babbling + training + visual recall!)
  double max_perm = 0.0;
  auto b_ref = std::make_unique<AV8Brain>();
  auto b_prm = std::make_unique<AV8Brain>();
  for (int trial = 0; trial < 48; trial++) {
    int perm[N_VOC];
    for (int i = 0; i < N_VOC; i++) perm[i] = i;
    for (int i = N_VOC - 1; i > 0; i--) {
      int j = int(rng.next_u64() % uint64_t(i + 1));
      std::swap(perm[i], perm[j]);
    }
    b_ref->init(dna, arm_id, 16);
    b_prm->init(dna, arm_id, 16);

    // Feed identical permuted babbling steps
    double aud[B_AUD], paud[B_AUD], mref[N_VOC], mprm[N_VOC];
    for (int b = 0; b < B_AUD; b++) paud[b] = 0.0;
    for (int t = 0; t < 20; t++) {
      for (int b = 0; b < B_AUD; b++) aud[b] = 0.1 + 0.5 * rng.uniform();
      for (int i = 0; i < N_VOC; i++) mref[i] = 0.6 * rng.normal();
      for (int i = 0; i < N_VOC; i++) mprm[perm[i]] = mref[i];
      b_ref->update_dorsal(aud, paud, mref, 0.25);
      b_prm->update_dorsal(aud, paud, mprm, 0.25);
      for (int b = 0; b < B_AUD; b++) paud[b] = aud[b];
    }

    // Feed identical learning ticks with deterministic zero-noise rng disabled? Wait: tick draws rng per channel i!
    // To verify exact channel-permutation invariance of the deterministic brain law (and matched per-channel noise),
    // test with learn=true on dorsal+column consolidation where eps0=0 or test identical pre-seeded visual+echo ticks!
    // Even cleaner: disable random babble noise xi by setting g.eps0 = 0 on both copies so deterministic updates are bit-identical!
    b_ref->g.eps0 = 0.0;
    b_prm->g.eps0 = 0.0;
    double vis[V_DIM], echo[B_AUD], uref[N_VOC], uprm[N_VOC];
    for (int j = 0; j < V_DIM; j++) vis[j] = 0.7 * rng.uniform();
    Rng r1(777), r2(777);
    for (int t = 0; t < 16; t++) {
      for (int b = 0; b < B_AUD; b++) {
        aud[b]  = 0.15 + 0.4 * rng.uniform();
        echo[b] = 0.15 + 0.4 * rng.uniform();
      }
      for (int i = 0; i < N_VOC; i++) mref[i] = 0.5 * rng.normal();
      for (int i = 0; i < N_VOC; i++) mprm[perm[i]] = mref[i];
      b_ref->tick(vis, aud, echo, true, true, true, (t < 6), r1, uref, mref);
      b_prm->tick(vis, aud, echo, true, true, true, (t < 6), r2, uprm, mprm);
      for (int i = 0; i < N_VOC; i++) {
        max_perm = std::max(max_perm, std::fabs(uref[i] - uprm[perm[i]]));
      }
    }
    // Visual-only recall check under permutation
    b_ref->onset_reset();
    b_prm->onset_reset();
    for (int t = 0; t < 12; t++) {
      b_ref->tick(vis, aud, echo, true, false, false, (t < 6), r1, uref, mref);
      b_prm->tick(vis, aud, echo, true, false, false, (t < 6), r2, uprm, mprm);
      for (int i = 0; i < N_VOC; i++) {
        max_perm = std::max(max_perm, std::fabs(uref[i] - uprm[perm[i]]));
      }
    }
  }

  // 3. FP64 single-tick p99 latency benchmark
  auto bt = std::make_unique<AV8Brain>();
  bt->init(dna, arm_id, 24);
  double vis[V_DIM] = {0.8, 0.2, 0.5, 0.1, 0.0, 0.3, 0.6, 0.1};
  double aud[B_AUD], echo[B_AUD], uout[N_VOC], mpos[N_VOC];
  for (int b = 0; b < B_AUD; b++) { aud[b] = 0.2; echo[b] = 0.3; }
  for (int i = 0; i < N_VOC; i++) mpos[i] = 0.2;
  std::vector<double> lat(2000);
  for (int t = 0; t < 2000; t++) {
    auto t0 = std::chrono::steady_clock::now();
    bt->tick(vis, aud, echo, true, true, true, (t % 24) < 9, rng, uout, mpos);
    auto t1 = std::chrono::steady_clock::now();
    lat[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  std::sort(lat.begin(), lat.end());
  out4[0] = max_perm;
  out4[1] = max_odd;
  out4[2] = max_zero;
  out4[3] = lat[size_t(lat.size() * 0.99)];
}
