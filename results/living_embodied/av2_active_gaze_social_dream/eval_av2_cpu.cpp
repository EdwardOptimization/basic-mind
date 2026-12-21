#ifndef AV_USE_DOUBLE
#define AV_USE_DOUBLE
#endif
#include "av2_core.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace av2;

extern "C" {

int av2_cpu_sizeof_result() { return int(sizeof(AV2Result)); }

int av2_cpu_eval_batch(const float *dnas, const int *arms, const uint64_t *seeds,
                       int n_lives, int full_blind, int cap_override,
                       int freeze_after_babble, int freeze_gaze,
                       int run_20concept_scale, int run_dialogue, int mute_dialogue,
                       AV2Result *out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int idx = 0; idx < n_lives; idx++) {
    out[idx] = evaluate_av2(dnas + idx * G_PAD, arms[idx], seeds[idx],
                            full_blind != 0, cap_override,
                            freeze_after_babble != 0, freeze_gaze != 0,
                            run_20concept_scale != 0, run_dialogue != 0, mute_dialogue != 0);
  }
  return 0;
}

void av2_cpu_math_audit(const float *dna, int arm, double *out_m) {
  // 0: perm_err_48, 1: odd_err_100k, 2: zero_drift_100k, 3: dream_overt_silence, 4: p99_ms
  Rng rng(81234ULL + uint64_t(arm));
  double max_perm = 0.0;
  int bp[4] = {0, 1, 2, 3};
  std::vector<std::array<int, 4>> perms;
  do {
    if (!(bp[0]==0 && bp[1]==1 && bp[2]==2 && bp[3]==3)) perms.push_back({bp[0],bp[1],bp[2],bp[3]});
  } while (std::next_permutation(bp, bp + 4));

  for (int tr = 0; tr < 48; tr++) {
    auto pm = perms[tr % perms.size()];
    AV2Brain b0, b1;
    b0.init(dna, arm, 16);
    b1.init(dna, arm, 16);
    for (int t = 0; t < 160; t++) {
      double vis[B_VIS], per[2], aud[B_AUD], mpos[N_VOC], mvel[N_VOC], nz[N_VOC];
      double mpos_p[N_VOC], mvel_p[N_VOC], nz_p[N_VOC];
      for (int j = 0; j < B_VIS; j++) vis[j] = rng.normal() * 0.5;
      per[0] = rng.normal() * 0.3; per[1] = rng.normal() * 0.3;
      for (int j = 0; j < B_AUD; j++) aud[j] = std::fabs(rng.normal() * 0.3);
      for (int i = 0; i < N_VOC; i++) { mpos[i] = rng.normal()*0.3; mvel[i] = rng.normal()*0.5; nz[i] = rng.normal(); }
      for (int i = 0; i < N_VOC; i++) { mpos_p[i] = mpos[pm[i]]; mvel_p[i] = mvel[pm[i]]; nz_p[i] = nz[pm[i]]; }
      double soc = rng.uniform();
      bool listen = (t % 40) < 15;
      double u0[N_VOC], u1[N_VOC], gd0[N_GAZE], gd1[N_GAZE];
      b0.tick(vis, per, aud, soc, mpos, mvel, nz, true, true, listen, false, false, u0, gd0);
      b1.tick(vis, per, aud, soc, mpos_p, mvel_p, nz_p, true, true, listen, false, false, u1, gd1);
      for (int i = 0; i < N_VOC; i++) max_perm = std::max(max_perm, std::fabs(u1[i] - u0[pm[i]]));
    }
  }

  Gene g; g.load(dna, arm);
  double max_odd = 0.0, max_zero = 0.0;
  for (int t = 0; t < 100000; t++) {
    double w = rng.normal()*2, s1 = rng.normal(), s2 = rng.normal(), ue = rng.normal();
    double ctx = 0.5 + rng.uniform()*1.5, tau = 0.1 + rng.uniform();
    double dw1, ds11, ds21, dw2, ds12, ds22;
    g.change(w, s1, s2, ue, ctx, tau, dw1, ds11, ds21);
    g.change(-w, -s1, -s2, -ue, ctx, tau, dw2, ds12, ds22);
    max_odd = std::max(max_odd, std::fabs(dw1 + dw2));
    max_odd = std::max(max_odd, std::fabs(ds11 + ds12));
    max_odd = std::max(max_odd, std::fabs(ds21 + ds22));
    double dw0, ds10, ds20;
    g.change(0, 0, 0, 0, ctx, tau, dw0, ds10, ds20);
    max_zero = std::max(max_zero, std::fabs(dw0) + std::fabs(ds10) + std::fabs(ds20));
  }

  // Verify overt-silent dream mode produces STRICT 0.0 overt vocal muscle output!
  AV2Brain bd; bd.init(dna, arm, 16);
  double vis[B_VIS]{0.5, -0.4, 0.3, 0.2, -0.5, 0.1, 0.4, -0.2};
  double per[2]{0.3, -0.2}, aud[B_AUD]{0.3, 0.5, 0.2, 0.1, 0.4, 0.3, 0.1, 0.05};
  double mpos[N_VOC]{}, mvel[N_VOC]{}, nz[N_VOC]{0.5, -0.5, 0.3, -0.2}, u[N_VOC]{}, gd[N_GAZE]{};
  double max_dream_u = 0.0;
  for (int t = 0; t < 100; t++) {
    bd.tick(vis, per, aud, 0.0, mpos, mvel, nz, true, true, false, true, true, u, gd);
    for (int i = 0; i < N_VOC; i++) max_dream_u = std::max(max_dream_u, std::fabs(u[i]));
  }

  // p99 single-tick latency
  AV2Brain br; br.init(dna, arm, 16);
  std::vector<double> times(2000);
  for (int t = 0; t < 2000; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = 0.3 * std::sin(0.05 * t + j);
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    auto t0 = std::chrono::steady_clock::now();
    br.tick(vis, per, aud, 0.5, mpos, mvel, nz, true, true, (t % 100) < 30, false, false, u, gd);
    auto t1 = std::chrono::steady_clock::now();
    times[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  std::sort(times.begin(), times.end());
  out_m[0] = max_perm;
  out_m[1] = max_odd;
  out_m[2] = max_zero;
  out_m[3] = max_dream_u;
  out_m[4] = times[int(0.99 * times.size())];
}

} // extern "C"
