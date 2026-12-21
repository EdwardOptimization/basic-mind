#define AV_USE_DOUBLE
#include "av_core.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace av1;

extern "C" {

int av_cpu_sizeof_result() { return int(sizeof(LifeResult)); }

int av_cpu_eval_batch(const float *dnas, const int *arms, const uint64_t *seeds,
                      int n_lives, int full_blind, int cap_override,
                      int freeze_after_babble, int shuffle_demo,
                      LifeResult *out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int idx = 0; idx < n_lives; idx++) {
    out[idx] = evaluate_life(dnas + idx * G_PAD, arms[idx], seeds[idx],
                             full_blind != 0, cap_override,
                             freeze_after_babble != 0, shuffle_demo != 0);
  }
  return 0;
}

// Mathematical invariant & latency audit (48 channel permutations, 100k odd/zero-drift, rest silence, p99 latency)
void av_cpu_math_audit(const float *dna, int arm, double *out_metrics) {
  // 0: max_perm_err, 1: max_odd_err, 2: max_zero_drift, 3: rest_silence_amp, 4: p99_ms
  Rng rng(71234ULL + uint64_t(arm));
  double max_perm_err = 0.0;

  // All 23 non-identity permutations of 4 channels x 2 random streams (+2 extra = 48 checks)
  int base_p[4] = {0, 1, 2, 3};
  std::vector<std::array<int, 4>> perms;
  do {
    if (!(base_p[0] == 0 && base_p[1] == 1 && base_p[2] == 2 && base_p[3] == 3))
      perms.push_back({base_p[0], base_p[1], base_p[2], base_p[3]});
  } while (std::next_permutation(base_p, base_p + 4));

  for (int trial = 0; trial < 48; trial++) {
    auto perm = perms[trial % perms.size()];
    AVBrain b0, b1;
    b0.init(dna, arm, 16);
    b1.init(dna, arm, 16);
    for (int t = 0; t < 200; t++) {
      double vis[B_VIS], aud[B_AUD], mpos[N_CH], mvel[N_CH], nz[N_CH];
      double mpos_p[N_CH], mvel_p[N_CH], nz_p[N_CH];
      for (int j = 0; j < B_VIS; j++) vis[j] = rng.normal() * 0.5;
      for (int j = 0; j < B_AUD; j++) aud[j] = std::fabs(rng.normal() * 0.3);
      for (int i = 0; i < N_CH; i++) {
        mpos[i] = rng.normal() * 0.3;
        mvel[i] = rng.normal() * 0.5;
        nz[i] = rng.normal();
      }
      for (int i = 0; i < N_CH; i++) {
        mpos_p[i] = mpos[perm[i]];
        mvel_p[i] = mvel[perm[i]];
        nz_p[i] = nz[perm[i]];
      }
      bool listen = (t % 40) < 15;
      double u0[N_CH], u1[N_CH];
      b0.tick(vis, aud, mpos, mvel, nz, true, true, listen, u0);
      b1.tick(vis, aud, mpos_p, mvel_p, nz_p, true, true, listen, u1);
      for (int i = 0; i < N_CH; i++) {
        double err = std::fabs(u1[i] - u0[perm[i]]);
        if (err > max_perm_err) max_perm_err = err;
      }
    }
  }

  // 100,000 odd-symmetry & zero-drift checks on Gene::change
  Gene g;
  g.load(dna, arm);
  double max_odd = 0.0, max_zero = 0.0;
  for (int t = 0; t < 100000; t++) {
    double w = rng.normal() * 2.0, s1 = rng.normal(), s2 = rng.normal(), ue = rng.normal();
    double ctx = 0.5 + rng.uniform() * 1.5, tau = 0.1 + rng.uniform();
    double dw1, ds11, ds21, dw2, ds12, ds22;
    g.change(w, s1, s2, ue, ctx, tau, dw1, ds11, ds21);
    g.change(-w, -s1, -s2, -ue, ctx, tau, dw2, ds12, ds22);
    max_odd = std::max(max_odd, std::fabs(dw1 + dw2));
    max_odd = std::max(max_odd, std::fabs(ds11 + ds12));
    max_odd = std::max(max_odd, std::fabs(ds21 + ds22));
    double dw0, ds10, ds20;
    g.change(0.0, 0.0, 0.0, 0.0, ctx, tau, dw0, ds10, ds20);
    max_zero = std::max(max_zero, std::fabs(dw0) + std::fabs(ds10) + std::fabs(ds20));
  }

  // Rest silence check: u = 0 => amp == 0.0 strictly
  AVWorld w;
  w.init(99999ULL, false);
  double zero_y[N_CH]{}, spec[B_AUD]{}, rest_amp = 1.0;
  w.synthesize_cochlea(zero_y, 0.0, spec, rest_amp);

  // p99 single-tick latency over 2,000 ticks
  AVBrain br;
  br.init(dna, arm, 16);
  std::vector<double> times(2000);
  double vis[B_VIS]{}, aud[B_AUD]{}, mpos[N_CH]{}, mvel[N_CH]{}, nz[N_CH]{}, u[N_CH]{};
  for (int t = 0; t < 2000; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = 0.3 * std::sin(0.05 * t + j);
    for (int j = 0; j < B_AUD; j++) aud[j] = 0.2 * (1.0 + std::cos(0.07 * t + j));
    for (int i = 0; i < N_CH; i++) nz[i] = rng.normal();
    auto t0 = std::chrono::steady_clock::now();
    br.tick(vis, aud, mpos, mvel, nz, true, true, (t % 100) < 30, u);
    auto t1 = std::chrono::steady_clock::now();
    times[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  std::sort(times.begin(), times.end());
  double p99 = times[int(0.99 * times.size())];

  out_metrics[0] = max_perm_err;
  out_metrics[1] = max_odd;
  out_metrics[2] = max_zero;
  out_metrics[3] = rest_amp;
  out_metrics[4] = p99;
}

} // extern "C"
