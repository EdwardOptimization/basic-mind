#ifndef AV_USE_DOUBLE
#define AV_USE_DOUBLE
#endif
#include "av2c_core.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace av2c;

extern "C" {
int av2c_cpu_sizeof_result() { return int(sizeof(AV2CResult)); }

int av2c_cpu_eval_batch(const float *dnas, const int *arms, const uint64_t *seeds,
                        int n_lives, int cap_override, int run_scaling_suite,
                        AV2CResult *out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int idx = 0; idx < n_lives; idx++) {
    out[idx] = evaluate_av2c(dnas + idx * G_PAD, arms[idx], seeds[idx],
                             cap_override, run_scaling_suite != 0);
  }
  return 0;
}

void av2c_cpu_math_audit(const float *dna, int arm, double *out_m) {
  Rng rng(91234ULL + uint64_t(arm));
  double max_perm = 0.0;
  int bp[4] = {0,1,2,3};
  std::vector<std::array<int,4>> perms;
  do {
    if (!(bp[0]==0&&bp[1]==1&&bp[2]==2&&bp[3]==3)) perms.push_back({bp[0],bp[1],bp[2],bp[3]});
  } while (std::next_permutation(bp, bp + 4));

  for (int tr = 0; tr < 48; tr++) {
    auto pm = perms[tr % perms.size()];
    AV2CBrain b0, b1;
    b0.init(dna, arm, 16); b1.init(dna, arm, 16);
    for (int t = 0; t < 150; t++) {
      double vis[B_VIS], aud[B_AUD], mp[N_VOC], mv[N_VOC], nz[N_VOC];
      double mpp[N_VOC], mvp[N_VOC], nzp[N_VOC], u0[N_VOC], u1[N_VOC];
      for (int j = 0; j < B_VIS; j++) vis[j] = rng.normal() * 0.5;
      for (int j = 0; j < B_AUD; j++) aud[j] = std::fabs(rng.normal() * 0.3);
      for (int i = 0; i < N_VOC; i++) { mp[i]=rng.normal()*0.3; mv[i]=rng.normal()*0.5; nz[i]=rng.normal(); }
      for (int i = 0; i < N_VOC; i++) { mpp[i]=mp[pm[i]]; mvp[i]=mv[pm[i]]; nzp[i]=nz[pm[i]]; }
      bool listen = (t % 40) < 15;
      b0.tick(vis, aud, mp, mv, nz, true, true, listen, u0);
      b1.tick(vis, aud, mpp, mvp, nzp, true, true, listen, u1);
      for (int i = 0; i < N_VOC; i++) max_perm = std::max(max_perm, std::fabs(u1[i] - u0[pm[i]]));
    }
  }
  Gene g; g.load(dna, arm);
  double max_odd = 0.0, max_zero = 0.0;
  for (int t = 0; t < 100000; t++) {
    double w=rng.normal()*2, s1=rng.normal(), s2=rng.normal(), ue=rng.normal();
    double ctx=0.5+rng.uniform()*1.5, tau=0.1+rng.uniform();
    double d1,e1,f1,d2,e2,f2;
    g.change(w,s1,s2,ue,ctx,tau,d1,e1,f1);
    g.change(-w,-s1,-s2,-ue,ctx,tau,d2,e2,f2);
    max_odd = std::max(max_odd, std::max({std::fabs(d1+d2), std::fabs(e1+e2), std::fabs(f1+f2)}));
    g.change(0,0,0,0,ctx,tau,d1,e1,f1);
    max_zero = std::max(max_zero, std::fabs(d1)+std::fabs(e1)+std::fabs(f1));
  }
  // p99 tick latency at cap=64!
  AV2CBrain br; br.init(dna, arm, 64);
  std::vector<double> times(2000);
  double vis[B_VIS]{}, aud[B_AUD]{}, mp[N_VOC]{}, mv[N_VOC]{}, nz[N_VOC]{}, u[N_VOC]{};
  for (int t = 0; t < 2000; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = 0.4 * std::sin(0.06 * t + j);
    for (int j = 0; j < B_AUD; j++) aud[j] = 0.25 * (1.0 + std::cos(0.05 * t + j));
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    auto t0 = std::chrono::steady_clock::now();
    br.tick(vis, aud, mp, mv, nz, true, true, (t % 80) < 25, u);
    auto t1 = std::chrono::steady_clock::now();
    times[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  std::sort(times.begin(), times.end());
  out_m[0] = max_perm; out_m[1] = max_odd; out_m[2] = max_zero; out_m[3] = times[int(0.99 * times.size())];
}
}
