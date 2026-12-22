#define OM11_USE_DOUBLE
#include "omni11_core.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>

extern "C" {

void omni11_cpu_eval_one(const float *dna, int arm_id, uint64_t seed, int cap_override,
                         double *out20, uint64_t *hash_out) {
  auto buf = std::make_unique<omni11::Omni11EvalBuf>();
  omni11::Omni11Metrics m;
  omni11::evaluate_omni11_buf(dna, arm_id, seed, cap_override, *buf, m);
  out20[0]  = m.fitness;
  out20[1]  = m.seen_comp_2s;
  out20[2]  = m.unseen_comp_2s;
  out20[3]  = m.unseen_comp_35s;
  out20[4]  = m.acc_color_unseen;
  out20[5]  = m.acc_shape_unseen;
  out20[6]  = m.hops_color;
  out20[7]  = m.hops_shape;
  out20[8]  = m.irr_old_acc;
  out20[9]  = m.irr_new_acc;
  out20[10] = m.ood_silence;
  out20[11] = m.unseen_echo_cos;
  out20[12] = m.turn_listen_prob;
  out20[13] = m.turn_echo_prob;
  out20[14] = m.social_early_acc;
  out20[15] = m.social_late_acc;
  out20[16] = m.cols_fac;
  out20[17] = m.cols_exp;
  out20[18] = m.cols_total;
  out20[19] = m.think_max_u;
  *hash_out = m.trace_hash;
}

void omni11_cpu_coscaling72_one(const float *dna, int arm_id, uint64_t seed,
                                int l3_cap_val, int l1_cap_val,
                                double *out7, uint64_t *hash_out) {
  auto buf = std::make_unique<omni11::Omni11EvalBuf>();
  omni11::Omni11ScalingMetrics m;
  omni11::evaluate_omni11_coscaling72(dna, arm_id, seed, l3_cap_val, l1_cap_val, *buf, m);
  out7[0] = m.all72_acc;
  out7[1] = m.wave1_retention;
  out7[2] = m.wave12_2shot_acc;
  out7[3] = m.wave12_4shot_acc;
  out7[4] = m.l1_used;
  out7[5] = m.l3_used;
  out7[6] = m.think_max_u;
  *hash_out = m.trace_hash;
}

void omni11_cpu_audit(const float *dna, int arm_id, double *out5) {
  omni11::Gene g;
  g.load(dna, arm_id);
  omni11::Rng rng(99117733ULL);

  double odd_max = 0.0;
  for (int i = 0; i < 100000; i++) {
    double w = 4.0 * (rng.uniform() - 0.5), s1 = 4.0 * (rng.uniform() - 0.5);
    double s2 = 4.0 * (rng.uniform() - 0.5), ue = 4.0 * (rng.uniform() - 0.5);
    double ctx = 0.5 + 3.0 * rng.uniform(), tau = 0.1 + 0.9 * rng.uniform();
    double dw1, ds1a, ds2a, dw2, ds1b, ds2b;
    g.change(w, s1, s2, ue, ctx, tau, dw1, ds1a, ds2a);
    g.change(-w, -s1, -s2, -ue, ctx, tau, dw2, ds1b, ds2b);
    double e1 = std::fabs(dw1 + dw2), e2 = std::fabs(ds1a + ds1b), e3 = std::fabs(ds2a + ds2b);
    if (e1 > odd_max) odd_max = e1;
    if (e2 > odd_max) odd_max = e2;
    if (e3 > odd_max) odd_max = e3;
  }

  double zero_max = 0.0;
  for (int i = 0; i < 100000; i++) {
    double dw, ds1, ds2;
    g.change(0.0, 0.0, 0.0, 0.0, 10.0 * rng.uniform(), rng.uniform(), dw, ds1, ds2);
    double e = std::fabs(dw) + std::fabs(ds1) + std::fabs(ds2);
    if (e > zero_max) zero_max = e;
  }

  auto b1 = std::make_unique<omni11::OmniField11>();
  auto b2 = std::make_unique<omni11::OmniField11>();
  const int NC = 16;
  int perm[NC]; for (int i = 0; i < NC; i++) perm[i] = i;
  double perm_max = 0.0;
  for (int t = 0; t < 48; t++) {
    for (int i = NC - 1; i > 0; i--) {
      int j = int(rng.next_u64() % uint64_t(i + 1));
      int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    b1->init(dna, arm_id, 64, 32); b2->init(dna, arm_id, 64, 32);
    b1->active_exp = b2->active_exp = NC;
    b1->l1_hol.active = b2->l1_hol.active = 32;
    double cue[omni11::L3_EXP_DIM] = {};
    for (int j = 0; j < 32; j++) cue[j] = rng.uniform();
    for (int k = 0; k < NC; k++) {
      int pk = perm[k];
      for (int j = 0; j < 32; j++) {
        double v = rng.uniform();
        b1->center_exp[k][j] = v; b2->center_exp[pk][j] = v;
      }
      b1->beta[omni11::K_FAC_MAX + k] = b2->beta[omni11::K_FAC_MAX + pk] = 1.5;
    }
    double diff = std::fabs(b1->query_exp_max_act(cue) - b2->query_exp_max_act(cue));
    if (diff > perm_max) perm_max = diff;
  }

  auto big = std::make_unique<omni11::OmniField11>();
  big->init(dna, arm_id, 4096, 128);
  big->active_exp = 4096;
  big->l1_hol.active = 128;
  for (int k = 0; k < 4096; k++) {
    double c[omni11::L3_EXP_DIM] = {};
    for (int j = 0; j < 128; j++) { c[j] = rng.uniform(); big->center_exp[k][j] = c[j]; }
    big->beta[omni11::K_FAC_MAX + k] = 2.0;
    big->index_exp_column(k, c);
  }
  double lat[200], q[omni11::L3_EXP_DIM] = {};
  for (int j = 0; j < 128; j++) q[j] = 0.5;
  volatile double sink = 0.0;
  for (int i = 0; i < 200; i++) {
    q[i % 128] = rng.uniform();
    auto t0 = std::chrono::steady_clock::now();
    sink += big->query_exp_max_act(q);
    auto t1 = std::chrono::steady_clock::now();
    lat[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  for (int i = 0; i < 200; i++)
    for (int j = i + 1; j < 200; j++)
      if (lat[j] < lat[i]) { double tmp = lat[i]; lat[i] = lat[j]; lat[j] = tmp; }

  out5[0] = perm_max; out5[1] = odd_max; out5[2] = zero_max; out5[3] = lat[198]; out5[4] = sink * 0.0;
}

} // extern "C"
