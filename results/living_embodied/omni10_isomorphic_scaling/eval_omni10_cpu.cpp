#define OM10_USE_DOUBLE
#include "omni10_core.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>

extern "C" {

void omni10_cpu_eval_one(const float *dna, int arm_id, uint64_t seed, int cap_override,
                         double *out22, uint64_t *hash_out) {
  auto buf = std::make_unique<omni10::Omni10EvalBuf>();
  omni10::Omni10Metrics m;
  omni10::evaluate_omni10_buf(dna, arm_id, seed, cap_override, *buf, m);
  out22[0]  = m.fitness;
  out22[1]  = m.vis_id_acc;
  out22[2]  = m.unseen_echo_cos;
  out22[3]  = m.ood_silence;
  out22[4]  = m.turn_listen_prob;
  out22[5]  = m.turn_echo_prob;
  out22[6]  = m.social_early_acc;
  out22[7]  = m.social_late_acc;
  out22[8]  = m.ring_acc_2s;
  out22[9]  = m.ring_acc_35s;
  out22[10] = m.acc_hop0;
  out22[11] = m.acc_hop1;
  out22[12] = m.acc_hop2;
  out22[13] = m.hops_d0;
  out22[14] = m.hops_d1;
  out22[15] = m.hops_d2;
  out22[16] = m.cols_grown;
  out22[17] = m.new_obj_dir_acc;
  out22[18] = m.new_obj_think_acc;
  out22[19] = m.new_obj_think_hops;
  out22[20] = m.think_max_u;
  out22[21] = m.l1_active;
  *hash_out = m.trace_hash;
}

void omni10_cpu_scaling72_one(const float *dna, int arm_id, uint64_t seed, int cap_val,
                              double *out6, uint64_t *hash_out) {
  auto buf = std::make_unique<omni10::Omni10EvalBuf>();
  omni10::Omni10ScalingMetrics m;
  omni10::evaluate_omni10_scaling72(dna, arm_id, seed, cap_val, *buf, m);
  out6[0] = m.all72_acc;
  out6[1] = m.wave1_retention;
  out6[2] = m.wave12_2shot_acc;
  out6[3] = m.wave12_4shot_acc;
  out6[4] = m.cols_used;
  out6[5] = m.think_max_u;
  *hash_out = m.trace_hash;
}

void omni10_cpu_audit(const float *dna, int arm_id, double *out5) {
  omni10::Gene g;
  g.load(dna, arm_id);
  omni10::Rng rng(99117733ULL);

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

  auto b1 = std::make_unique<omni10::OmniField10>();
  auto b2 = std::make_unique<omni10::OmniField10>();
  const int NC = 16;
  int perm[NC]; for (int i = 0; i < NC; i++) perm[i] = i;
  double perm_max = 0.0;
  for (int t = 0; t < 48; t++) {
    for (int i = NC - 1; i > 0; i--) {
      int j = int(rng.next_u64() % uint64_t(i + 1));
      int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    b1->init(dna, arm_id, 64); b2->init(dna, arm_id, 64);
    b1->active = b2->active = NC;
    double cue[omni10::L3_DIM];
    for (int j = 0; j < omni10::L3_DIM; j++) cue[j] = rng.uniform();
    for (int k = 0; k < NC; k++) {
      int pk = perm[k];
      for (int j = 0; j < omni10::L3_DIM; j++) {
        double v = rng.uniform();
        b1->center[k][j] = v; b2->center[pk][j] = v;
      }
      b1->beta[k] = b2->beta[pk] = 1.5;
    }
    double diff = std::fabs(b1->query_l3_max_act(cue) - b2->query_l3_max_act(cue));
    if (diff > perm_max) perm_max = diff;
  }

  auto big = std::make_unique<omni10::OmniField10>();
  big->init(dna, arm_id, 4096);
  big->active = 4096;
  for (int k = 0; k < 4096; k++) {
    double c[omni10::L3_DIM];
    for (int j = 0; j < omni10::L3_DIM; j++) { c[j] = rng.uniform(); big->center[k][j] = c[j]; }
    big->beta[k] = 2.0;
    big->index_column(k, c);
  }
  double lat[200], q[omni10::L3_DIM];
  for (int j = 0; j < omni10::L3_DIM; j++) q[j] = 0.5;
  volatile double sink = 0.0;
  for (int i = 0; i < 200; i++) {
    q[i % omni10::L3_DIM] = rng.uniform();
    auto t0 = std::chrono::steady_clock::now();
    sink += big->query_l3_max_act(q);
    auto t1 = std::chrono::steady_clock::now();
    lat[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  for (int i = 0; i < 200; i++)
    for (int j = i + 1; j < 200; j++)
      if (lat[j] < lat[i]) { double tmp = lat[i]; lat[i] = lat[j]; lat[j] = tmp; }

  out5[0] = perm_max; out5[1] = odd_max; out5[2] = zero_max; out5[3] = lat[198]; out5[4] = sink * 0.0;
}

} // extern "C"
