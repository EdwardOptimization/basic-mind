#include "omni7_core.hpp"
#include <memory>
#include <omp.h>

using namespace omni7;

extern "C" int omni7_omp_eval(const float *dnas, const uint64_t *seeds,
                              int n_pop, int n_seeds, int arm_id, int cap_override,
                              float *out_flat) {
  int total = n_pop * n_seeds;
  #pragma omp parallel
  {
    auto buf = std::make_unique<Omni7EvalBuf>();
    #pragma omp for schedule(dynamic, 2)
    for (int idx = 0; idx < total; idx++) {
      int p = idx / n_seeds;
      int s = idx % n_seeds;
      Omni7Metrics m;
      evaluate_omni7_buf(dnas + p * G_PAD, arm_id, seeds[s], cap_override, *buf, m);
      float *o = out_flat + idx * 20;
      o[0]  = float(m.fitness);
      o[1]  = float(m.skill_raw);
      o[2]  = float(m.vis_shift_cos);
      o[3]  = float(m.vis_onset_cos);
      o[4]  = float(m.vis_vowel_cos);
      o[5]  = float(m.vis_id_acc);
      o[6]  = float(m.onset_id_acc);
      o[7]  = float(m.unseen_echo_cos);
      o[8]  = float(m.chain_acc);
      o[9]  = float(m.chain_cos);
      o[10] = float(m.chain_hops);
      o[11] = float(m.direct_hops);
      o[12] = float(m.ood_amp);
      o[13] = float(m.ood_silence);
      o[14] = float(m.think_max_u);
      o[15] = float(m.turn_listen_prob);
      o[16] = float(m.turn_echo_prob);
      o[17] = float(m.loop_chain_prob);
      o[18] = float(m.loop_dir_prob);
      o[19] = float(m.active_cols);
    }
  }
  return 0;
}
