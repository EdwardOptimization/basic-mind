#include "omni4_core.hpp"
#include <memory>
#include <omp.h>

using namespace omni4;

extern "C" int omni4_omp_eval(const float *h_dnas, const uint64_t *h_seeds,
                              int n_pop, int n_seeds, int arm_id, int cap_override, float *h_out) {
  int total = n_pop * n_seeds;
  #pragma omp parallel
  {
    auto buf = std::make_unique<Omni4EvalBuf>();
    #pragma omp for schedule(dynamic, 4)
    for (int idx = 0; idx < total; idx++) {
      int p = idx / n_seeds;
      int s = idx % n_seeds;
      Omni4Metrics m;
      evaluate_omni4_buf(h_dnas + p * G_PAD, arm_id, h_seeds[s], cap_override, *buf, m);
      float *dst = h_out + idx * 20;
      dst[0]  = float(m.fitness);
      dst[1]  = float(m.skill_raw);
      dst[2]  = float(m.vis_shift_cos);
      dst[3]  = float(m.vis_onset_cos);
      dst[4]  = float(m.vis_vowel_cos);
      dst[5]  = float(m.vis_id_acc);
      dst[6]  = float(m.onset_id_acc);
      dst[7]  = float(m.unseen_echo_cos);
      dst[8]  = float(m.chain_acc);
      dst[9]  = float(m.chain_cos);
      dst[10] = float(m.chain_hops);
      dst[11] = float(m.direct_hops);
      dst[12] = float(m.ood_amp);
      dst[13] = float(m.ood_silence);
      dst[14] = float(m.think_max_u);
      dst[15] = float(m.go_core_prob);
      dst[16] = float(m.go_ood_prob);
      dst[17] = float(m.loop_chain_prob);
      dst[18] = float(m.loop_dir_prob);
      dst[19] = float(m.active_cols);
    }
  }
  return 0;
}
