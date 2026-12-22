// Fast multi-threaded CPU OpenMP batch evaluator (FP32 evolution, ZERO GPU usage!)
#include "omni1_core.hpp"
#include <memory>
#include <vector>
#include <omp.h>

using namespace omni1;

extern "C" int omni1_omp_eval(const float *h_dnas, const uint64_t *h_seeds,
                              int n_pop, int n_seeds, int arm_id, int cap_override, float *h_out) {
  int total = n_pop * n_seeds;
  #pragma omp parallel
  {
    auto buf = std::make_unique<Omni1EvalBuf>();
    #pragma omp for schedule(dynamic, 4)
    for (int idx = 0; idx < total; idx++) {
      int p = idx / n_seeds;
      int s = idx % n_seeds;
      Omni1Metrics m;
      evaluate_omni1_buf(h_dnas + p * G_PAD, arm_id, h_seeds[s], cap_override, *buf, m);
      float *dst = h_out + idx * 16;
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
      dst[15] = float(m.active_cols);
    }
  }
  return 0;
}
