#include "life.hpp"
extern "C" void evaluate(int exam, int count, const int *jobs, const float *dna,
                         const double *noise, const double *wind,
                         const double *intent, const double *goals,
                         const float *target,const float *placebo,const float *lib,float *series,
                         double *scores, Record *logs, double *probes,
                         double *timing,unsigned char *sha) {
  omp_set_dynamic(0);
  omp_set_num_threads(32);
#pragma omp parallel for schedule(dynamic, 1)
  for (int j = 0; j < count; j++) {
    assert(omp_get_num_threads() == 32);
    auto q = jobs + 5 * j;
    int a = q[0], f = q[1], idx = q[2], s = q[3], freeze = q[4];
    assert(a >= 0 && a < 4 && f >= 0 && f < 4 + exam && s >= 0 &&
           s < (exam ? 32 : 8));
    runlife(a, f, dna + G * idx, exam, freeze, noise + 62 * 17500 * s,
            wind + 1050 * s, intent + 165 * s, goals + 4096 * s, scores + 5 * j,
            logs + 330 * j, probes + 418 * j,
            timing + (exam ? 25300 : 16500) * j,sha+160*j,
            target+49500*s,placebo+49500*s,lib+(exam?12000*s:0),
            exam && (idx==0||idx==3) && !freeze && s==0 ? series+12000*(f+5*(idx==3)) : nullptr);
  }
}
