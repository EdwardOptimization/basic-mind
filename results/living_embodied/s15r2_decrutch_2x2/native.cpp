#include "life.hpp"
extern "C" void evaluate(int exam, int count, const int *jobs, const float *dna,
                         const double *noise, const double *wind,
                         const double *z, const double *goals, double *out,
                         Record *records, double *probes_out, double *timing) {
  model(exam ? 4 : 0);
  omp_set_dynamic(0);
#pragma omp parallel for num_threads(32) schedule(dynamic, 1)
  for (int i = 0; i < count; i++) {
    assert(omp_get_num_threads() == 32);
    auto j = jobs + i * 5;
    int k = j[3];
    assert(j[1] >= 0 && j[1] < 4 + exam);
    runlife(j[0], j[1], dna + 63 * j[2], exam, j[4],
            noise + size_t(k) * 16500 * 62, wind + k * 990, z + k * 165,
            goals + k * 4096, out + i * 4, records + i * 330,
            probes_out + i * 48, timing + i * (exam ? 20700 : 16500));
  }
}
