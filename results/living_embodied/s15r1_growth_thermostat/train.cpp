#include "life.hpp"
extern "C" void batch(int count, int L, const int *arms, const F *genes,
                      const double *noise, const double *wind, double *out) {
  model(3);
#pragma omp parallel for num_threads(32) schedule(dynamic, 1)
  for (int i = 0; i < count * 4; i++) {
    assert(omp_get_num_threads() == 32);
    runlife<false>(
        arms[i / 4], i % 4, genes + 61 * (i / 4), L, noise, wind, out + 3 * i,
        nullptr, [](Life &) {}, false, nullptr);
  }
}
