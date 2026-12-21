#include "life.hpp"
extern "C" void replay(const F *g, const double *n, const double *w, double *uk,
                       Record *history) {
  model(3);
#pragma omp parallel for num_threads(32) schedule(dynamic, 1)
  for (int i = 0; i < 1024; i++) {
    int s = i / 128, a = i / 32 % 4, f = i % 4, d = i / 4 % 32;
    vector<double> timing(16500);
    runlife<true>(
        a, f, g + 61 * d, 330, n + 16500 * 62 * s, w + 990 * s, uk + 3 * i,
        history + 330 * i, [](Life &) {}, false, timing.data());
  }
}
