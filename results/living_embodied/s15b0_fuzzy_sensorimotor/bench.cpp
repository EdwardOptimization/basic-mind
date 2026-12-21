// Standalone timing of the online code path, with no physics or training task.
#include "circuit.hpp"
#include <chrono>
extern "C" double bench(int n, int nt, const float *x, const double *xi,
                        double *out) {
  using Clock = std::chrono::steady_clock;
  b0::Circuit brain(n);
  std::vector<double> ms(nt);
  for (int t = 0; t < nt; t++) {
    auto start = Clock::now();
    brain.tick(x + t * (3 * n + 14), xi + t * n, out + t * n, true, true, true,
               true);
    ms[t] =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  std::sort(ms.begin(), ms.end());
  return ms[size_t(.99 * nt)];
}
