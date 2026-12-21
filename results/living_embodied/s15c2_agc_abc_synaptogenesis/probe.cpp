#include "infant.hpp"
using namespace infant;
extern "C" void sequence(int arm, int n, int steps, const float *g,
                         const float *x, const double *eps, double *u,
                         double *mu, double *bal) {
  Brain b(n, g, arm);
  int birth = 0;
  for (auto &c : b.a)
    for (auto &s : c.syn)
      birth += s.m > 0;
  assert(birth == n * (arm == 0 ? 21 : arm == 1 ? 36 : 0));
  for (int t = 0; t < steps; t++) {
    b.tick(x + t * (3 * n + 14), eps + t * n, u + t * n, true, true);
    std::copy_n(b.mu, K, mu + K * t);
    for (int j = 0; j < 5; j++)
      bal[t * 5 + j] = b.feat[arm ? (j < 2 ? 17 + j : 18 + j) : 16 + j];
  }
}
// After the zero birth assertion, isolate the five physical input paths.
extern "C" void posture(int arm, int n, const float *g, const float *x,
                        double *out) {
  Brain b(n, g, arm);
  std::vector<float> neutral(3 * n + 14);
  std::vector<double> zero(n);
  b.tick(neutral.data(), zero.data(), out, true, true);
  for (auto &c : b.a)
    for (int j = 0; j < 5; j++) {
      auto &s = c.syn[arm ? (j < 2 ? 17 + j : 18 + j) : 16 + j];
      s.w = s.m = 1;
    }
  b.tick(x, zero.data(), out, false, false);
}
extern "C" void cells(int arm, int count, const float *g, const double *x,
                      double *y) {
  Gene gene(g, arm);
  for (int i = 0; i < count; i++, x += 9, y += 5) {
    Syn s{x[0], x[1], x[2], 0, 0, arm == 2 ? x[6] : 0., arm == 2 ? 0. : 1.};
    gene.update(s, x[3], x[4], x[5], x[7], x[8]);
    y[0] = s.w - x[0];
    y[1] = s.s1 - x[1];
    y[2] = s.s2 - x[2];
    y[3] = s.aff;
    y[4] = s.m;
  }
}
