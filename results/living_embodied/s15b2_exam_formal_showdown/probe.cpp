// Separate assay only. Never linked into the physics driver.
#include "infant.hpp"
using namespace infant;
extern "C" void balance_probe(int n, const float *g, const float *x,
                              double *out) {
  Brain c(n, g);
  // Unit test after construction: isolate the last five inputs.
  for (auto &a : c.a)
    for (int j = 16; j < J; j++)
      a.syn[j].w = 1.;
  std::vector<double> zero(n);
  c.tick(x, zero.data(), out, false, false);
}
