// Read-only B2 controller reference for the A equivalence assay only.
#include "../s15b2_formal_infant_streamdna/infant.hpp"
using namespace infant;
extern "C" void reference(int n, int steps, const float *g, const float *x,
                          const double *eps, double *u) {
  Brain b(n, g);
  for (int t = 0; t < steps; t++)
    b.tick(x + t * (3 * n + 14), eps + t * n, u + t * n, true, true);
}
