#include "wire.h"
#include <cstring>
// Exhaustive raw common-prefix comparison only on the declared first three rows per panel.
// compare[r,a] = last exclusive tick. Skipped arms are unrelated programs.
extern "C" int prefix(const Frame *e, const Pool *p, const int *compare, int samples, int branches,
                      int seats, int length) {
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
    for (int t = 0; t < length; t++) {
        for (int row = 0; row < samples; row++) {
            size_t first = (size_t(t) * samples + row) * branches * seats;
            for (int a = 1; a < branches; a++) {
                if (t >= compare[row * branches + a])
                    continue;
                size_t other = first + a * seats;
                if (memcmp(e + first, e + other, seats * sizeof(Frame)) ||
                    memcmp(p + first, p + other, seats * sizeof(Pool)))
                    bad++;
            }
        }
    }
    return bad;
}
