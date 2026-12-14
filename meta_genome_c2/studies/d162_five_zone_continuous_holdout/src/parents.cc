// Canary host witness. Inputs are integer receipts, exogenous seat labels and random draws.
#include <algorithm>
#include <cstdint>
#include <array>
#include "wire.h"
extern "C" int witness(const Sum *life, const U *who, const U *shuffle, const U *pa, const B *swap,
                       const int16_t *mutation, const DNA *in, DNA *out, int64_t *scores, B *order) {
    std::array<int, 192> counts{};
    int64_t total[192]{};
    for (int j = 0; j < 192 * 64; j++) {
        int i = who[j] & 65535;
        auto *q = life[j].a;
        if (i > 191 || q[R] != std::max(0, q[EAT] - q[PAIN] - q[BILL]) || (q[DEAD] && q[R]))
            return 1;
        counts[i]++;
        total[i] += q[R];
    }
    for (int i = 0; i < 192; i++) {
        if (counts[i] != 64 || shuffle[i] > 191 || ((total[i] > 0) != (total[shuffle[i]] > 0)))
            return 2;
        scores[i] = total[shuffle[i]];
        order[i] = i;
    }
    std::stable_sort(order, order + 192, [&](int i, int j) { return scores[i] > scores[j]; });
    for (int i = 0; i < 192; i++) {
        if (pa[2 * i] > 191 || pa[2 * i + 1] > 191 || !scores[pa[2 * i]] || !scores[pa[2 * i + 1]])
            return 3;
        for (int j = 0; j < GENES; j++) {
            int k = GENES * i + j;
            int role = swap[k / 4];
            int v = in[pa[2 * i + role]].d[j] + mutation[k];
            out[i].d[j] = std::clamp(v, -48, 48);
        }
    }
    return 0;
}
