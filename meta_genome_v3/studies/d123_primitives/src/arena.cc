#include "basin.h"
#include "account.h"
namespace v3 {
extern "C" int sizes(int *z) {
    z[0] = sizeof(Brain);
    z[1] = sizeof(Slot);
    z[2] = sizeof(Gene);
    z[3] = sizeof(Pool);
    z[4] = sizeof(Ticket);
    z[5] = sizeof(Stats);
    z[6] = sizeof(Event);
    return 0;
}
extern "C" int play(const Gene *g, const H *ids, const Setting *worlds, int programs, int n, int seats,
                    int length, int personal, int cut, int branch, Stats *result, Event *history) {
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n * seats; i += 4) {
        Brain b[4]{};
        Basin f[4]{};
        Stats st[4]{};
        U hash[4]{123, 123, 123, 123};
        for (int j = 0; j < 4; j++) {
            b[j].fuel = START;
            assert(ids[i + j] < programs);
        }
        Setting w = worlds[i / seats];
        for (int t = 0; t < length; t++) {
            int op = t >= branch ? cut : 0;
            Step p[4]{};
            for (int j = 0; j < 4; j++)
                if (b[j].fuel > 0) {
                    auto &s = p[j];
                    s.begin(b[j]);
                    if (s.death)
                        continue;
                    if (!(t & 1))
                        f[j].open(w, t / 2);
                    s.choose(b[j], g[ids[i + j]], f[j].feel(w, t), roll(w.dice, t, 130 + j), op);
                    if (!s.order)
                        continue;
                    if (t & 1) {
                        s.want = f[j].desire(w, s.d.motor);
                        s.stock = f[j].stock;
                        s.rank = order4(w, t, j);
                    } else
                        f[j].go(w, s.d.motor);
                }
            for (int j = 0; j < 4; j++)
                if (p[j].e0) {
                    auto &s = p[j];
                    if ((t & 1) && s.order) {
                        int used = 0;
                        if (!personal)
                            for (int k = 0; k < 4; k++)
                                if (p[k].rank < s.rank)
                                    used += max2(0, p[k].want);
                        s.used = min2(s.stock, used);
                        s.take(b[j], g[ids[i + j]], op, ration(s.want, s.used, s.stock));
                    }
                    if (history)
                        s.post<true>(b[j], t, st[j], hash[j], history + size_t(i + j) * length);
                    else
                        s.post<false>(b[j], t, st[j], hash[j], nullptr);
                }
        }
        for (int j = 0; j < 4; j++) {
            finish(b[j], length, st[j], hash[j]);
            result[i + j] = st[j];
        }
    }
    return 0;
}
} // namespace v3
