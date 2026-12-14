// Synthetic positive/negative audit of origin counting, never a formal panel.
// Use a prepared cell state and synthetic contacts. The two incoming edges must actually grow.
#include "brain.h"
#include "scalar.h"
#include "meters.h"
#include "meters_ref.h"
#include <cassert>
#include <cstring>
#include <cstdio>
int main() {
    int cases = 0;
    for (int op : {0, ONE + 0, OFF + 0, MUTE + 0, POOL_CTX + 0})
        for (int gate : {0, -33})
            for (int b : {0, 1})
                for (int c : {0, 1}) {
                    DNA d{};
                    auto *g = d.d;
                    g[107] = 19;
                    g[109] = -44;
                    g[110] = gate;
                    g[112] = g[113] = g[117] = 1;
                    constexpr int start = 0;
                    Pool body{};
                    fast::birth(body);
                    body.age = start;
                    body.ready = 1;
                    body.n = 3;
                    body.alive = 7;
                    for (auto &x : body.c) {
                        x.hold = 32;
                        x.write = 32;
                        x.sense = 16;
                    }
                    body.c[0].motor = 16;
                    // Same motion for all b,c. Test detection only, not solution quality.
                    for (auto &row : body.c[0].q)
                        row[1] = 24000;
                    body.c[1].skin = 32 + b;
                    body.c[2].skin = 48 + c;
                    Pool alt = body;
                    Study m{};
                    Ledger w{};
                    int code = op | STOP | KEEP_CELL | KEEP_EDGE | NODIFF;
                    for (int tick = 0; tick <= 33; tick++) {
                        int site = tick == 0 ? 40 + b : tick == 32 ? 32 + c : tick == 33 ? 36 : 43;
                        int skin = tick == 0 ? 32 + b : tick == 32 ? 48 + c : tick == 33 ? 89 : 68;
                        int t = start + tick, mode = start * 256;
                        m.before(body, site, t, mode);
                        w.remember(alt, site, t, mode);
                        Frame r{};
                        r.start = site + 1;
                        r.price = (5 << 10) + 128 + 32 * b + 16 * c;
                        Frame s = r;
                        fast::begin(body, d, skin, 0, code, r);
                        ref::begin(alt, d, skin, 0, code, s);
                        assert(s.a == r.a && r.a > 1 && r.work == 1);
                        if (tick == 33) {
                            if (op == 0 && gate == 0)
                                assert(r.ctx == 1 + b + 2 * c);
                            if (r.a - 1 == 1 + (b ^ c)) {
                                r.h = FOOD;
                                r.y = 24 * 240;
                                r.lot = 9;
                                r.home = 1;
                            } else
                                r.h = BUMP;
                        } else
                            r.h = ADVANCE;
                        s.h = r.h;
                        s.home = r.home;
                        s.lot = r.lot;
                        s.y = r.y;
                        r.finish = s.finish = tick == 32 ? 37 : 44;
                        fast::learn(body, d, code, r);
                        ref::learn(alt, d, code, s);
                        r.post = body.cash;
                        s.post = alt.cash;
                        assert(!memcmp(&r, &s, sizeof r) && !memcmp(&body, &alt, sizeof body));
                        m.tally(body, r, t, start, mode, 1, d);
                        w.add(alt, s, t, start, mode, 1, d);
                    }
                    int left[STRIDE], right[STRIDE];
                    m.close(body, left);
                    w.finish(alt, right);
                    assert(!memcmp(left, right, sizeof left));
                    assert(left[ELIG] == 1 && left[MIN_DELAY] == 33);
                    if (!op && !gate)
                        assert(left[EDGE] == 2 && left[B_SILENT] && left[C_SILENT] && left[DUAL] == 1 &&
                               left[DUAL_HIT] == (b == c) && left[DUAL_MAP4] == 1 &&
                               left[BC_QUIET] == 1);
                    else if (op == POOL_CTX && !gate)
                        assert(left[DUAL] == 1 && left[DUAL_BASE] == 1 && !left[ELIG_CONTEXT]);
                    else
                        assert(!left[DUAL]);
                    if (gate)
                        assert(!left[EDGE] && !left[READS] && !left[B_WRITTEN] && !left[C_WRITTEN]);
                    cases++;
                }
    printf("PASS %d synthetic readout cases, 33-step b, real edge formation, address projection, "
           "base-only, single-spine, mute, "
           "off, write threshold\n",
           cases);
}
