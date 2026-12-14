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
                        x.write = 6;
                        x.sense = 16;
                    }
                    body.c[0].motor = 16;
                    // Same motion for all b,c. Test detection only, not solution quality.
                    body.c[0].q_base[1] = 24000;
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
                        m.preview(body, r, d);
                        w.preview(alt, s, d);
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
    // Fixed-wiring sensitivity cases: all four sends can be visible without any
    // behavioral sensitivity. Feed a controlled four-row contrast, never deployment DNA.
    int probes = 0;
    for (int mapping = 0; mapping < 3; mapping++)
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++) {
                DNA d{};
                d.d[112] = d.d[113] = 1;
                d.d[117] = 1;
                Pool v{};
                fast::birth(v);
                v.age = 40;
                v.alive = 7;
                v.n = 3;
                Cell &z = v.c[0];
                z.motor = 24;
                z.tries_base = 63;
                for (int i = 0; i < 2; i++) {
                    z.e[i] = {B(i + 2), 8, 0};
                    auto &q = v.c[i + 1];
                    q.wrote = i ? 40 : 5;
                    q.hold = 24;
                    q.code = i ? 32 + c : 40 + b;
                }
                // 0 constant, 1 far only, 2 both in parity. Valid zero-mean columns.
                for (int i = 0; i < 4; i++) {
                    int sign = mapping == 2 ? ((i & 1) ^ (i >> 1)) : mapping == 1 ? (i & 1) : 0;
                    if (mapping) {
                        z.dq[i][2] = sign ? 100 : -100;
                        z.dq[i][1] = -z.dq[i][2];
                    } else
                        z.q_base[1] = 100;
                }
                Frame f{};
                f.t = 41;
                f.start = 37;
                f.work = 1;
                f.price = 128 + (5 << 10) + (b << 5) + (c << 4);
                int addr = fast::activate(v, 0, d.d, 0, f);
                assert(addr == 1 + b + 2 * c);
                // This synthetic fixture directly calls activate(), bypassing the
                // residual-presence scan normally done by begin().
                for (int q = 0; q < 6; q++)
                    f.residual |= z.dq[addr - 1][q] != 0;
                f.a = 1 + fast::choose(z, addr, d.d, 0);
                Study m{};
                Ledger r{};
                m.far_t = r.bt = 5;
                m.near_t = r.ct = 40;
                m.written = 3;
                m.sources = 2;
                m.quiet_origins = 2;
                r.farWritten = r.nearWritten = true;
                r.originallyQuiet[1] = true;
                r.countFar = 2;
                r.mutedFar = 1;
                m.before(v, 36, 40, 0);
                r.remember(v, 36, 40, 0);
                m.preview(v, f, d);
                r.preview(v, f, d);
                m.trial(v, f, 0, 1, d);
                r.arrival(v, f, 0, 1, d);
                for (int i = 0; i < STRIDE; i++)
                    assert(m.m[i] == r.a[i]);
                assert(m.m[B_LINK] && m.m[C_LINK] && m.m[B_FROM_QUIET] && m.m[B_QUIET_FIRE]);
                assert(m.m[DUAL_MAP4] && m.m[DUAL_SEPARABLE] && !m.m[PREVIEW_ERR]);
                assert(m.m[DUAL_ACT_B] == int(mapping > 0));
                assert(m.m[DUAL_ACT_C] == int(mapping == 2));
                assert(m.m[DUAL_ACT_BOTH] == int(mapping == 2));
                assert(m.m[DUAL_ACT_XOR] == int(mapping == 2));
                probes++;
            }
    printf("PASS %d same-wiring probes, four reachable addresses versus constant / one-bit / two-bit "
           "behavior\n",
           probes);
    printf("PASS %d synthetic readout cases, 33-step b, real edge formation, address projection, "
           "base-only, single-spine, mute, "
           "off, write threshold\n",
           cases);
}
