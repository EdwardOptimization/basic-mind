#include "brain.h"
#include "scalar.h"
#include "meadow.h"
#include "pasture.h"
#include <iostream>
#include <cstring>
#include <stdexcept>
int cases = 0;
void ok(bool p, const char *name) {
    if (!p)
        throw std::logic_error(name);
    std::cout << ++cases << " " << name << "\n";
}
Pool seed(int n = 1) {
    Pool b{};
    fast::birth(b);
    b.ready = 1;
    b.alive = (1u << n) - 1;
    b.n = n;
    b.age = 25;
    for (int j = 0; j < n; j++) {
        Cell &z = b.c[j];
        z.sense = z.motor = z.write = 16;
        z.hold = 32;
        z.skin = j;
        z.last = b.age;
    }
    return b;
}
void check(Pool b, DNA d, int x, int op, int delta, int reason, const char *name) {
    Pool c = b;
    Frame f{}, r{};
    fast::begin(b, d, x, 0, op, f);
    ref::begin(c, d, x, 0, op, r);
    ok(!memcmp(&b, &c, sizeof b) && !memcmp(&f, &r, sizeof f) &&
           ((delta <= 0 && f.died == reason && b.cash == delta) || (delta > 0 && f.died != reason)),
       name);
}
int main() {
    DNA d{};
    I *g = d.d;
    g[107] = -48;
    g[109] = 24;
    g[96] = 16;
    Pool first{};
    fast::birth(first);
    Cell z{};
    ok(first.cash == 76800 && first.alive == 1 && first.n == 1 && !first.edges && !first.age &&
           !memcmp(&first.c[0], &z, sizeof z),
       "cold zygote");
    for (int dx = -1; dx <= 1; dx++) {
        std::cout << "threshold offset " << dx << "\n";
        auto b = seed();
        b.cash = 100 + dx;
        check(b, d, -1, 0, dx, 1, "rent");
        b.cash = 580 + dx;
        b.yolk = 0;
        check(b, d, 7, 0, dx, 2, "mitosis");
        b = seed(2);
        b.cash = 164 + dx;
        b.c[1].wrote = 4;
        check(b, d, 0, STOP, dx, 3, "chemistry");
        b = seed();
        b.cash = 148 + dx;
        check(b, d, 0, 0, dx, 4, "still");
        b.c[0].q[1] = 8;
        b.cash = 292 + dx;
        check(b, d, 0, 0, dx, 4, "walk");
        b.cash = CAL * 48 + dx;
        auto c = b;
        Frame f{};
        f.a = 2;
        f.work = 1;
        f.x = 1;
        f.h = HARM;
        f.y = -48 * CAL;
        auto r = f;
        fast::learn(b, d, 0, f);
        ref::learn(c, d, 0, r);
        ok(f.died == (dx <= 0 ? 5 : 0) && b.cash == dx && !memcmp(&b, &c, sizeof b) &&
               !memcmp(&f, &r, sizeof f),
           "damage");
    }
    auto a = seed();
    Frame f{};
    g[0] = 32;
    fast::begin(a, d, 77, 0, 0, f);
    ok(f.child == 2 && f.milk == 480 && !f.build && a.yolk == 3360 && a.n == 2, "paid by yolk");
    ok(a.c[1].r[0] != a.c[0].r[0], "asymmetric GRN");
    a = seed();
    f = {};
    a.age = 128;
    fast::begin(a, d, 7, 0, 0, f);
    ok(f.build == 480 && !a.yolk && !f.milk, "expired yolk");
    a = seed();
    f = {};
    fast::begin(a, d, 7, 0, NODIFF, f);
    ok(a.n == 2 && !memcmp(a.c[1].r, a.c[0].r, 6), "nodiff");
    a = seed();
    f = {};
    fast::begin(a, d, 7, 0, STOP, f);
    ok(a.n == 1, "single");
    a = seed(2);
    a.c[1].wrote = 1;
    a.c[1].tag = 255;
    f = {};
    fast::wire(a, 0, g, 0, f, 0);
    ok(!f.wire && !a.edges, "low affinity rejected");
    a.c[1].tag = 0;
    fast::wire(a, 0, g, 0, f, 0);
    ok(a.edges == 1 && a.c[0].e[0].id == 2 && f.wire == 60 && a.cash == START - 60,
       "specific synthesis");
    f = {};
    fast::begin(a, d, -1, 0, 0, f);
    ok(f.base == 105, "edge rent");
    f = {};
    fast::activate(a, 0, g, SHUFFLE, f);
    int v = f.signals[0];
    a.c[1].wrote = a.age - 1;
    f = {};
    fast::activate(a, 0, g, 0, f);
    ok(v == f.signals[0] && v != 0, "no recency weight");
    a.c[1].wrote = 1;
    a.c[1].hold = 0;
    f = {};
    fast::activate(a, 0, g, 0, f);
    ok(!f.mask, "GRN decay");
    a.c[1].wrote = 1;
    a.c[1].hold = 32;
    a.c[1].tag = 255;
    f = {};
    fast::activate(a, 0, g, 0, f);
    ok(!f.mask, "transmission gate");
    a.c[0].e[0].idle = 100;
    f = {};
    fast::upkeep(a, g, 0, f);
    ok(f.snip == 1 && !a.edges, "prune");
    a.c[0].e[0].id = 2;
    a.c[1].e[0].id = 1;
    a.edges = 2;
    fast::delete_cell(a, 1, f);
    ok(!a.edges && !a.c[0].e[0].id && a.n == 1, "no dangling references");
    a = seed(3);
    a.c[0].q[1] = 1;
    a.c[0].e[0] = {2, 8, 0, {}};
    a.c[0].e[1] = {3, 8, 0, {}};
    a.edges = 2;
    g[112] = g[113] = 1;
    g[121] = 8;
    g[122] = -8;
    g[129] = -8;
    g[130] = 8;
    g[160] = g[161] = 16;
    a.c[1].wrote = 3;
    a.c[2].wrote = 24;
    for (int b = 0; b < 2; b++)
        for (int c = 0; c < 2; c++) {
            a.c[1].code = b;
            a.c[2].code = c;
            f = {};
            int mask = fast::activate(a, 0, g, 0, f);
            ok(f.origin[0] == 3 && f.origin[1] == 24 && mask == 3 && f.dual &&
                   fast::decision(a, a.c[0], 0, g, f, mask) == 1 + (b ^ c),
               "b XOR c");
        }
    f = {};
    fast::activate(a, 0, g, ONE, f);
    ok(f.seen == 3 && f.mask == 1 && !f.dual, "single winner");
    f = {};
    fast::activate(a, 0, g, OFF, f);
    ok(!f.mask, "unsynapse");
    a = seed(2);
    a.c[1].motor = 0;
    a.c[0].q[1] = 12;
    f = {};
    fast::begin(a, d, 1, 0, STOP, f);
    f.h = ADVANCE;
    fast::learn(a, d, STOP, f);
    ok(f.quietwrite == 1 && f.work == 1 && a.c[1].wrote == 26, "silent exact capture");
    for (int j = 0; j < 24; j++) {
        f = {};
        fast::begin(a, d, j + 2, 0, STOP, f);
        f.h = ADVANCE;
        fast::learn(a, d, STOP, f);
        if (f.work != 1)
            throw std::logic_error("motor hijack");
    }
    ok(a.c[1].wrote == 26 && a.c[1].code == 1 && f.quiet && f.origin[0] == 26,
       "silent 24+ retention and no motor takeover");
    f = {};
    fast::activate(a, 0, g, MUTE, f);
    ok(!f.mask, "mute excludes silent projection");
    a = seed();
    g[179] = -47;
    g[177] = 36;
    f = {};
    fast::begin(a, d, 0, 0, 0, f);
    f.h = STALL;
    fast::learn(a, d, 0, f);
    ok(f.a == 1 && f.goal == -47, "DNA stall");
    f = {};
    fast::begin(a, d, 0, 0, 0, f);
    f.h = REBOUND;
    fast::learn(a, d, 0, f);
    ok(f.a > 1 && f.goal == 36 && a.c[0].q[1] == 36, "learn exit");
    f = {};
    fast::begin(a, d, 0, 0, 0, f);
    f.h = EMPTY;
    int prev = a.cash;
    fast::learn(a, d, 0, f);
    ok(f.a == 2 && a.c[0].q[1] == 36 && a.cash == prev && !f.changed, "empty plate");
    f.h = BUMP;
    g[178] = -34;
    fast::learn(a, d, 0, f);
    ok(f.goal == -34, "DNA bump");
    f.h = ADVANCE;
    g[176] = 21;
    fast::learn(a, d, 0, f);
    ok(f.goal == 21, "DNA advance");
    fast::learn(a, d, ZERO, f);
    ok(!f.goal, "neutral contacts");
    Job j{900000111, 2, 0, 0, 0, -1};
    Meadow m{};
    Pasture l{};
    m.open(j, key7(j.id), 0);
    l.open(j, key7(j.id), 0);
    m.node = l.node = 4;
    f = {};
    Frame r{};
    m.act(j, key7(j.id), 0, f);
    l.act(j, key7(j.id), 0, r);
    ok(f.h == STALL && m.node == 4 && l.node == 4, "dead end non-action");
    f = {};
    r = {};
    m.act(j, key7(j.id), 4, f);
    l.act(j, key7(j.id), 4, r);
    ok(f.h == REBOUND && r.h == REBOUND && !f.y && m.node == l.node && m.node < 2, "safe exit");
    a = seed();
    a.cash = 0;
    auto copy = a;
    f = {};
    fast::begin(a, d, 0, 1, 0, f);
    ok(!f.t && !memcmp(&a, &copy, sizeof a), "death absorbing");
    std::cout << "PASS " << cases << "\n";
}
