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
void corridor(bool belt);
void ecology();
void legacyChecks();
void culdesac();
void v10checks();
int main() {
    std::cout.setf(std::ios::unitbuf);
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
        b.c[0].q_base[1] = 8;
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
        f.pre = b.cash;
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
    a.c[0].e[0] = {2, 8, 0};
    a.c[0].e[1] = {3, 8, 0};
    a.edges = 2;
    g[112] = g[113] = g[117] = 1;
    a.c[1].wrote = 1;
    a.c[2].wrote = 24;
    for (int b = 0; b < 2; b++)
        for (int c = 0; c < 2; c++) {
            a.c[1].code = b;
            a.c[2].code = c;
            f = {};
            fast::activate(a, 0, g, 0, f);
            ok(f.ctx == 1 + b + 2 * c && f.dual && f.origin[0] == 1 && f.origin[1] == 24,
               "two live address bits");
        }
    f = {};
    fast::activate(a, 0, g, ONE, f);
    ok(f.mask == 1 && f.ctx == 2 && !f.dual && f.seen == 3, "single active read");
    f = {};
    fast::activate(a, 0, g, OFF, f);
    ok(!f.ctx && !f.mask, "no input base");
    f = {};
    fast::activate(a, 0, g, POOL_CTX, f);
    ok(!f.ctx && f.dual, "address intervention keeps transmissions");
    a.c[1].motor = 0;
    f = {};
    fast::activate(a, 0, g, MUTE, f);
    ok(f.mask == 2 && f.ctx == 3, "mute silent");
    g[109] = 25;
    g[107] = 4;
    a = seed(2);
    a.c[0].q_base[1] = 36;
    f = {};
    fast::begin(a, d, 0, 0, OFF | STOP, f);
    f.h = EMPTY;
    f.home = 1;
    int prior = a.cash;
    fast::learn(a, d, OFF | STOP, f);
    ok(f.a == 2 && !f.paidtd && !a.pending && a.c[0].q_base[1] == 36 && a.cash == prior,
       "empty protected");
    f = {};
    fast::begin(a, d, 0, 0, OFF | STOP, f);
    f.h = ADVANCE;
    fast::learn(a, d, OFF | STOP, f);
    ok(a.pending && a.delta == -296 && a.prior_a == 1 && !f.paidtd, "unpaid transition");
    a.c[1].q_base[0] = 999;
    a.c[1].q_base[5] = 80;
    a.c[1].dq[1][1] = 800;
    a.c[1].dq[3][1] = -800;
    auto control = a;
    control.discount = 0;
    f = {};
    fast::begin(a, d, 1, 0, OFF | STOP, f);
    ok(f.nextval == 80 && a.c[0].q_base[1] == 23 && f.paidtd == 1,
       "discounted legal max excludes still, other rows, curiosity");
    Frame alt{};
    fast::begin(control, d, 1, 0, OFF | STOP, alt);
    ok(!alt.nextval && control.c[0].q_base[1] == -37, "zero bootstrap retains costs");
    f.home = 1;
    f.h = STALL;
    fast::learn(a, d, OFF | STOP, f);
    ok(f.goal == -19 && f.paidtd == 3 && !a.pending, "terminal still uses paid tax only");
    for (int hit = ADVANCE; hit <= STALL; hit++) {
        a = seed(1);
        f = {};
        fast::begin(a, d, 0, 0, STOP, f);
        f.h = hit;
        f.home = 1;
        fast::learn(a, d, STOP, f);
        ok(f.goal == -19, "no contact bonus");
    }
    a = seed(2);
    a.cash = 0;
    auto copy = a;
    f = {};
    fast::begin(a, d, 0, 0, 0, f);
    ok(!f.t && !memcmp(&copy, &a, sizeof a), "absorbing death");
    Job test{1200081818, 3, 0, 0, 0, -1};
    U k = key8(test.id);
    Meadow w{};
    Pasture p{};
    for (int trip = 0; trip < 48; trip++) {
        w.open(test, k, trip);
        p.open(test, k, trip);
        if (w.phase != trip / 16 || p.law != w.phase)
            throw std::logic_error("clock");
        int pots = 0;
        for (int choice = 1; choice <= 5; choice++) {
            Frame r{};
            f = {};
            w.node = p.node = 39;
            w.act(test, k, choice, f);
            p.act(test, k, choice, r);
            if (memcmp(&f, &r, sizeof f) || w.node != p.node)
                throw std::logic_error("permutation");
            pots += bool(f.claim);
        }
        if (pots != 1)
            throw std::logic_error("no unique door");
    }
    ok(true, "unique lock in 48 trips / 3 laws");
    test.mode = 2;
    w.open(test, k, 23);
    v = w.phase;
    w.open(test, k, 24);
    ok(v == 0 && w.phase == 1, "24 trip law");
    int gateway = w.node;
    w.node = 12;
    f = {};
    w.act(test, k, 0, f);
    ok(w.node == 12 && f.h == STALL && !f.y, "dead end still pays");
    f = {};
    w.act(test, k, 3, f);
    ok(w.node == gateway && !f.y && f.h == REBOUND, "free of injury, no calories");
    v10checks();
    culdesac();
    legacyChecks();
    corridor(true);
    corridor(false);
    ecology();
    std::cout << "PASS " << cases << "\n";
}
void culdesac() {
    auto a = seed(2);
    DNA d{};
    d.d[109] = 25;
    d.d[107] = 4;
    int entries = 0, stuck = 0, won = 0;
    int op = OFF | STOP | NODIFF;
    for (int lap = 0; lap < 24; lap++) {
        bool alley = false;
        for (int tick = 0; tick < 8; tick++) {
            Frame f{};
            U u = lap == 0 && tick == 2 ? (31u << 10) : (31u << 5);
            fast::begin(a, d, alley ? 1 : 0, u, op, f);
            if (f.a == 1) {
                f.h = STALL;
                stuck++;
            } else if (alley) {
                f.h = REBOUND;
                alley = false;
            } else if (f.a == 2) {
                alley = true;
                f.h = ADVANCE;
                entries++;
            } else {
                f.h = FOOD;
                f.y = 40 * CAL;
                f.home = 1;
                won++;
            }
            fast::learn(a, d, op, f);
            if (f.home)
                break;
        }
    }
    ok(entries == 1 && !stuck && won == 24 && a.c[0].q_base[1] < 0 && a.c[1].q_base[1] == -37,
       "one real dead-end excursion, zero repeat, zero still / 24 trips");
}
void corridor(bool belt) {
    std::cout << (belt ? "clamped stimuli, 35 pure ADVANCE" : "closed-loop locomotion, refuel corridor")
              << "\n";
    // Controlled expressive-capacity assay. The circuit and masks are provided, never an action.
    DNA d{};
    d.d[109] = 25;
    d.d[107] = 8;
    d.d[106] = 12;
    auto a = seed(10);
    a.c[0].skin = 89;
    const int op = STOP | NODIFF | KEEP_CELL | KEEP_EDGE | FREEZE;
    for (int w = 0; w < 4; w++) {
        d.d[112 + w] = 1;
        d.d[116 + w] = w / 2;
        auto &p = a.c[1 + w];
        p.motor = 0;
        p.write = 8; // one mismatch acceptable
        p.hold = w < 2 ? 18 : 7;
        a.c[5 + w].skin = 32 + 16 * (w / 2) + w % 2;
        p.skin = a.c[5 + w].skin ^ (w % 2 ? 128 : 64);
        a.c[0].e[w] = {B(2 + w), 8, 0};
    }
    a.edges = 4;
    a.c[9].skin = 68;
    U clock = 0;
    int feet = 0, locks = 0;
    auto step = [&](int skin, int dir, int ctx) {
        Frame f{}, r{};
        auto m = a;
        U coin = rand8(key8(1201001345), ++clock, 25);
        fast::begin(a, d, skin, coin, op, f);
        ref::begin(m, d, skin, coin, op, r);
        if (skin >= 0) {
            if (!f.a || (f.work >= 2 && f.work <= 5))
                throw std::logic_error("silent units cannot steer");
            // The belt supplies intervening contacts independently of locomotion. Only the lock tests
            // action.
            if (f.a == 1 && (!belt || skin == 89))
                f.h = STALL;
            else if (skin == 89) {
                if (f.ctx != ctx || !f.dual || bits8(f.quiet) != 2 ||
                    f.t - f.origin[ctx % 2 ? 0 : 1] < 36)
                    throw std::logic_error("context separation");
                f.home = 1;
                ++locks;
                if (f.a == dir + 1) {
                    f.h = FOOD;
                    f.y = 256 * CAL;
                } else
                    f.h = BUMP;
            } else if (belt && (skin == 48 || skin == 49)) {
                // A near-cue refuelling plate sustains this long fixture and is blind to the door.
                f.h = FOOD;
                f.y = 104 * CAL;
            } else if (skin != 32 && skin != 33 && skin != 48 && skin != 49) {
                f.h = belt ? ADVANCE : FOOD;
                f.y = belt ? 0 : 3 * CAL;
                feet++;
            } else
                f.h = ADVANCE;
        }
        r.home = f.home;
        r.h = f.h;
        r.y = f.y;
        fast::learn(a, d, op, f);
        ref::learn(m, d, op, r);
        if (memcmp(&r, &f, sizeof f) || memcmp(&m, &a, sizeof m) || f.died)
            throw std::logic_error("online mismatch");
        return f;
    };
    int before[4]{};
    for (int regime = 0; regime < 6; regime++) {
        int door[5]{1, 2, 3, 4, 5};
        U word = rand8(key8(1208000112), regime, 10);
        for (int i = 4; i > 0; i--) {
            int b = word % (i + 1);
            word /= i + 1;
            std::swap(door[i], door[b]);
        }
        std::cout << "permuted law " << regime << " doors ";
        for (int x : door)
            std::cout << x;
        int solved[4]{}, stable = 0, changed = 0;
        int reps = regime < 3 ? 16 : 24;
        for (int r = 1; r <= reps; r++)
            for (int i = 0; i < 4; i++) {
                int x = i & 1, y = i / 2;
                int goal = door[regime < 3 ? x ^ y : regime == 3 ? x & y : regime == 4 ? x | y : i];
                int n = 0;
                for (int turn = 0; turn < 48; turn++) {
                    int skin = n == 0 ? 32 + x : n <= 35 ? 68 : n == 36 ? 48 + y : n == 37 ? 89 : -1;
                    if (belt && (n == 10 || n == 20))
                        skin = a.c[1 + x].skin ^ (n == 20 ? 8 : 0);
                    Frame f = step(skin, goal, i + 1);
                    if (belt && (n == 10 || n == 20) &&
                        (!f.protected_latch || a.c[1 + x].code != 32 + x))
                        throw std::logic_error("silent cue overwritten by near wallpaper");
                    if ((belt && n < 37) || f.a > 1) {
                        if (n == 37) {
                            if (f.y && !solved[i])
                                solved[i] = r;
                            // Convergence is tested over the final 16 decisions, including all
                            // combinations.
                            stable += (r > reps - 4 && f.y > 0);
                        }
                        ++n;
                    }
                }
                if (n != 38)
                    throw std::logic_error("stalled fixture");
                if (r == reps) {
                    changed += before[i] != goal;
                    before[i] = goal;
                }
            }
        std::cout << " first successes";
        for (int x : solved)
            std::cout << " " << x;
        std::cout << " changed " << changed << "\n";
        std::cout << "stable last decisions " << stable << "/16" << std::endl;
        ok(stable == 16 && changed > 0, "online zero-prior lock / last 16 decisions");
    }
    ok(locks == 480 && feet == 480 * 35, "35 intervening steps, no direct writes to lock value rows");
}

void legacyChecks() {
    // Fail loudly even if the scalar implementation agrees on a wrong algorithm.
    ok(sizeof(Pool) == 1920 && sizeof(Cell) == 94 && sizeof(Cell::q_base) + sizeof(Cell::dq) == 60,
       "unchanged 60-byte action budget, pool < 2048");
    DNA d{};
    d.d[109] = 25;
    d.d[107] = 19;
    d.d[106] = 46;
    for (int impact : {HARM, BUMP}) {
        for (int c = 1; c <= 4; c++) {
            auto p = seed();
            Frame f{};
            f.a = 4;
            f.work = 1;
            f.x = 1;
            f.ctx = c;
            f.h = impact;
            f.home = (impact == HARM);
            f.pre = p.cash;
            f.cost = 292;
            p.cash -= f.cost;
            f.y = (impact == HARM ? -18 * CAL : 0);
            auto v = p;
            auto r = f;
            fast::learn(p, d, STOP, f);
            ref::learn(v, d, STOP, r);
            ok(!memcmp(&p, &v, sizeof p) && !memcmp(&f, &r, sizeof f) && !p.pending && f.paidtd == 2 &&
                   f.goal == (impact == HARM ? -577 : -37),
               "wall immediate or terminal toxin, scalar and GPU formulation");
            auto &z = p.c[0];
            bool all = z.tries_base == (1 << 3) && z.q_base[3] < 0;
            int sum = 0;
            for (int j = 0; j < 5; j++) {
                int q = fast::value(z, j, 3);
                if (j)
                    sum += z.dq[j - 1][3];
                all &= q < 0 && fast::choose(z, j, d.d, 31u << 15) != 3;
            }
            // Distinguish a shared flag from masking by other untested high scores.
            z.tries_base = 63;
            for (int j = 0; j < 5; j++)
                all &= fast::choose(z, j, d.d, 31u << 15) != 3;
            ok(all && sum == 0, impact == HARM ? "toxin shared inhibition in base + four contexts"
                                               : "wall shared inhibition in base + four contexts");
        }
    }
    {
        auto p = seed();
        Frame f{};
        f.a = 5;
        f.h = HARM;
        f.ctx = 3;
        f.work = 1;
        f.x = 1;
        f.cost = 292;
        f.pre = p.cash;
        f.y = -18 * CAL;
        p.cash -= 292;
        auto v = p;
        auto r = f;
        fast::learn(p, d, STOP, f);
        ref::learn(v, d, STOP, r);
        ok(!p.pending && p.c[0].tries_base == 16 && p.c[0].q_base[4] < 0 && f.pain_bound,
           "immediate injury with shared visit");
        bool pass = f.goal == -577 && !memcmp(&p, &v, sizeof p) && !memcmp(&f, &r, sizeof f);
        for (int i = 0; i <= 4; i++)
            pass &= fast::value(p.c[0], i, 4) < -48 && fast::choose(p.c[0], i, d.d, 31u << 20) != 4;
        ok(pass, "nonterminal toxin ignores positive future and suppresses all five rows");
        auto &z = p.c[0];
        z.q_base[1] = 557;
        z.tries_base = 63;
        Frame g{};
        g.a = 2;
        g.work = 1;
        g.h = BUMP;
        g.x = 1;
        g.cost = 292;
        g.pre = p.cash;
        p.cash -= 292;
        fast::learn(p, d, STOP, g);
        ok(g.goal == -37 && z.q_base[1] == -37 && !p.pending, "wall cannot self-bootstrap from 557");
        bool capped = true;
        for (int q = -512; q < 0; q++) {
            z.q_base[1] = q;
            for (int coin = 0; coin <= 31; coin++)
                capped &= fast::choose(z, 0, d.d, U(coin << 5)) != 1;
        }
        ok(capped, "all familiar negative scores rank below zero");
    }
    auto s = seed(2);
    auto &u = s.c[0];
    int acc = 0;
    for (int i = 0; i < 50000; i++) {
        U h = hash8(100 + i);
        int a = h % 6, c = (h >> 8) % 5;
        int by = int((h >> 12) % 120001) - 60000;
        Cell copy = u;
        int m = fast::move_value(u, c, a, by);
        int n = ref::adjust(copy, c, a, by);
        int sum = 0;
        for (int j = 0; j < 4; j++) {
            sum += u.dq[j][a];
            if (abs(int(u.dq[j][a])) > 16383)
                throw std::logic_error("saturation");
            acc += abs(int(u.dq[j][a])) == 16383;
        }
        if (m != n || sum || memcmp(&u, &copy, sizeof u))
            throw std::logic_error("Inexact signed update");
    }
    ok(acc > 0, "50000 saturation and signed zero-sum projection checks");
    auto before = u;
    fast::move_value(u, 0, 2, -1);
    ok(!memcmp(before.dq, u.dq, sizeof u.dq), "base learning cannot change residuals");
    s = seed(2);
    s.c[0].e[0] = {2, 8, 0};
    s.edges = 1;
    s.c[1].wrote = s.age;
    s.c[0].q_base[3] = 1024;
    s.c[0].dq[0][2] = 2048;
    s.c[0].dq[1][2] = -2048;
    auto plain = s;
    Frame f{}, g{};
    fast::begin(s, d, 0, 0, STOP, f);
    fast::begin(plain, d, 0, 0, STOP | POOL_CTX, g);
    ok(f.mask == g.mask && f.mask == 1 && g.ctx == 0 && f.residual && f.a == 3 && g.a == 4,
       "pool intervention keeps baseline and signals");
    auto &a = plain.c[0];
    auto v = a;
    g.h = BUMP;
    fast::learn(plain, d, POOL_CTX, g);
    ok(!memcmp(a.dq, v.dq, sizeof a.dq) && a.q_base[3] < 0 && a.tries_base == 8,
       "pool intervention writes baseline with no residual leak");
    // A pocket with two already leased links. Rent + movement = 298 ticks on both steps.
    auto path = [&](int op, bool observed) {
        Pool t = seed(2);
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 6; j++)
                t.c[i].q_base[j] = -240;
            t.c[i].tries_base = 63;
            t.c[i].e[0] = {B(2 - i), 8, 0};
            t.c[i].wrote = t.age;
        }
        t.edges = 2;
        t.c[0].q_base[3] = 557;
        t.c[0].q_base[2] = -137;
        t.c[1].q_base[1] = 546;
        DNA p{};
        p.d[107] = 19;
        p.d[110] = -48;
        int code = STOP | NODIFF | KEEP_EDGE | FREEZE | op;
        int chosen = 0, entries = 0;
        auto copy = t;
        for (int j = 0; j < 5; j++) {
            int x = (j >= 2 && !observed) ? 6 : j % 2;
            Frame y{}, r{};
            fast::begin(t, p, x, 0, code, y);
            ref::begin(copy, p, x, 0, code, r);
            if (memcmp(&r, &y, sizeof y) || memcmp(&t, &copy, sizeof t))
                throw std::logic_error("prior trace");
            if (!observed && j == 2) {
                ok(!y.loop, "ejection toward another texture is not a confirmed two-step return");
                return;
            }
            if (j % 2 == 0) {
                chosen = y.a - 1;
                if (j == 2) {
                    int q = fast::value(t.c[0], y.ctx, 3);
                    std::cout << "prior 557 after one excursion " << q << " echo " << bool(op & ECHO)
                              << "\n";
                    if (op & ECHO) {
                        ok(q == 518 && chosen == 3 && !y.loop, "D146 echo control repeats 557 -> 518");
                        return;
                    }
                    if (q != -75 || y.loop != 1)
                        throw std::logic_error("missing net first-round credit");
                }
                if (chosen == 2) {
                    ok(entries == 2 && j == 4 && fast::value(t.c[0], y.ctx, 3) == -150 && y.loop &&
                           t.cash == START - 5 * 298,
                       "557 / -137 reroute by second return with exactly paid physical costs");
                    return;
                }
                if (chosen != 3)
                    throw std::logic_error("unexpected control");
                ++entries;
            }
            y.h = r.h = j % 2 ? REBOUND : ADVANCE;
            fast::learn(t, p, code, y);
            ref::learn(copy, p, code, r);
            if (memcmp(&y, &r, sizeof y) || memcmp(&t, &copy, sizeof t))
                throw std::logic_error("return trace");
            if (j % 2 && !(op & ECHO) && (t.pending || y.goal != -37))
                throw std::logic_error("return bootstrapped");
        }
        throw std::logic_error("still cycling");
    };
    path(0, true);
    path(POOL_CTX, true);
    path(ECHO, true);
    path(0, false);
    // Real non-exact writes, priority and refractory period in the same cell.
    Pool t = seed(2);
    auto &l = t.c[1];
    l.skin = 255;
    l.motor = 0;
    l.hold = 22;
    l.write = 32;
    d = {};
    d.d[110] = 10;
    d.d[103] = -48;
    auto copy = t;
    auto stimulate = [&](int x, int flags) {
        Frame f{}, r{};
        fast::begin(t, d, x, 31u << 5, STOP | NODIFF | KEEP_CELL | FREEZE | flags, f);
        ref::begin(copy, d, x, 31u << 5, STOP | NODIFF | KEEP_CELL | FREEZE | flags, r);
        f.h = r.h = ADVANCE;
        fast::learn(t, d, flags, f);
        ref::learn(copy, d, flags, r);
        if (f.work != 1 || memcmp(&f, &r, sizeof f) || memcmp(&copy, &t, sizeof t))
            throw std::logic_error("silent mismatch");
        return f;
    };
    auto z = stimulate(252, 0);
    ok(z.quietwrite == 1 && z.broad && l.code == 252, "silent non-exact recruitment");
    H at = l.wrote;
    int blocks = 0;
    for (int j = 0; j < 35; ++j)
        blocks += stimulate(255 - (j % 2), 0).protected_latch;
    ok(blocks == 35 && l.wrote == at && l.code == 252 && fast::emitting(t, l, 0),
       "35 gap 0 or 1 ordinary ADVANCE contacts cannot wash out a silent bit");
    for (int j = 35; j < 62; ++j)
        stimulate(255, 0);
    ok(l.wrote == at && l.code == 252 && fast::emitting(t, l, 0), "inclusive last refractory tick");
    stimulate(241, 0);
    ok(l.code == 241 && l.wrote == t.age, "trace changes on expiry");
    auto free = stimulate(255, UNHOLD);
    ok(l.code == 255 && free.quietwrite, "unhold removes the protection");
    l.hold = 16;
    ok(fast::width(l) == 34, "GRN hold central span");
}
void v10checks() {
    DNA d{};
    d.d[107] = 19;
    d.d[106] = 30;
    d.d[109] = 0;
    auto wall = [&](int cut) {
        int init[6] = {-307, -41, -265, -387, -365, -470};
        auto b = seed(1);
        auto &z = b.c[0];
        z.tries_base = 63;
        for (int i = 0; i < 6; i++)
            z.q_base[i] = init[i];
        auto p = b;
        int mode = STOP | OFF | NODIFF | cut;
        for (int t = 0; t < 56; t++) {
            Frame f{}, r{};
            U coin = rand8(917, t, 4);
            fast::begin(b, d, 0, coin, mode, f);
            ref::begin(p, d, 0, coin, mode, r);
            if (f.a != 2) {
                ok(f.a > 2 && !memcmp(&f, &r, sizeof f) && !memcmp(&b, &p, sizeof b),
                   "route unlocked, alternative physical exit selected");
                return t;
            }
            b.cash -= 327 - f.cost;
            p.cash -= 327 - r.cost;
            f.cost = r.cost = 327;
            f.h = r.h = BUMP;
            fast::learn(b, d, mode, f);
            ref::learn(p, d, mode, r);
            if (memcmp(&f, &r, sizeof f) || memcmp(&b, &p, sizeof b))
                throw std::logic_error("wall witness");
        }
        return 56;
    };
    int bumped = wall(0), stuck = wall(NO_RELAX);
    std::cout << "wall repeats active " << bumped << " ablated " << stuck << "\n";
    ok(bumped > 0 && bumped <= 7 && stuck == 56, "D150 all-tried wall lock and counterfactual");
    auto poison = [&](int cut) {
        auto b = seed(2);
        b.c[0].q_base[2] = 4245;
        b.c[1].q_base[1] = 5841;
        b.c[0].tries_base = 63;
        // Replay D150 law change using the recorded bill, address, step and successor.
        d.d[109] = -5;
        int flags = STOP | OFF | NODIFF | cut;
        Frame f{};
        f.x = 1;
        f.a = 3;
        f.work = 1;
        f.h = HARM;
        f.y = -11520;
        f.pre = b.cash;
        f.ctx = 4;
        f.cost = 465;
        b.cash -= f.cost;
        Frame r = f;
        auto p = b;
        fast::learn(b, d, flags, f);
        ref::learn(p, d, flags, r);
        Frame a{}, s{};
        fast::begin(b, d, 1, 0, flags, a);
        ref::begin(p, d, 1, 0, flags, s);
        ok(!memcmp(&r, &f, sizeof f) && !memcmp(&s, &a, sizeof s) && !memcmp(&p, &b, sizeof p) &&
               b.c[1].q_base[1] == 5841 &&
               (cut ? a.nextval == 5841 : (f.pain_bound && f.goal < 0 && !a.paidtd)),
           "same local harm, identical successor at gamma 63/64");
        return fast::value(b.c[0], 4, 2);
    };
    int hurt = poison(0), unbound = poison(UNBOUNDED);
    std::cout << "pain 4245 -> " << hurt << " uncapped " << unbound << "\n";
    ok(hurt == -1498 && unbound == 4249, "D150 poison dividend removed");
    auto z = seed(2);
    z.c[1].motor = 0;
    d.d[97] = 32;
    auto v = z;
    Frame n{}, legacy{};
    fast::begin(z, d, 1, 0, NODIFF, n);
    fast::begin(v, d, 1, 0, NODIFF | ALL_NEAR, legacy);
    ok(n.uncovered && n.child == 3 && !legacy.child, "silent duplicate cannot veto motor recruitment");
    z = seed(6);
    d.d[105] = -10;
    z.edges = 4;
    for (int u = 1; u < 6; u++) {
        z.c[u].wrote = 1;
        if (u <= 4)
            z.c[0].e[u - 1] = {B(u + 1), 8, 0};
    }
    v = z;
    n = {};
    legacy = {};
    fast::wire(z, 0, d.d, 0, n, 0);
    fast::wire(v, 0, d.d, UNSTABLE, legacy, 0);
    ok(n.guarded && !n.bound && !n.wire && legacy.bound && v.c[0].e[0].id == 6,
       "conducting port protected from replacement, no hidden fee");
    z.c[1].wrote = 0;
    n = {};
    fast::wire(z, 0, d.d, 0, n, 0);
    ok(n.bound == 1 && n.wire == 60, "nonconducting port can rebind and pays actual fee");
    auto &c = z.c[0];
    c.q_base[4] = -300;
    c.dq[0][4] = -200;
    c.dq[1][4] = 200;
    n = {};
    n.a = 2;
    n.ctx = 1;
    n.coin = 3;
    fast::rest(c, d.d, 0, n);
    ok(c.q_base[4] > -300 && c.dq[0][4] > -200 &&
           c.dq[0][4] + c.dq[1][4] + c.dq[2][4] + c.dq[3][4] == 0 && n.relaxed &&
           fast::value(c, 2, 4) == -100 && fast::value(c, 3, 4) == -300,
       "unselected negative and contrast approach rest at zero sum");
    auto keep = c;
    d.d[111] = -48;
    fast::rest(c, d.d, 0, n);
    ok(!memcmp(&keep, &c, sizeof c), "genetic relaxation off");
}
void ecology() {
    int rooms = 0, delays = 0;
    for (int w = 0; w < 256; w++) {
        Job j{U(1200100000 + w), 2 + w % 3, 0, 0, 0, -1};
        U k = key8(j.id);
        Meadow field{};
        Pasture scalar{};
        bool surfaces[256]{};
        int distinct = 0;
        int size = 8 + rand8(k, 0, 66) % 13;
        for (int i = 0; i < 40; i++)
            if (i < 17 + size || i >= 37) {
                field.node = i;
                scalar.node = i;
                int x = field.skin(k);
                if (surfaces[x] || scalar.skin(k) != x)
                    throw std::logic_error("room alias");
                surfaces[x] = true;
                distinct++;
            }
        rooms |= 1 << (distinct - 28);
        for (int lap = 0; lap < 48; lap++) {
            field.open(j, k, lap);
            scalar.open(j, k, lap);
            int steps = 0;
            while (field.node != -1) {
                if (field.node >= 17 && field.node < 37)
                    ++steps;
                Meadow best{};
                Pasture second{};
                int hits = 0;
                for (int a = 0; a <= 5; a++) {
                    auto x = field;
                    auto z = scalar;
                    Frame u{}, v{};
                    x.act(j, k, a, u);
                    z.act(j, k, a, v);
                    if (x.node != z.node || x.flag() != z.flag() || memcmp(&u, &v, sizeof u))
                        throw std::logic_error("passage");
                    if (u.lot >= 3 || u.lot == 1 || (field.node >= 15 && field.node < 39 && a == 1)) {
                        best = x;
                        second = z;
                        hits++;
                    }
                }
                if (hits != 1)
                    throw std::logic_error("rich path");
                field = best;
                scalar = second;
            }
            if (steps < 20 || steps > 35)
                throw std::logic_error("corridor");
            delays |= 1 << (steps - 20);
        }
    }
    ok(rooms == 8191, "all 13 texture budgets 28..40 have unique reachable node labels");
    ok(delays == 65535,
       "12288 training rich paths span 20..35 contacts, independent action enumeration");
}
