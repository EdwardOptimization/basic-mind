#include "brain.h"
#include "scalar.h"
#include "meadow.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
static int nb;
#define OK(v, label)                                                                                   \
    do {                                                                                               \
        if (!(v)) {                                                                                    \
            fprintf(stderr, "FAIL %s line %d\n", label, __LINE__);                                     \
            std::abort();                                                                              \
        }                                                                                              \
        printf("ok %d %s\n", ++nb, label);                                                             \
    } while (0)
DNA probe() {
    DNA a{};
    auto g = a.d;
    g[0] = 48;
    g[9] = 12;
    g[10] = -12;
    g[12] = -16;
    g[22] = 32;
    g[31] = 32;
    g[38] = -40;
    g[44] = -36;
    g[87] = 0;
    g[88] = 22;
    g[91] = 18;
    g[92] = -32;
    g[93] = g[94] = -48;
    g[95] = 48;
    g[96] = 48;
    g[97] = g[98] = -35;
    g[99] = 25;
    g[100] = g[101] = 47;
    g[102] = 24;
    g[103] = -34;
    g[104] = -48;
    g[105] = 36;
    g[106] = -48;
    g[107] = 32;
    for (int i = 108; i < 112; i++)
        g[i] = 32;
    g[112] = 48;
    g[113] = 22;
    g[126] = 23;
    return a;
}
void elementary() {
    DNA a = probe();
    Pool p{};
    fast::birth(p);
    OK(p.n == 1 && p.edges == 0 && p.cash == START && !p.c[0].wrote && p.alive == 1,
       "single cold zygote");
    OK(sizeof(Pool) == 2000 && sizeof(Cell) == 98 && sizeof(DNA) == 144, "private layout");
    for (int j = 1; j <= 5; ++j)
        for (int d = -1; d <= 1; d++) {
            Pool z = p;
            Frame r{};
            int fee = j == 1 ? 39 : j == 2 ? 480 : j == 3 ? 60 : j == 4 ? 74 : 11520;
            z.cash = fee + d;
            bool live = fast::charge(z, fee, j, r);
            OK(live == (d > 0) && z.cash == d && r.cost == fee && r.died == (d > 0 ? 0 : j),
               "metabolic boundary");
        }
    Frame q{};
    q.start = 1;
    q.z[6] = 121;
    fast::begin(p, a, 0, 0, q);
    OK(q.child == 2 && p.n == 2 && q.milk == 480 && !q.build, "synthesis from yolk");
    OK(!p.c[1].motor && p.c[1].wrote == 1 && width(p.c[1]) >= 35 && q.quietwrite,
       "asymmetric silent daughter");
    OK(q.bound == 2 && p.edges == 1 && q.wire == 60, "chemical match and synthesis rent");
    Frame t{};
    t.start = 1;
    t.z[7] = -62;
    fast::begin(p, a, 0, 0, t);
    OK(t.quiet && t.mask && t.ctx < 0 && t.work == 1 && p.c[1].code == 121,
       "quiet signal drives real motor dendrite");
    OK(t.base == 36 + 2 * 3 + 1, "living edge rent");
    t.h = EMPTY;
    Cell cell = p.c[0];
    fast::learn(p, a, 0, t);
    OK(!memcmp(&cell, &p.c[0], sizeof(cell)) && !p.pending, "late plate preserves memory");
    Pool y{};
    fast::birth(y);
    y.age = 128;
    Frame w{};
    w.start = 1;
    w.z[6] = 121;
    fast::begin(y, a, 0, 0, w);
    OK(y.yolk == 0 && w.build == 480 && !w.milk, "finite yolk expires");
    Frame e{};
    p.age = 540;
    p.cursor = 1;
    fast::prune(p, a.d, 0, e);
    OK(p.edges == 0 && p.n == 1 && p.alive == 1 && e.removed == 2 && e.snip == 1,
       "apoptosis cleans incident links");
    p = y;
    p.age = 300;
    p.cursor = 0;
    for (auto &l : p.c[0].e)
        if (l.id)
            l.idle = 13;
    e = {};
    fast::prune(p, a.d, 0, e);
    OK(e.snip == 1 && !p.edges && p.n == 2, "independent synapse recycling");
    p = y;
    p.age = 160;
    Frame b{};
    b.start = 1;
    b.z[7] = 66;
    fast::begin(p, a, POOL_CTX, POOL_CTX, b);
    OK(b.mask && b.ctx == 0 && b.quiet, "pool residual incision retains transmission");
    Pool f = y;
    Frame r{};
    r.start = 1;
    r.z[7] = 66;
    fast::begin(f, a, 0, MUTE, r);
    OK(!r.mask && !r.ctx, "mute blocks quiet projection");
    p = y;
    p.c[0].e[3] = {};
    p.edges = 0;
    p.c[1].tag = 254;
    p.c[0].rec = 0;
    b = {};
    b.start = 1;
    fast::begin(p, a, 0, 0, b);
    OK(p.edges == 0, "affinity rejection");
    Pool cold{};
    fast::birth(cold);
    Frame n{};
    n.start = 1;
    n.z[6] = 121;
    fast::begin(cold, a, 0, NODIFF, n);
    OK(n.child == 2 && cold.c[1].motor == cold.c[0].motor && !memcmp(cold.c[0].r, cold.c[1].r, 6),
       "homogeneous clamp");
}
void physics() {
    Meadow m{};
    m.open(Job{1400000000, 1}, 21, 0);
    Frame f{};
    f.ux = 80;
    m.act(f);
    int vx = m.vx;
    f = {};
    m.act(f);
    OK(m.vx > 0 && m.vx < vx && m.x > vx, "mass and viscous coasting");
    m.x = m.lip - 50;
    m.vx = 90;
    m.y = m.center(m.x);
    f = {};
    m.act(f);
    OK(f.soft && m.opened && f.y == 0, "compliant guard opens");
    m.x = m.lip - 10;
    m.opened = 0;
    m.vx = 226;
    f = {};
    f.ux = 126;
    m.act(f);
    OK(m.vx < 0 && f.h == HARM && f.y < 0 && !m.opened && f.fx < 0,
       "overload barrier damage and rebound");
    int cost = f.y;
    m.x = 200;
    m.vy = -230;
    m.y = m.center(m.x) - m.span;
    m.vx = 0;
    f = {};
    f.uy = -126;
    m.act(f);
    OK(f.wall && f.impact > 180 && f.fy > 0 && f.y < 0, "curved wall normal injury");
    DNA a = probe();
    Pool p{};
    fast::birth(p);
    Frame q{};
    q.start = 1;
    q.z[0] = 116;
    a.d[104] = 8;
    fast::begin(p, a, 42, 0, q);
    p.c[0].bias = 4245;
    q.y = -11520;
    q.h = HARM;
    int prior = p.c[0].w[0];
    Pool u = p;
    Frame j = q;
    fast::learn(p, a, 0, q);
    fast::learn(u, a, UNBOUNDED, j);
    fast::commit(u, a.d, UNBOUNDED, 5841, j);
    OK(q.pain_bound && q.goal < 0 && q.nextval == 0 && q.paidtd < 0 && p.c[0].bias < 4245 &&
           p.c[0].w[0] < prior && p.c[0].brake[0] < 0,
       "negative pain credit even with optimistic successor");
    OK(j.nextval == 5841 && j.goal > 0 && cost < 0, "unbounded intervention restores credit");
    p = {};
    fast::birth(p);
    a.d[0] = -18;
    m.open(Job{1400000001, 2}, 2, 0);
    m.wind = m.bend = m.tilt = 0;
    int escape = 0;
    for (int t = 0; t < 8; t++) {
        Frame h{};
        m.see(h);
        fast::begin(p, a, 0, STOP, h);
        m.act(h);
        fast::learn(p, a, STOP, h);
        if (m.x > 0) {
            escape = t + 1;
            break;
        }
    }
    OK(escape >= 2 && escape <= 5, "wall force inhibition escapes");
    a = probe();
    int passes = 0;
    std::set<int> lateral;
    for (int i = 0; i < 64; i++) {
        p = {};
        fast::birth(p);
        m.open(Job{1400000002, 2}, key8(1400000002 + i), 0);
        for (int t = 0; t < 60 && !m.done; t++) {
            Frame h{};
            m.see(h);
            fast::begin(p, a, rand8(i, t, 7), STOP, h);
            m.act(h);
            lateral.insert(h.uy);
            fast::learn(p, a, STOP, h);
            if (h.cross && p.n == 1) {
                ++passes;
                break;
            }
        }
    }
    printf("one motor crossed %d of 64, %zu lateral outputs\n", passes, lateral.size());
    OK(passes == 64 && lateral.size() > 30, "continuous vector generalizes across gradients");
}

struct Tests {
    int hit[4], plate[4], wall[4], released[4], read[4], live[4], paths[4], tail[4], keep[4], blank[4],
        changed[4], opposed[4], clean[4], combos[4], tailplate[4];
    int min_gap = 999, min_delay = 999, min_b = 999;
};
Tests course(U salt, DNA a, int op = 0, bool verbose = false) {
    Pool p{};
    fast::birth(p);
    if (p.c[0].gain[0] || p.c[0].gain[1] || p.n != 1 || p.edges)
        abort();
    Tests s{};
    int bit = int(hash8(salt) & 1);
    for (int h = 0; h < 4; h++) {
        U k = (rand8(salt, h, 14) & ~1u) | bit;
        for (int lap = 0; lap < 32; lap++) {
            Meadow m{};

            U noise = rand8(salt, h * 32 + lap, 60);
            // Randomized balanced signs. Keep all geometry, diameter, friction,
            // amplitude, signal phase and force law at their sampled physical values.
            int pair = (lap % 4) ^ int(rand8(salt, h * 8 + lap / 4, 36) % 4);
            // Draw physical inputs from the ordinary generator in this phase, stratified
            // by sign pair. Never inject an answer or edit an event, draw, or trajectory.
            for (int n = 0;; n++) {
                if (n > 400)
                    abort();
                int stamp = (h % 2) * 24 + (lap % 24) + 48 * (n + lap);
                m.open(Job{1400000250, 2}, k, stamp);
                if (int(m.bv > 0) + 2 * int(m.cv > 0) == pair)
                    break;
            }
            int first = -1, far = -1, near = -1, last = -1, got = 0, action = 0, terminal = 0,
                blind = 0;
            int branch = 0, seen = 0, shadow = 0, wall = 0, coin = 0, cross = -1, learn = 0, was = 0,
                delta = 0;
            int lastcue = 0, fare = 0;
            for (int t = 0; t < Meadow::WIDTH; ++t) {
                Frame f{};
                if (p.cash > 0)
                    m.see(f);
                fast::begin(p, a, rand8(noise, t, 30), op, f);
                if (!f.a)
                    continue;
                if (f.mark == 1) {
                    if (first < 0)
                        first = t;
                    far = t;
                    fare++;
                    if (f.quietwrite)
                        lastcue = p.age;
                }
                if (f.mark == 2) {
                    if (near < 0)
                        near = t;
                    last = t;
                    for (int j = 0; j < 4; j++) {
                        if (!(f.mask >> j & 1))
                            continue;
                        auto &z = p.c[f.origin[j] - 1];
                        if (!z.motor && lastcue && z.wrote >= first + p.age - t &&
                            z.wrote <= far + p.age - t && valid(p, z))
                            shadow |= f.ctx != 0;
                    }
                    seen |= f.quiet && f.ctx;
                }
                if (!f.mark && far >= 0 && (f.z[6] || f.z[7] || f.ctx))
                    blind++;
                m.act(f);
                if (f.cross) {
                    branch = f.right ? 1 : -1;
                    cross = t;
                }
                if (f.lot) {
                    f.y = f.claim;
                    f.h = FOOD;
                }
                f.home = m.done || t + 1 == Meadow::WIDTH;
                int before = p.c[0].gain[1];
                fast::learn(p, a, op, f);
                if (f.lot == 2 || f.stopwall) {
                    if (f.ctx || f.z[6] || f.z[7] || last < 0)
                        abort();
                    if (f.stopwall && (f.h != BUMP || f.goal >= 0 || f.y || !f.stuck))
                        abort();
                    if (f.stopwall)
                        wall = 1;
                    got = f.lot == 2;
                    terminal = t;
                    s.min_delay = std::min(s.min_delay, t - last - 1);
                    learn = f.credit;
                    was = before;
                    delta = f.paidtd;
                    action = f.ux;
                    if (f.stopwall && (learn & 2))
                        s.opposed[h]++;
                }
                if (f.home && p.tagged)
                    abort();
            }
            if (p.cash > 0)
                s.live[h]++;
            if (near >= 0 && far >= 0) {
                s.min_gap = std::min(s.min_gap, near - far - 1);
                s.min_b = std::min(s.min_b, fare);
                s.paths[h]++;
            }
            s.hit[h] += branch == 1;
            s.plate[h] += got;
            s.wall[h] += wall;
            s.clean[h] += !blind;
            s.read[h] += seen;
            s.keep[h] += shadow;
            s.released[h] += terminal > last && terminal != 0 && (learn & 16);
            s.changed[h] += got && (learn & 2);
            if (lap >= 16) {
                s.tail[h] += branch == 1;
                s.tailplate[h] += got;
                if (got)
                    s.combos[h] |= 1 << pair;
            }
            if (verbose)
                printf("%d.%02d bc%d goal%d branch%d read%d delay%d cross%d pay%d wall%d tr%d delta%d "
                       "gain %d>%d cash%d nx%d ux%d\n",
                       h, lap, pair, m.correct, branch, shadow, terminal - last - 1, cross, got, wall,
                       learn, delta, was, p.c[0].gain[1], p.cash / CAL, p.n, action);
        }
    }
    return s;
}
DNA fixture_genes() {
    DNA a = probe();
    a.d[9] = 11;
    a.d[10] = -11;
    a.d[12] = -33;
    a.d[103] = -34;
    a.d[105] = 45;
    a.d[107] = 48;
    a.d[126] = 22;
    return a;
}
void switching(U salt) {
    DNA a = fixture_genes();
    auto s = course(salt, a, 0, std::getenv("TRACE"));
    printf("seed %u min b dwell=%d corridor=%d blank=%d\n", salt, s.min_b, s.min_gap, s.min_delay);
    for (int h = 0; h < 4; h++)
        printf("phase %d live %d eligible %d quiet %d same-source %d clean %d correct %d disk %d wall "
               "%d actor %d changed %d wall-updates %d final16 %d disks %d combo %d\n",
               h, s.live[h], s.paths[h], s.read[h], s.keep[h], s.clean[h], s.hit[h], s.plate[h],
               s.wall[h], s.released[h], s.changed[h], s.opposed[h], s.tail[h], s.tailplate[h],
               s.combos[h]);
    OK(s.min_b >= 4 && s.min_gap >= 36 && s.min_delay >= 7,
       "real curved flight with 36+ and 7+ blank intervals");
    for (int h = 0; h < 4; h++) {
        OK(s.live[h] == 32 && s.paths[h] == 32 && s.clean[h] == 32,
           "no missed/dead trials and no cue in flight");
        OK(s.tail[h] >= 15 && s.tailplate[h] >= 15 && s.combos[h] == 15,
           "delayed physical XOR first crossing and uptake, final 16");
    }
    OK(s.wall[1] && s.wall[2] && s.wall[3] && s.opposed[1] && s.opposed[2] && s.opposed[3],
       "after every inversion dead end reaches actor through trace");
}

void trace_test() {
    DNA a = fixture_genes();
    Pool p{};
    fast::birth(p);
    p.n = 2;
    p.alive = 3;
    Frame start{};
    start.a = 1;
    start.work = 1;
    start.uy = 48;
    start.ctx = 112;
    start.innovation[1] = 14;
    start.cost = 32;
    fast::learn(p, a, 0, start);
    int trace = p.c[0].tr[1];
    OK(trace > 127 && p.c[0].ctx_el > 127 && p.tagged == 1,
       "16-bit local actor and critic eligibility");
    for (int t = 0; t < 12; t++) {
        Frame f{};
        f.a = 1;
        f.work = 2;
        fast::commit(p, a.d, 0, 0, f);
        fast::learn(p, a, 0, f);
    }
    OK(p.c[0].tr[1] > 1000 && p.c[0].tr[1] < trace && p.c[0].ctx_el > 1000 && p.priorctx == 0 &&
           p.pending == 2,
       "12 neutral steps and driver handover retain tagged source");
    auto terminal = [&](Pool &life, int mode, int h) {
        Frame end{};
        end.a = 1;
        end.work = 2;
        end.home = 1;
        end.h = h;
        end.ux = 116;
        end.cost = 80;
        end.y = h == FOOD ? 296 * CAL : 0;
        end.stuck = h == BUMP;
        fast::commit(life, a.d, mode, 0, end);
        fast::learn(life, a, mode, end);
        return end;
    };
    for (int h : {FOOD, BUMP, EMPTY}) {
        Pool u = p;
        auto f = terminal(u, 0, h);
        if (h == EMPTY)
            OK(!u.c[0].gain[1] && !u.c[0].ctxv, "empty receipt preserves prior direction");
        else {
            int sign = h == FOOD ? 1 : -1;
            OK(sign * u.c[0].gain[1] > 0 && sign * u.c[0].ctxv > 0 && (f.credit & 31) == 31 &&
                   !u.c[1].gain[1] && f.ctx == 0 && sign * f.paidtd > 0,
               "original motor settles both delayed terms only via retained traces");
        }
        OK(!u.tagged && !u.c[0].tr[1] && !u.c[0].ctx_el, "terminal drop includes all past drivers");
    }
    for (int op : {INSTANT, POOL_CTX}) {
        Pool u = p;
        terminal(u, op, FOOD);
        OK(!u.c[0].gain[1] && !u.c[0].ctxv && !u.tagged, "intervention stops delayed settlement");
    }
    p.c[0].tr[1] = p.c[0].ctx_el = 30000;
    p.c[0].gain[1] = 127;
    p.c[0].ctxv = 15000;
    a.d[105] = a.d[103] = 48;
    terminal(p, 0, FOOD);
    OK(p.c[0].gain[1] == 127 && p.c[0].ctxv == 15000, "high TD and large signed traces saturate");
    Cell centre{};
    fast::express(centre, DNA{}.d, true);
    OK(width(centre) == 68, "unbiased residence window");
    centre.hold = 48;
    OK(width(centre) == 464, "extended latch range");
}
void contact_test() {
    Meadow m{};
    m.open(Job{1400000277, 4}, 27, 0);
    m.x = m.rail;
    m.y = m.center(m.x);
    m.opened = m.caught = 1;
    m.wind = 0;
    m.kick = 170;
    m.preload = 96;
    m.depth = 52;
    Meadow held = m;
    Frame j{};
    j.ux = 127;
    held.act(j);
    OK(!held.slid && held.caught && j.stuck && j.h == BUMP, "axial pressure cannot release shear pawl");
    Frame l{};
    l.uy = -26;
    l.ux = 35;
    held.act(l);
    OK(!l.shear && held.caught, "wrong shear stays constrained");
    Frame inputs[4]{};
    for (int r = 0; r < 4; r++) {
        m.depth = (r & 1) ? 52 : 8;
        m.preload = (r & 2) ? 96 : -96;
        m.see(inputs[r]);
    }
    bool rectangle = true;
    for (int i = 0; i < 8; i++)
        rectangle &= inputs[0].z[i] + inputs[3].z[i] == inputs[1].z[i] + inputs[2].z[i];
    OK(rectangle, "affine invariant z00+z11=z01+z10 rules out required +,-,-,+");
    DNA a{};
    a.d[0] = 36;
    a.d[21] = 32;
    a.d[92] = 16;
    a.d[93] = a.d[94] = a.d[96] = -48;
    a.d[95] = 48;
    a.d[38] = 20;
    a.d[106] = -48;
    a.d[104] = -48;
    a.d[88] = 48;
    a.d[136] = 48;
    a.d[137] = a.d[138] = -7;
    Pool p{};
    fast::birth(p);
    Meadow virgin = m;
    virgin.caught = 0;
    virgin.slid = 1;
    virgin.x = 0;
    virgin.y = 0;
    Frame init{};
    virgin.see(init);
    fast::begin(p, a, 127, 0, init);
    virgin.act(init);
    fast::learn(p, a, 0, init);
    for (int i : {0, 2}) {
        Meadow q = m;
        q.depth = 8;
        q.preload = inputs[i].z[5];
        Frame f{};
        q.see(f);
        fast::begin(p, a, 0, 0, f);
        q.act(f);
        fast::learn(p, a, 0, f);
        OK(f.child && f.shear && f.ux > 0 && !f.y,
           "touch recruits a shear specialist by signed differentiation");
    }
    OK(p.n == 3 && p.c[1].motor && p.c[2].motor, "common DNA develops two distinct motor daughters");
    int wins = 0;
    U active = 0;
    for (int r = 0; r < 4; r++) {
        Meadow q = m;
        q.depth = (r & 1) ? 52 : 8;
        q.preload = (r & 2) ? 96 : -96;
        Frame z{};
        q.see(z);
        Pool life = p;
        fast::begin(life, a, 0, STOP | OFF, z);
        active |= 1 << z.work;
        q.act(z);
        wins += z.shear && q.slid && !q.caught && !z.y;
    }
    OK(wins == 4 && bits8(active) == 2,
       "same 3-cell pool solves all motor contact quadrants with no synaptic shortcut");
    m.x = m.fork_x() - 350;
    m.caught = 0;
    m.slid = 1;
    m.y = m.center(m.x) + 74;
    auto other = m;
    other.correct = -m.correct;
    Frame f{}, g{};
    m.see(f);
    other.see(g);
    OK(!memcmp(f.z, g.z, sizeof(f.z)), "inverse outcomes invisible before physically entering Y");
    m.x = m.fork_x() + 700;
    m.crossed = 1;
    m.branch = 1;
    m.y = m.center(m.x) + 140;
    m.vy = -220;
    f = {};
    f.uy = -125;
    m.act(f);
    OK(m.branch == 1 && f.wall && m.y >= m.center(m.x) + m.nose(m.x) && f.fy > 0,
       "median prevents lateral branch swap");
    m.x = m.wallx() - 12;
    m.y = m.center(m.x) + 420;
    m.correct = -1;
    m.vx = 194;
    m.vy = 0;
    f = {};
    f.ux = 100;
    m.act(f);
    OK(m.done && f.stopwall && f.h == BUMP && f.stuck && m.vx == 0 && !f.claim && f.fx < 0,
       "damped blind alley has real normal impulse");
    m.branch = 0;
    m.x = 600;
    m.y = m.center(m.x) + 46;
    m.done = 0;
    f = {};
    m.see(f);
    OK(f.z[1] == (m.span - 46) / 8 && f.z[2] == (m.span + 46) / 8,
       "two local half-space distances only");
}
#ifndef HARNESS_ONLY
int main() {
    setbuf(stdout, nullptr);
    elementary();
    physics();
    trace_test();
    contact_test();
    for (U seed = 8087; seed < 8091; seed++)
        switching(seed);
    printf("%d tests passed\n", nb);
}
#endif
