#include "clockwork.h"
#include "meadow.h"
#include "pasture.h"
#include <iostream>
#include <string>
using namespace mg6;
static int checks = 0;
static void pass(const std::string &name) { std::cout << "ok " << ++checks << " " << name << std::endl; }
static void vote(DNA &g, int r, int bias, int pos = 0) { g.w[352 + 16 * r + pos] = bias; }
static void marker(DNA &g, int r, int bias, int pos = 0) { g.w[192 + 8 * r + pos] = bias; }
static Tissue make(int n, const DNA &d) {
    Tissue b{};
    conceive(b);
    if (n == 0)
        return b;
    b.ready = 1;
    b.live = (Bits(1) << n) - 1;
    b.size = n;
    for (int i = 1; i <= n; i++) {
        at(b, i).skin = Byte(127 * i);
        express(at(b, i), d);
    }
    return b;
}
static Frame step(Tissue &b, const DNA &g, int x, int mode = 0, U die = 100) {
    Frame e{};
    if (!start(b, b.age, e.a)) {
        flatten(b, g, mode, e.a);
        choose(b, g, {x, die}, mode, e.a);
    }
    return e;
}
static void check(const Tissue &b) {
    int n = 0, m = 0;
    for (int i = 0; i < CAP; i++) {
        Cell blank{};
        const Cell &p = b.pool[i];
        if (!(b.live & (Bits(1) << i)))
            assert(!std::memcmp(&p, &blank, sizeof(p)));
        else
            ++n;
        for (auto &r : p.syn) {
            if (r.source) {
                assert(r.source <= 32 && r.source != i + 1 && (b.live & (Bits(1) << (r.source - 1))));
                assert(r.strength >= 1 && r.strength <= 32);
                m++;
            } else {
                Edge none{};
                assert(!std::memcmp(&r, &none, sizeof(r)));
            }
        }
    }
    assert(n == b.size && m == b.axons && (b.live & (Bits(1) << (b.last - 1))));
}
static void fire(Cell &a, int t, int signal) {
    a.stamp = a.origin = t;
    a.signal = signal;
    a.move = 1;
    a.burst = 72;
    a.pulse = 9;
}
static void link(Tissue &b, int source, int target, int pin, int fav = 1) {
    Edge &l = at(b, target).syn[pin - 1];
    assert(!l.source);
    l.source = source;
    l.lock = emission(b, source, 0);
    l.strength = 24;
    l.q[fav] = 98;
    b.axons++;
}
static void development() {
    DNA g{};
    vote(g, DIVIDE, 32, 1);
    auto b = make(0, g);
    assert(sizeof(Tissue) == 3040 && sizeof(DNA) == 512 && sizeof(Cell) == 94);
    Tissue zero{};
    assert(!memcmp(b.pool, zero.pool, sizeof b.pool) && b.live == 1 && b.size == 1 && !b.axons);
    Byte cold[3040]{};
    audit::Animal oracle;
    oracle.dump(cold);
    assert(!memcmp(cold, &b, sizeof b));
    pass("one unexpressed zygote, no DNA-derived memory or edges");
    g.w[0] = 18;
    g.w[17] = -16;
    marker(g, 0, 21, 1);
    marker(g, 1, -26, 1);
    marker(g, 2, 28, 1);
    marker(g, 3, -22, 1);
    marker(g, 4, 16, 1);
    marker(g, 12, -16, 1);
    for (int i = 0; i < 36; i++) {
        auto e = step(b, g, i);
        assert(e.a[BABY] == (i > 0 && i < 32 ? i + 1 : 0));
        if (i > 0 && i < 32) {
            assert(e.a[EMBRYO] == (i <= 8 ? 480 : 0) && e.a[CHARGE] == (i <= 8 ? 0 : 480));
            if (i == 1) {
                auto &a = at(b, 1);
                auto &z = at(b, 2);
                assert(a.gene[0] < 0 && z.gene[0] > 0 && a.gene[1] > 0 && z.gene[1] < 0);
                assert(a.input < z.input && a.hold > z.hold && a.motor < z.motor && a.gate > z.gate);
                assert(a.ligand != z.ligand && a.receptor != z.receptor && e.a[WOKE]);
            }
        }
        assert(!b.axons);
        check(b);
    }
    assert(!b.yolk && b.size == 32);
    pass("asymmetric expression changes all four continuous gains and both chemical tags");
    pass("no inherited edge, one common pool, 8 subsidies then full construction cost");
    Tissue one = make(0, g);
    for (int t = 0; t < 500; t++)
        step(one, g, t % 256, STOP_SPLIT);
    assert(one.size == 1 && !one.axons);
    pass("mandatory single-cell control remains single throughout");
    Tissue low = make(0, g);
    for (int t = 0; t < 26; t++)
        step(low, g, t, NODIFF);
    assert(low.size == 26);
    for (int i = 1; i <= 26; i++) {
        assert(phenotype(at(low, i)) == phenotype(at(low, 1)));
        for (int u : at(low, i).gene)
            assert(u == 0);
    }
    pass("nodiff still grows with identical basal expression");
    auto e = step(b, g, 255, FLATTEN);
    assert(e.a[MUTED] && e.a[CLAMPED]);
    for (int i = 2; i <= 32; i++) {
        auto &a = at(b, 1);
        auto &y = at(b, i);
        assert(!memcmp(a.gene, y.gene, 12));
    }
    pass("same-history equalization collapses regulatory and effector variance");
    auto a = make(0, g);
    a.age = 128;
    step(a, g, 42);
    e = step(a, g, 84);
    assert(!e.a[EMBRYO] && !a.yolk && e.a[CHARGE] == 480);
    pass("unused yolk expires before age 129");
    auto h = make(1, g);
    h.age = 22;
    h.yolk = 0;
    DNA stimulate = g;
    stimulate.w[96 + 8] = 22;
    at(h, 1).pulse = 48;
    auto m = step(h, stimulate, 127);
    assert(m.a[REGULATED] == 1 && at(h, 1).gene[0] == 1);
    pass("slow intracellular change follows a local pulse");
    // Same tactile distance and different sensitivity select different effectors.
    auto q = make(2, g);
    at(q, 1).skin = at(q, 2).skin = 91;
    at(q, 1).gene[0] = -20;
    at(q, 2).gene[0] = 20;
    for (int i : {1, 2})
        express(at(q, i), g);
    assert(step(q, g, 91).a[ACTIVE] == 2);
    auto h0 = make(2, g);
    at(h0, 1).skin = at(h0, 2).skin = 91;
    at(h0, 1).gene[0] = 20;
    at(h0, 2).gene[0] = -20;
    for (int i : {1, 2})
        express(at(h0, i), g);
    assert(step(h0, g, 91).a[ACTIVE] == 1);
    pass("same stimulus, competition changes sign under phenotype exchange");
    auto s = make(2, g);
    s.age = 140;
    s.yolk = 0;
    s.last = 2;
    vote(g, RETIRE, 30);
    e = step(s, g, 55);
    assert(e.a[RECYCLE] == 1 && e.a[BABY] == 1 && e.a[CHARGE] == 480 && at(s, 1).skin == 55);
    pass("same-tick reuse is a paid birth");
}
static DNA linkage() {
    DNA g{};
    marker(g, 3, 32);
    vote(g, DOCK, 30);
    vote(g, NOISE, -48);
    vote(g, SEEK, -18);
    return g;
}
static void chemistry() {
    auto d = linkage();
    marker(d, 4, 32, 1);
    for (int j = 0; j < 8; j++) {
        marker(d, 4 + j, 32, 1);
        marker(d, 12 + j, 32, 2);
    }
    auto b = make(2, d);
    b.age = 31;
    at(b, 1).gene[0] = 15;
    express(at(b, 1), d);
    at(b, 2).gene[1] = 15;
    express(at(b, 2), d);
    fire(at(b, 1), 31, 0);
    vote(d, DOCK, -8);
    auto disabled = b, scrambled = b, blocked = b;
    auto a = step(b, d, 254);
    assert(a.a[HOOK] == 1 && a.a[AFFINITY] == 8 && a.a[BINDCOST] == 60 && b.yolk == 3840);
    assert(at(b, 2).syn[0].source == 1);
    at(disabled, 2).gene[1] = -15;
    express(at(disabled, 2), d);
    assert(!step(disabled, d, 254).a[HOOK]);
    assert(!step(blocked, d, 254, FREEZE).a[HOOK]);
    assert(!step(scrambled, d, 254, SCRAMBLE).a[HOOK]);
    pass("GRN ligand-receptor compatibility creates a paid non-parental edge");
    auto mirror = b, clipped = b;
    vote(d, DOCK, 32);
    a = step(b, d, 254, SCRAMBLE);
    auto m = step(mirror, d, 254, FREEZE);
    auto x = step(clipped, d, 254, FREEZE | SCRAMBLE);
    assert(a.a[HOOK] == 2 && b.axons == 2 && a.a[BINDCOST] == 60);
    assert(m.a[CONTACT] == 1 && !m.a[HOOK] && !x.a[CONTACT] && !x.a[HOOK]);
    assert(m.a[CASH] - m.a[THEN] == 105);
    pass("old recognition vs wrong tag with and without a paid replacement");
    auto g = linkage();
    auto n = make(4, g);
    n.age = 15;
    n.last = 4;
    link(n, 1, 2, 1);
    link(n, 2, 3, 1);
    link(n, 4, 2, 2);
    link(n, 1, 4, 1);
    link(n, 2, 4, 2);
    check(n);
    auto original = n;
    Frame f{};
    erase(n, 2, f.a);
    check(n);
    assert(n.axons == 1 && f.a[DROPPED] == 4 && n.size == 3);
    auto first = step(n, g, 127);
    assert(first.a[CASH] - first.a[THEN] == 109);
    pass("multi-in/out, no dangling references, fees cease on next tick");
    n = original;
    at(n, 2).syn[0].idle = 21;
    vote(g, SHEAR, 30);
    n.cursor = 1;
    auto no = n;
    auto p = step(n, g, 254);
    assert(p.a[TRIMMED] == 1 && p.a[EDGES0] == 5 && n.axons == 4);
    auto hold = step(no, g, 254, NO_TRIM);
    assert(!hold.a[TRIMMED] && no.axons == 5);
    assert(step(n, g, 254).a[THEN] + 0 == int(hold.a[CASH]) - 2 * (96 + 16) - 5 - 4 - hold.a[DRIVE]);
    pass("paid active pruning distinct from cell death and NO_TRIM");
}

static void long_time() {
    // Physically the same receiving circuit in both histories. Deliberately
    // prepared weights test reachability, not performance of evolved DNA.
    DNA d = linkage();
    marker(d, 0, -32, 1);
    marker(d, 1, -32);
    marker(d, 1, 32, 1);
    vote(d, SHEAR, -48);
    vote(d, TRANSMIT, -48);
    vote(d, DOCK, -48);
    auto b = make(4, d);
    b.age = 9;
    b.cursor = 1;
    auto &latch = at(b, 2);
    latch.gene[0] = 32;
    express(latch, d);
    assert(latch.input == 0 && lifetime(latch) > 24 && latch.gate == 32);
    at(b, 1).skin = 4;
    at(b, 3).skin = 40;
    at(b, 4).skin = 250;
    fire(at(b, 1), 9, 0x03);
    link(b, 1, 2, 1);
    fire(at(b, 1), 9, 0xfc);
    link(b, 1, 2, 2);
    latch.signal = 0x03;
    link(b, 2, 4, 1, 1);
    latch.signal = 0xfc;
    link(b, 2, 4, 2, 5);
    latch.signal = 0;
    for (int input = 0; input < 2; input++) {
        auto r = b;
        int key = input ? 0xfc : 0x03;
        at(r, 1).signal = key;
        auto denied = r;
        assert(!step(denied, d, 40, SILENT).a[BACKGROUND]);
        for (int beat = 0; beat < 25; beat++) {
            auto f = step(r, d, 40);
            if (!beat)
                assert(f.a[BACKGROUND] == 2 && f.a[RELAY_SRC] == 1);
            assert(f.a[ACTIVE] == 3 && f.a[ACT]);
            experience(r, {SHIFT, 0, 40}, 0, f.a);
            assert(at(r, 2).stamp == 10 && at(r, 2).signal == key);
        }
        // After the distractor train, an additional unsuccessful contact
        // lets the transient presynaptic activity expire.
        Frame wait = step(r, d, 40);
        experience(r, {STALL, 0, 40}, 0, wait.a);
        Tissue cut = r, aged = r, disabled = r;
        auto got = step(r, d, 250);
        auto quiet = step(cut, d, 250, SILENT);
        auto limited = step(aged, d, 250, SHORT8);
        auto tick = step(disabled, d, 250, NO_PLAN);
        assert(got.a[SPINE] == input + 1 && got.a[ORIGIN] == 2 && got.a[SOURCE_GAP] > 20);
        assert(got.a[ACT] == (input ? 6 : 2) && tick.a[ACT] == got.a[ACT]);
        assert(!limited.a[SPINE] && !quiet.a[SPINE]);
        assert(limited.a[ACT] == quiet.a[ACT]);
        static int mute = 0;
        if (!input)
            mute = quiet.a[ACT];
        else
            assert(quiet.a[ACT] == mute);
        // Another specific source can release or rewrite an already held bit.
        fire(at(r, 1), r.age, input ? 0x03 : 0xfc);
        r.cursor = 1;
        auto advance = step(r, d, 40);
        assert(advance.a[BACKGROUND] == 2 && at(r, 2).signal != key);
    }
    pass("off-surface postsynaptic write, retention through 25 movements and a distractor");
    pass("same lock, opposite histories, opposite decisions. SHORT8 and SILENT coincide");
    pass("new synaptic signal rewrites the protected trace before decay");
}
static void accounting() {
    auto g = linkage();
    vote(g, ECHO, 32);
    auto b = make(3, g);
    b.age = 22;
    fire(at(b, 1), b.age, 125);
    fire(at(b, 2), b.age - 1, 81);
    at(b, 1).burst = 110;
    link(b, 1, 3, 1, 2);
    link(b, 2, 3, 2, 4);
    at(b, 3).syn[0].q[2] = 4;
    at(b, 3).syn[1].q[4] = 120;
    auto unpaid = b, bill = b, muted = b;
    int x = at(b, 3).skin;
    auto f = step(b, g, x);
    auto m = step(unpaid, g, x, NO_PLAN);
    auto n = step(bill, g, x, BILL_ONLY);
    auto quiet = step(muted, g, x, SILENT);
    assert(f.a[VIRTUAL] == 2 && f.a[BURDEN] == 8 && f.a[ACT] == 5 && m.a[ACT] == 3);
    assert(n.a[ACT] == m.a[ACT] && n.a[BURDEN] == 8 && !m.a[BURDEN] && quiet.a[BURDEN] == 0);
    assert(m.a[ACT] == f.a[BEFORE] + 1);
    assert(b.energy + 8 == unpaid.energy && bill.energy == b.energy);
    pass("paid real fan-in relaxation changes the motor action, bill-only and no-tick controls");
    auto old = at(b, 3);
    experience(b, {EMPTY, 0, 77}, 0, f.a);
    assert(!f.a[INTEGER] && f.a[OUT] == EMPTY && f.a[NET] == 0);
    assert(!memcmp(old.syn, at(b, 3).syn, sizeof old.syn));
    assert(!memcmp(old.q, at(b, 3).q, 12));
    pass("valid but depleted plate never overwrites values, penalties or edge responses");
    g = linkage();
    vote(g, BACK, 3);
    vote(g, LEARN, -24);
    auto c = make(2, g);
    c.age = 3;
    fire(at(c, 1), c.age, 5);
    link(c, 1, 2, 1);
    f = step(c, g, 254);
    experience(c, {HARM, -4320, 99}, 0, f.a);
    assert(f.a[SPREAD] == -7 && f.a[GUIDE] == 3 && f.a[AFTER] == 4);
    pass("weak backflow rounds up to minimum gain one even at 4 times 3");
    auto q = make(1, g);
    q.age = 1;
    auto q0 = q;
    auto p = step(q, g, 127), p0 = step(q0, g, 127);
    assert(!memcmp(&q, &q0, sizeof q) && !memcmp(&p, &p0, sizeof p));
    experience(q, {MEAL, 1200, -1}, 0, p.a);
    experience(q0, {HARM, -500, 127}, 0, p0.a);
    assert(p.a[ACT] == p0.a[ACT] && q.energy != q0.energy);
    pass("future reversal is inaccessible at action time");
}
static void boundaries() {
    // The body after all preceding operations must have -1, 0 or +1 left at
    // the target debit. Only the +1 branch may cross that debit.
    for (int d = -1; d <= 1; d++) {
        auto g = linkage();
        auto c = make(2, g);
        link(c, 1, 2, 1);
        c.energy = 105 + d;
        Frame out{};
        assert(bool(start(c, 0, out.a)) == (d <= 0));
        assert(c.energy == d);
        assert(out.a[DIED] == (d <= 0 ? 1 : 0));
        c = make(1, g);
        c.yolk = 0;
        vote(g, DIVIDE, 20, 1);
        c.energy = 100 + 480 + d;
        auto e = step(c, g, 0);
        assert(e.a[DIED] == (d <= 0 ? 2 : 4) && e.a[BABY] == (d > 0 ? 2 : 0));
        assert(c.energy + e.a[DRIVE] == d);
        c = make(2, g);
        c.age = 4;
        fire(at(c, 1), c.age, 55);
        c.energy = 104 + 60 + d;
        e = step(c, g, 254);
        assert(e.a[DIED] == (d <= 0 ? 2 : 4) && e.a[BINDCOST] == 60 && c.axons == (d > 0));
        assert(c.energy + e.a[DRIVE] == d);
        c = make(2, g);
        c.age = 4;
        fire(at(c, 1), c.age, 55);
        link(c, 1, 2, 1);
        vote(g, ECHO, 28);
        c.energy = 105 + 8 + d;
        e = step(c, g, 254);
        assert(e.a[DIED] == (d <= 0 ? 3 : 4) && e.a[READS] == 1 && c.energy + e.a[DRIVE] == d);
        for (int act : {0, 4}) {
            c = make(1, g);
            at(c, 1).q[act] = 100;
            c.energy = 100 + (act ? 192 : 48) + d;
            e = step(c, g, 127);
            assert(c.energy == d && e.a[DIED] == (d <= 0 ? 4 : 0));
            assert(e.a[ACT] == (d > 0 ? act + 1 : 0));
        }
        c = make(1, g);
        at(c, 1).q[2] = 110;
        c.energy = 100 + 192 + 4320 + d;
        e = step(c, g, 127);
        assert(e.a[ACT] == 3);
        experience(c, {HARM, -4320, 127}, 0, e.a);
        assert(c.energy == d && e.a[DIED] == (d <= 0 ? 5 : 0));
        if (d <= 0) {
            auto before = c;
            Frame idle{};
            World w{};
            Meadow map{};
            advance(c, map, g, w, 22, 1, 10, 0, idle.a);
            settle(c, map, 0, 0, 0, 10, 0, 22, idle.a);
            assert(!memcmp(&before, &c, sizeof c) && !idle.a[TIME] && !idle.a[ACT]);
        }
    }
    for (auto s : {"basal+cell+edge rent", "division", "synaptogenesis", "virtual network tick", "wait",
                   "movement", "physical injury"})
        pass(std::string("energy -1 / 0 / +1 on ") + s);
    pass("no contact, state advance or revival after death");
}

static void maps() {
    int pairs = 0;
    for (U i = 0; i < 1024; i++) {
        World w{700100000u + i, 2, 12 + (i % 13), 12, 3, i % 4, i % 4, 0};
        U key = seed(w.id);
        for (int j = 0; j < 3; j++) {
            Meadow left{}, right{};
            left.open(w, key, j * 12);
            int place = left.longroom;
            left.bits &= ~(1 << place);
            left.node = place * 8;
            right = left;
            right.node++;
            right.bits |= 1 << place;
            assert(left.skin(key) != right.skin(key));
            int count = 0;
            for (int k = 1; k <= 5; k++) {
                auto a = left, b = right;
                Frame fa{}, fb{};
                a.act(w, key, k, fa.a);
                b.act(w, key, k, fb.a);
                if (!a.remaining)
                    continue;
                assert(b.remaining == a.remaining && a.remaining == int(w.rooms));
                int moves = 0;
                do {
                    assert(a.skin(key) == b.skin(key));
                    Frame qa{}, qb{};
                    int move = 1 + int((moves + i) % 5);
                    a.act(w, key, move, qa.a);
                    b.act(w, key, move, qb.a);
                    assert(!memcmp(&qa, &qb, sizeof qa));
                    ++moves;
                } while (a.remaining);
                assert(a.skin(key) == b.skin(key) && moves == int(w.rooms));
                int answer[2]{};
                for (int side = 0; side < 2; side++)
                    for (int v = 0; v <= 5; v++) {
                        auto t = side ? b : a;
                        Frame f{};
                        t.act(w, key, v, f.a);
                        if (f.a[LOT]) {
                            assert(v > 0 && !answer[side]);
                            answer[side] = v;
                        }
                    }
                assert(answer[0] && answer[1] && answer[0] != answer[1]);
                ++pairs;
                ++count;
            }
            assert(count == 2);
        }
    }
    std::cout << "matched long corridors " << pairs << std::endl;
    pass("12 to 24 independent intervening contacts, identical surfaces and opposite optimal actions");
    World w{700200000u, 0, 12, 11, 3, 0, 1, 0};
    U key = seed(w.id);
    Meadow hall{};
    hall.open(w, key, 0);
    for (int n = 1; n <= 6; n++) {
        auto m = hall;
        DNA d{};
        auto b = make(1, d);
        Frame e{};
        start(b, 0, e.a);
        e.a[ACT] = 2;
        m.act(w, key, 1, e.a);
        auto z = b;
        Frame alt = e;
        settle(b, m, 0, 1, n, 0, 0, key, e.a);
        settle(z, m, 1, 1, 1, 0, 0, key, alt.a);
        assert(e.a[NET] * n == 144 * 240 && alt.a[OUT] == EMPTY && alt.a[NET] == 0);
    }
    pass("first physical arrival exhausts plates and all tie arities preserve calories");
}
int main() {
    development();
    chemistry();
    long_time();
    accounting();
    boundaries();
    maps();
    std::cout << "PASS " << checks << std::endl;
}
