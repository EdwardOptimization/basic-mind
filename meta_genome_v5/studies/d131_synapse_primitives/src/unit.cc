#include "meadow.h"
#include "clockwork.h"
#include "pasture.h"
#include <iostream>
#include <cassert>
#include <cstring>
#include <string>
using namespace mg5;
static int passes = 0;
void pass(const char *name) {
    ++passes;
    std::cout << "ok " << name << std::endl;
}
void set(DNA &g, int head, int strength, int feature = 0) { g.w[64 + head * 20 + feature] = strength; }
Tissue egg(bool dry = false) {
    Tissue b{};
    conceive(b, dry);
    return b;
}
Frame contact(Tissue &b, const DNA &g, int x, U coin = 100, int flags = 0) {
    assert(b.energy > 0);
    Frame f{};
    if (!start(b, b.age, f.a))
        choose(b, g, {x, coin}, flags, f.a);
    return f;
}
void inspect(const Tissue &b) {
    Bits mask = 0;
    int count = 0, bonds = 0;
    for (int t = 0; t < 256; t++) {
        for (int k = b.root[t]; k; k = b.pool[k - 1].peer) {
            assert(1 <= k && k <= CAP);
            Bits bit = Bits(1) << (k - 1);
            assert((b.live & bit) && !(mask & bit) && b.pool[k - 1].skin == t);
            mask |= bit;
            count++;
        }
    }
    assert(count == b.size && mask == b.live);
    for (int k = 0; k < CAP; k++) {
        const auto &c = b.pool[k];
        Cell zero{};
        if (!(b.live & (Bits(1) << k)))
            assert(!memcmp(&c, &zero, sizeof zero));
        for (auto &e : c.syn) {
            if (e.source) {
                assert(e.source <= CAP && e.source != k + 1 && (b.live & (Bits(1) << (e.source - 1))));
                assert(e.strength > 0 && e.strength <= 32);
                ++bonds;
            } else {
                Edge emp{};
                assert(!memcmp(&e, &emp, sizeof emp));
            }
        }
    }
    assert(bonds == b.axons);
}
void genesis() {
    DNA g{};
    set(g, FORK, 16, 1);
    auto b = egg();
    assert(sizeof(b) == 2528 && sizeof(g) == 384 && b.size == 1 && b.live == 1 && b.energy == 288000 &&
           b.yolk == 3840);
    assert(!b.ready && !b.axons);
    Tissue blank{};
    assert(!memcmp(&b.root, &blank.root, 256 + 32 * 70));
    audit::Animal a;
    Byte image[2528]{};
    a.dump(image);
    assert(!memcmp(&b, image, 2528));
    pass("one zygote, zero graph, byte identical cold start");
    for (int i = 0; i < CAP + 3; i++) {
        auto f = contact(b, g, i);
        assert(f.a[BABY] == (i == 0 || i >= CAP ? 0 : i + 1));
        if (i && i < CAP) {
            assert(f.a[EMBRYO] == (i <= 8 ? 480 : 0) && f.a[CHARGE] == (i <= 8 ? 0 : 480));
            assert(b.pool[i].asym && b.pool[i].asym == -b.pool[i - 1].asym);
        }
        assert(!b.axons && !f.a[HOOK]);
        inspect(b);
    }
    assert(!b.yolk && b.root[0] == 1 && b.size == 32);
    pass("32 common slots, no inherited wire, zero texture, signed asymmetry");
    pass("all eight yolk subsidies are finite and cell-only");
    b.cursor = 0;
    DNA cut = g;
    set(cut, CUT, 48);
    auto f = contact(b, cut, 177);
    assert(f.a[RECYCLE] == 1 && f.a[BABY] == 1 && f.a[CHARGE] == 480 && b.root[177] == 1 && !b.root[0]);
    inspect(b);
    pass("full pool reuse charged as a new synthesis");
    auto c = egg();
    contact(c, g, 1);
    c.age = 128;
    auto q = contact(c, g, 2);
    assert(q.a[CHARGE] == 480 && !q.a[EMBRYO] && !c.yolk);
    pass("unused yolk expires before tick 129");
    auto one = egg();
    for (int i = 0; i < 300; i++)
        contact(one, g, i % 256, i + 1, STOP_SPLIT);
    assert(one.size == 1 && !one.axons);
    inspect(one);
    pass("unicell blocks every mitosis");
    auto same = egg();
    contact(same, g, 2);
    same.pool[0].strain = 30;
    set(g, FORK, 24);
    f = contact(same, g, 2);
    assert(f.a[MOTHER] == -1 && f.a[BABY] == 2 && same.pool[1].peer == 1);
    set(g, REVIVE, 30);
    same.pool[1].strain = 30;
    f = contact(same, g, 2);
    assert(f.a[WOKE] == 1 && same.root[2] == 1 && same.pool[0].peer == 2);
    inspect(same);
    pass("same surface sisters have no synaptic shortcuts");
}
Tissue pairseed() {
    auto b = egg();
    DNA g{};
    set(g, FORK, 40, 1);
    contact(b, g, 0);
    contact(b, g, 1);
    b.trace = 1;
    b.sent = b.age;
    b.move = 3;
    b.pool[0].ligand = 0x39;
    b.pool[1].receptor = 0x39;
    return b;
}
void chemistry() {
    DNA g{};
    auto b = pairseed(), weak = b, old = b, block = b, mute = b, flat = b, twist = b;
    weak.pool[1].receptor = 0xc6;
    flat = weak;
    auto f = contact(b, g, 1);
    assert(f.a[HOOK] == 1 && b.axons == 1 && f.a[AFFINITY] == 8 && f.a[SPINE] == 1);
    assert(f.a[BINDCOST] == 60 && f.a[CASH] - b.energy == 96 + 8 + 60 + f.a[DRIVE] && b.yolk == 3360);
    assert(b.pool[1].syn[0].source == 1 && b.pool[1].syn[0].lock == 0x39);
    inspect(b);
    auto l = contact(weak, g, 1);
    assert(l.a[AFFINITY] == 0 && !weak.axons);
    pass("Hamming affinity controls acceptance at fixed coactivation");
    set(g, BIND, 32);
    old.age += 8;
    contact(old, g, 1);
    assert(!old.axons);
    pass("eligibility expires without proximity");
    auto p = contact(b, g, 1);
    assert(!p.a[HOOK] && p.a[POTENT] > 0 && p.a[COUNT0] == 2 && p.a[EDGES0] == 1 &&
           p.a[CASH] - p.a[THEN] == 105);
    assert(!p.a[BINDCOST]);
    pass("pay synapse birth once, rent next tick, coactivation strengthens");
    contact(block, g, 1, 88, NO_EDGE);
    assert(!block.axons && block.size == 2);
    contact(flat, g, 1, 88, FLAT);
    assert(flat.axons);
    auto m = contact(mute, g, 1, 88, SILENT);
    assert(m.a[HOOK] && !m.a[SPINE] && mute.axons && m.a[BINDCOST] == 60);
    pass("hard no-edge, constant chemistry and acute silence are distinct");
    twist.pool[1].ligand = 0xc6;
    auto shuffled = contact(twist, g, 1, 88, SCRAMBLE);
    assert(shuffled.a[DONOR] == 2 && shuffled.a[TRUE_TAG] == 0x39 && shuffled.a[TAG] == 0xc6);
    assert(twist.pool[0].ligand == 0x39 && twist.pool[1].ligand == 0xc6);
    pass("cyclic ligand substitution preserves stored cells");
    b.pool[1].syn[0].idle = 2;
    b.cursor = 1;
    DNA prune = g;
    set(prune, SHEAR, 48);
    auto prevent = b;
    auto v = contact(prevent, prune, 0, 88, NO_TRIM);
    assert(v.a[WEAK] > 0 && !v.a[TRIMMED] && prevent.axons);
    int cost = b.energy;
    auto o = contact(b, prune, 0);
    assert(o.a[TRIMMED] == 1 && o.a[WEAK] > 0 && !b.axons && !o.a[RECYCLE] && cost - o.a[THEN] == 105);
    inspect(b);
    auto oldtax = contact(b, prune, 0);
    assert(oldtax.a[CASH] - oldtax.a[THEN] == 104);
    pass("active pruning after weakening, release next tick, isolated cut");
    auto many = pairseed();
    set(g, FORK, 24, 1);
    contact(many, g, 1);
    many.trace = 2;
    many.sent = many.age;
    contact(many, g, 2);
    many.trace = 1;
    many.sent = many.age;
    contact(many, g, 2);
    many.trace = 1;
    many.sent = many.age;
    contact(many, g, 3);
    inspect(many);
    assert(many.axons == 4 && many.pool[2].syn[1].source == 1 && many.pool[3].syn[0].source == 1);
    pass("multi-afferent and divergent graph with a non-parent connection");
    many.trace = 0;
    many.age += 6;
    many.cursor = 1;
    set(g, CUT, 50);
    auto q = contact(many, g, 3, 123, NO_TRIM);
    assert(q.a[RECYCLE] == 2 && q.a[DROPPED] == 2 && !q.a[TRIMMED] && many.axons == 2);
    inspect(many);
    q = contact(many, g, 4);
    assert(q.a[BABY] == 2);
    assert(!many.pool[1].syn[0].source);
    inspect(many);
    pass("retirement clears incoming and outgoing edges, including under noedgeprune");
    auto dead = pairseed();
    contact(dead, g, 1);
    auto &ed = dead.pool[1].syn[0];
    ed.q[1] = 100;
    int qty = ed.strength;
    Frame e{};
    e.a[ACT] = 2;
    e.a[AFTER] = 12;
    e.a[AIM] = 25;
    e.a[SPINE] = 1;
    experience(dead, {STALL, 0, 1}, 0, e.a);
    assert(ed.q[1] < 100 && qty > ed.strength && e.a[WEAK] > 0);
    pass("negative surprise reduces synaptic strength");
}

void memory() {
    DNA g{};
    set(g, FORK, 48, 1);
    set(g, BIND, 48);
    set(g, MODULATE, 40);
    set(g, ALPHA, 24);
    set(g, RELAY, 32);
    set(g, JITTER, -24);
    set(g, SHEAR, -60);
    set(g, SEEK, 4);
    auto b = egg();
    auto travel = [&](Tissue &q, int x, int to, int phase) {
        for (int retry = 0; retry < 8; retry++) {
            auto f = contact(q, g, x, 500 + phase * 10 + retry);
            if (f.a[ACT] > 1) {
                experience(q, {SHIFT, 0, to}, 0, f.a);
                return;
            }
            experience(q, {STALL, 0, x}, 0, f.a);
        }
        assert(false);
    };
    for (int trial = 0; trial < 32; trial++) {
        int cue = trial & 1;
        travel(b, cue, 15, trial);
        travel(b, 15, 100, trial);
        bool got = false;
        for (int j = 0; j < 8; j++) {
            auto f = contact(b, g, 100, U(812 + trial + j));
            got = f.a[ACT] == (cue ? 4 : 3);
            experience(b, {got ? MEAL : STALL, got ? 24000 : 0, got ? -1 : 100}, 0, f.a);
            if (got)
                break;
        }
        assert(got);
        inspect(b);
    }
    int chosen[2], muted[2];
    for (int cue = 0; cue < 2; cue++) {
        auto q = b;
        travel(q, cue, 15, 1);
        travel(q, 15, 100, 1);
        auto m = q;
        auto f = contact(q, g, 100, 919);
        auto s = contact(m, g, 100, 919, SILENT);
        chosen[cue] = f.a[ACT];
        muted[cue] = s.a[ACT];
        assert(f.a[HEIGHT] == 2 && f.a[SPINE] && chosen[cue] == (cue ? 4 : 3));
        assert(!s.a[SPINE] && !s.a[MESSAGE] && !s.a[DENDRITE]);
    }
    assert(chosen[0] != chosen[1] && muted[0] == muted[1]);
    pass("learn opposite actions on identical skin through two synapses across a common relay");
    pass("muting removes context separation with the same learned pool and coin");
    auto w = pairseed();
    w.pool[0].pulse = 17;
    auto z = contact(w, g, 1, 23, NO_RELAY);
    assert(z.a[SPINE] && !z.a[CASCADE]);
    experience(w, {SHIFT, 0, 5}, NO_RELAY, z.a);
    assert(!w.pool[1].hops && !w.pool[1].carry);
    pass("no-relay keeps direct binding but removes the second-hop carrier");
    auto r = pairseed();
    auto frame = contact(r, g, 1, 32);
    auto &e = frame.a;
    e[GUIDE] = 16;
    e[AFTER] = 1;
    experience(r, {MEAL, 24000, -1}, 0, e);
    assert(e[SPREAD] == 7 && r.pool[0].q[3] == 7);
    r = pairseed();
    frame = contact(r, g, 1, 32);
    e[GUIDE] = 16;
    e[AFTER] = 3;
    experience(r, {MEAL, 24000, -1}, 0, e);
    assert(e[SPREAD] == 7 && r.pool[0].q[3] == 7);
    pass("credit rounds at the half step with minimum one");
    auto p = pairseed();
    p.trace = 0;
    auto &c = p.pool[0];
    c.q[3] = 90;
    c.q[2] = 7;
    c.tried = 63;
    set(g, PLAN, 32);
    set(g, FORK, -24);
    p.pool[1].yield = 100;
    auto plain = p;
    auto u = contact(plain, g, 0);
    assert(!u.a[READS] && u.a[BEFORE] == u.a[BET] && u.a[BET] == 3);
    c.to[2] = 1;
    c.conf[2] = 5;
    plain = p;
    u = contact(p, g, 0);
    auto off = contact(plain, g, 0, 100, NO_PLAN);
    assert(u.a[READS] == 1 && u.a[BURDEN] == 8 && u.a[BEFORE] == 3 && u.a[BET] == 2);
    assert(off.a[ACT] == 4 && !off.a[READS] && off.a[BET] == 3);
    pass("paid preview only on a confident learned successor changes a decision");
    auto exposed = pairseed();
    auto f = contact(exposed, g, 1);
    auto before = exposed;
    experience(exposed, {EMPTY, 0, 100}, 0, f.a);
    assert(!f.a[INTEGER] && !f.a[TARGET] && !f.a[TRACEBACK] && !f.a[SYNDELTA]);
    assert(before.energy == exposed.energy && !memcmp(&before.pool, &exposed.pool, sizeof exposed.pool));
    pass("empty plate censors target, danger, edge and upstream writes");
}
void mortality() {
    DNA g{};
    set(g, FORK, 32, 1);
    set(g, BIND, 40);
    set(g, PLAN, 16);
    for (int eps = -1; eps <= 1; eps++) {
        auto z = pairseed();
        z.energy = 104 + eps;
        Frame r{};
        start(z, z.age, r.a);
        assert(z.energy == eps && r.a[DIED] == (eps <= 0 ? 1 : 0));
        z = egg(true);
        contact(z, g, 1);
        z.energy = 100 + 480 + eps;
        r = contact(z, g, 2);
        assert(r.a[CHARGE] == 480 && r.a[DIED] == (eps <= 0 ? 2 : 4) && z.size == (eps <= 0 ? 1 : 2));
        z = pairseed();
        z.energy = 104 + 60 + eps;
        r = contact(z, g, 1);
        assert(r.a[BINDCOST] == 60 && r.a[DIED] == (eps <= 0 ? 2 : 4) && z.axons == (eps <= 0 ? 0 : 1));
        z = pairseed();
        z.trace = 0;
        z.pool[1].to[5] = 0;
        z.pool[1].conf[5] = 1;
        z.energy = 104 + 8 + eps;
        r = contact(z, g, 1);
        assert(r.a[READS] == 1 && r.a[DIED] == (eps <= 0 ? 3 : 4) && !r.a[ACT]);
        z = egg();
        z.pool[0].q[2] = 100;
        z.energy = 100 + 192 + eps;
        r = contact(z, g, 3);
        assert(r.a[DIED] == (eps <= 0 ? 4 : 0) && r.a[ACT] == (eps <= 0 ? 0 : 3));
        z = egg();
        r = contact(z, g, 3);
        z.energy = 240 + eps;
        experience(z, {HARM, -240, 3}, 0, r.a);
        assert(r.a[DIED] == (eps <= 0 ? 5 : 0) && z.energy == eps);
        if (eps <= 0) {
            auto post = z;
            World w{};
            Meadow area{};
            Frame f{};
            advance(z, area, g, w, 0, 0, 5, 0, f.a);
            settle(z, area, 0, 0, 0, 5, 0, 0, f.a);
            assert(!memcmp(&post, &z, sizeof z) && !f.a[TIME]);
        }
    }
    pass("basal and rent exact death +/-1");
    pass("cell synthesis exact death +/-1");
    pass("synapse synthesis exact death +/-1");
    pass("thought read exact death +/-1");
    pass("motion exact death +/-1");
    pass("injury exact death +/-1, absorbing corpse");
}
void terrain() {
    int pairs = 0;
    for (U i = 500000000; i < 500000192; i++) {
        U k = seed(i);
        World w{i, 2, 1 + i % 3, 17, 3, i % 4, i % 2, i % 3};
        for (int b = 0; b < 64; b++) {
            Meadow m;
            m.open(w, k, b);
            audit::Pasture h;
            h.reset(w, b);
            assert(m.flag() == h.trace());
            for (int j = 0; j < 12; j++) {
                m.node = j;
                h.site = j;
                assert(m.skin(k) == h.surface(w));
                for (int a = 0; a <= 5; a++) {
                    auto n = m;
                    auto y = h;
                    Frame f{}, r{};
                    n.act(w, k, a, f.a);
                    y.walk(w, a, r.a);
                    assert(!memcmp(&f, &r, sizeof f) && n.node == y.site);
                }
            }
            for (int j = 0; j < 3; j++) {
                auto x = m;
                auto y = m;
                x.node = y.node = 4 * j + 3;
                y.bits ^= 1 << j;
                assert(x.skin(k) == y.skin(k));
                int a0 = 0, a1 = 0;
                for (int a = 1; a <= 5; a++) {
                    auto u = x, v = y;
                    Frame f{}, l{};
                    u.act(w, k, a, f.a);
                    v.act(w, k, a, l.a);
                    if (f.a[LOT]) {
                        assert(!l.a[LOT]);
                        a0++;
                    }
                    if (l.a[LOT]) {
                        assert(!f.a[LOT]);
                        a1++;
                    }
                }
                assert(a0 == 1 && a1 == 1);
                ++pairs;
            }
        }
    }
    assert(pairs == 36864);
    pass("36864 paired hidden-bit flips, identical lock skin, opposite unique solutions");
    pass("independent walks, neutral corridors, poor and rich, injury and no idle food");
    auto u = egg();
    DNA g{};
    auto f = contact(u, g, 1);
    auto v = u;
    auto d = f;
    Meadow field{};
    field.node = -1;
    f.a[LOT] = d.a[LOT] = 1;
    f.a[CLAIM] = d.a[CLAIM] = 24000;
    settle(u, field, 0, 1, 3, 0, 0, 2, f.a);
    settle(v, field, 1, 1, 1, 0, 0, 2, d.a);
    assert(f.a[NET] == 8000 && d.a[LATE] && d.a[OUT] == EMPTY && !d.a[NET] && u.energy - v.energy == 8000);
    pass("first cohort shares once, later contact receives zero");
}
int main() {
    genesis();
    chemistry();
    memory();
    mortality();
    terrain();
    std::cout << "PASS " << passes << std::endl;
}
