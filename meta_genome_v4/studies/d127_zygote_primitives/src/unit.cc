#include "meadow.h"
#include "clockwork.h"
#include "pasture.h"
#include <cassert>
#include <iostream>
#include <cstring>
using namespace mg4;
void set(DNA &g, int head, int strength, int feature = 0) {
    g.w[64 + head * 20 + feature] = strength;
}
void pass(const char *name) {
    std::cout << "ok " << name << "\n";
}
Tissue egg(int dry = 0) {
    Tissue b{};
    conceive(b, dry);
    return b;
}
Frame contact(Tissue &b, const DNA &g, int x, U seed = 100, int flags = 0) {
    Frame f{};
    if (!start(b, b.age, f.a))
        choose(b, g, {x, seed}, flags, f.a);
    return f;
}
void inspect(const Tissue &b) {
    int count = 0;
    Bits seen = 0;
    for (int t = 0; t < 256; t++)
        for (int k = b.root[t]; k; k = b.pool[k - 1].peer) {
            assert(k > 0 && k <= CAP);
            Bits bit = Bits(1) << (k - 1);
            assert((b.live & bit) && !(seen & bit) && b.pool[k - 1].skin == t);
            seen |= bit;
            count++;
        }
    assert(seen == b.live && count == b.size);
    for (int k = 0; k < CAP; k++) {
        auto z = b.pool[k];
        Cell blank{};
        if (!(b.live & (Bits(1) << k)))
            assert(!std::memcmp(&z, &blank, sizeof blank));
        else
            assert(!z.wire || (z.wire != k + 1 && (b.live & (Bits(1) << (z.wire - 1)))));
    }
}
int main() {
    DNA neutral{}, grow{};
    set(grow, FORK, 16);
    set(grow, CONNECT, 16);
    {
        Tissue b = egg();
        assert(b.size == 1 && b.live == 1 && b.last == 1 && b.energy == 43200 && b.yolk == 960 && !b.ready);
        for (auto a : b.root)
            assert(!a);
        auto f = contact(b, grow, 0);
        assert(b.size == 1 && f.a[CHARGE] == 0 && f.a[ACTIVE] == 1 && b.root[0] == 1);
        inspect(b);
        pass("cold egg with valid zero texture");
    }
    {
        auto b = egg();
        for (int i = 0; i < CAP + 2; i++) {
            auto f = contact(b, grow, i);
            assert(i == 0 || i > CAP - 1 ? f.a[BABY] == 0 : f.a[BABY] == i + 1);
            if (i > 0 && i < CAP) {
                assert(f.a[MOTHER] == i && b.pool[i].asym == -b.pool[i - 1].asym && b.pool[i].asym);
                assert(b.pool[i].wire == i);
                assert(f.a[EMBRYO] == (i <= 8 ? 120 : 0) && f.a[CHARGE] == (i <= 8 ? 0 : 120));
                assert(f.a[CASH] - b.energy == BASE + i + f.a[DRIVE] + f.a[CHARGE]);
            }
            inspect(b);
        }
        assert(b.size == CAP && CAP == 44);
        pass("full common arena and all 43 links with asymmetric daughters");
        pass("eight subsidies then one hundred twenty ticks per division");
        b.cursor = 0;
        DNA prune = grow;
        set(prune, CUT, 42);
        int old_energy = b.energy;
        auto q = contact(b, prune, 160);
        assert(q.a[RECYCLE] == 1 && q.a[BABY] == 1 && q.a[CHARGE] == 120 && !b.root[0] && b.root[160] == 1);
        assert(b.pool[1].wire == 0 && b.pool[0].wire == CAP && b.size == CAP);
        assert(old_energy - b.energy == 24 + CAP + 120 + q.a[DRIVE]);
        inspect(b);
        pass("slot reuse unhooks references and pays synthesis");
        b.cursor = 1;
        q = contact(b, prune, 160);
        assert(q.a[RECYCLE] && b.size == CAP - 1 && q.a[COUNT0] == CAP);
        auto n = contact(b, neutral, 160);
        assert(n.a[THEN] == n.a[CASH] - 24 - CAP + 1);
        inspect(b);
        pass("apoptosis stops next rent without a refund");
    }
    {
        auto b = egg();
        for (int i = 0; i < 128; i++)
            contact(b, grow, 2);
        assert(b.yolk == 960);
        auto f = contact(b, grow, 3);
        assert(f.a[CHARGE] == 120 && f.a[EMBRYO] == 0 && b.yolk == 0);
        pass("unused yolk expires before tick 129");
        Tissue c = egg(1);
        contact(c, grow, 5);
        auto u = contact(c, grow, 254);
        assert(u.a[CHARGE] == 120 && c.size == 2);
        pass("dry egg can still divide on private fuel");
    }
    {
        auto b = egg();
        contact(b, grow, 5);
        b.pool[0].strain = 17;
        b.pool[0].q[3] = 91;
        b.pool[0].to[1] = 12;
        b.pool[0].conf[1] = 4;
        auto f = contact(b, grow, 5);
        assert(f.a[MOTHER] == -1 && b.size == 2 && b.root[5] == 2 && b.pool[1].peer == 1 &&
               b.pool[0].q[3] == 91);
        assert(b.pool[1].to[1] == 12 && b.pool[1].conf[1] == 4);
        set(grow, REVIVE, 1);
        auto u = contact(b, grow, 5);
        assert(!u.a[WOKE]);
        b.pool[1].strain = 17;
        u = contact(b, grow, 5);
        assert(u.a[WOKE] == 1 && b.pool[0].q[3] == 91 && b.root[5] == 1 && b.pool[0].peer == 2);
        inspect(b);
        pass("same skin split and gene gated recall preserve memories");
    }
    {
        auto b = egg();
        contact(b, grow, 1);
        contact(b, grow, 2);
        auto &n = b.pool[0];
        n.q[1] = 50;
        n.to[1] = 2;
        n.conf[1] = 0;
        b.pool[1].yield = -96;
        DNA plan{};
        set(plan, PLAN, 32);
        auto unknown = contact(b, plan, 1);
        assert(!unknown.a[READS] && unknown.a[ACT] == 2);
        n.conf[1] = 2;
        auto copy = b;
        auto f = contact(b, plan, 1);
        assert(f.a[READSET] == 2 && f.a[BURDEN] == 2 && f.a[BEFORE] == 1 && f.a[BET] != 1);
        auto f2 = contact(copy, plan, 1, 100, BILL_ONLY);
        assert(f2.a[READS] == 1 && f2.a[ACT] == 2);
        n.to[1] = 8;
        auto empty = contact(b, plan, 1);
        assert(!empty.a[READS] && empty.a[ACT] == 2);
        pass("no unlearned or absent successor veto and charged successful reroute");
        n.to[1] = 2;
        n.conf[1] = 0;
        experience(b, {SHIFT, 0, 2}, 0, empty.a);
        assert(n.to[1] == 2 && n.conf[1] == 1 && b.trace == 1 && b.move == 1);
        pass("neutral self-supervised action successor");
        set(plan, CONNECT, 10);
        set(plan, RETURN, 32);
        auto u = contact(b, plan, 2);
        auto v = b;
        experience(b, {MEAL, 7200, -1}, 0, u.a);
        assert(u.a[TRACEBACK] == 1 && u.a[SPREAD] > 0 && b.pool[0].q[1] > 50);
        u.a[TRACEBACK] = 0;
        experience(v, {MEAL, 7200, -1}, UNWIRE, u.a);
        assert(v.pool[0].q[1] == 50 && !u.a[TRACEBACK]);
        pass("direct edge routes delayed credit and unwiring stops it");
    }
    {
        auto b = egg();
        contact(b, grow, 8);
        contact(b, grow, 20);
        b.pool[0].pulse = 104;
        b.pool[1].wire = 1;
        auto f = contact(b, neutral, 20), u = contact(b, neutral, 20, 100, UNWIRE);
        assert(f.a[MESSAGE] == 104 && !u.a[MESSAGE]);
        set(grow, CUT, 30);
        b.pool[1].strain = 32;
        auto v = contact(b, grow, 37, 100, LONE);
        assert(v.a[ACTIVE] == 2 && !v.a[RECYCLE] && !v.a[BABY] && !v.a[MESSAGE] && !v.a[READS]);
        pass("local input and lone-cell capacity cut");
        Tissue one = egg();
        for (int i = 0; i < 256; i++)
            contact(one, grow, i, 1, STOP_SPLIT);
        assert(one.size == 1 && one.live == 1);
        inspect(one);
        pass("unicell has no hidden auxiliary slots");
    }
    {
        Tissue b = egg();
        auto f = contact(b, neutral, 7);
        int active = f.a[ACT] - 1;
        b.pool[0].q[active] = 83;
        b.pool[0].yield = 70;
        b.pool[0].conf[active] = 2;
        b.pool[0].to[active] = 16;
        auto before = b;
        experience(b, {EMPTY, 0, -1}, 0, f.a);
        assert(!std::memcmp(b.pool, before.pool, sizeof b.pool) && b.energy == before.energy &&
               !f.a[INTEGER]);
        experience(before, {REBOUND, 0, 16}, 0, f.a);
        assert(before.pool[0].q[active] < 83);
        pass("empty plate is censored and not paid or written as failure");
    }
    {
        Tissue b = egg();
        b.energy = 25;
        auto f = contact(b, grow, 0);
        assert(f.a[DIED] == 1 && !f.a[ACT] && !b.energy && b.yolk == 960);
        Frame next{};
        Meadow a{};
        World w{};
        advance(b, a, grow, w, 0, 0, 2, 0, next.a);
        assert(!next.a[TIME] && !b.energy);
        pass("rent death, no yolk escape or resurrection");
        b = egg(1);
        contact(b, grow, 1);
        b.energy = 145;
        f = contact(b, grow, 2);
        assert(!b.energy && b.size == 1 && f.a[DIED] == 2 && !f.a[ACT] && f.a[CHARGE] == 120);
        pass("construction death pays without fabricating a cell");
        b = egg();
        contact(b, grow, 1);
        contact(b, grow, 2);
        b.pool[0].conf[1] = 1;
        b.pool[0].to[1] = 2;
        b.energy = 28;
        set(grow, PLAN, 12);
        f = contact(b, grow, 1);
        assert(f.a[DIED] == 3 && f.a[BURDEN] == 2 && !f.a[ACT] && !b.energy);
        pass("thought charge can be fatal");
        b = egg();
        contact(b, grow, 9);
        b.pool[0].q[3] = 116;
        b.energy = 73;
        f = contact(b, neutral, 9);
        assert(f.a[DIED] == 4 && !f.a[ACT] && !b.energy);
        pass("fatal motor cost precedes claim");
        b = egg();
        f = contact(b, neutral, 1);
        b.energy = 48 * 60;
        experience(b, {HARM, -48 * 60, 2}, 0, f.a);
        assert(!b.energy && f.a[DIED] == 5 && !f.a[INTEGER]);
        pass("toxin causes terminal death before learning");
    }
    {
        World w{300012234, 2, 3, 12, 3, 2, 0, 0};
        U key = seed(w.id);
        Meadow a{};
        a.open(w, key, 0);
        Tissue b = egg();
        Frame f{};
        f.a[TIME] = 1;
        f.a[ACT] = 2;
        f.a[LOT] = 2;
        f.a[CLAIM] = 2880;
        int pre = b.energy;
        settle(b, a, 0, 2, 3, 8, 0, key, f.a);
        assert(f.a[NET] == 960 && b.energy == pre + 960);
        for (int seats = 1; seats <= 6; seats++) {
            int total = 0;
            for (int j = 0; j <= seats; ++j) {
                auto z = egg();
                Frame u{};
                u.a[TIME] = 1;
                u.a[ACT] = 2;
                u.a[LOT] = 1;
                u.a[CLAIM] = 9360;
                settle(z, a, j == seats ? 1 : 0, 1, j == seats ? 1 : seats, 2 + j, 0, key, u.a);
                assert(j == seats ? (u.a[OUT] == EMPTY && !u.a[NET]) : u.a[NET] == 9360 / seats);
                total += u.a[NET];
            }
            assert(total == 9360);
        }
        pass("earliest tie partitions all rations and late arrivals see empty");
        auto z = egg();
        Frame u{};
        u.a[TIME] = 1;
        u.a[ACT] = 2;
        u.a[LOT] = 1;
        u.a[CLAIM] = 9360;
        settle(z, a, 1, 1, 1, 2, MASK, key, u.a);
        assert(u.a[NATIVE] == EMPTY && u.a[OUT] == REBOUND && !u.a[NET]);
        pass("blind control gets same zero calories but a failure percept");
        auto d = egg();
        contact(d, grow, 4);
        auto copy = d;
        World other = w;
        other.danger = 0;
        other.texture = 1;
        other.weather = 2;
        other.phases = 0;
        Meadow otherLand = a;
        a.phase = 1;
        otherLand.phase = 0;
        Frame p{}, q{};
        advance(d, a, grow, w, key, 1, 1, 0, p.a);
        advance(copy, otherLand, grow, other, key, 1, 1, 0, q.a);
        assert(p.a[FLAG0] != q.a[FLAG0]);
        assert(!std::memcmp(&d, &copy, sizeof d) && !std::memcmp(p.a, q.a, sizeof(int) * STARTNODE));
        pass("same prior and sensory input independent of hidden weather or future hazard");
    }
    std::cout << "bytes " << sizeof(DNA) << " " << sizeof(Tissue) << " " << sizeof(Cell) << " " << CAP
              << "\n";
}
