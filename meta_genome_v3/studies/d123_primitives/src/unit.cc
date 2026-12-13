#include "account.h"
#include "basin.h"
#include "image.h"
#include <cstdio>
#include <random>
#include <set>
using namespace v3;
static int done = 0;
void ok(const char *name) {
    printf("ok %02d  %s\n", ++done, name);
}
static Gene bias(int a = 0, int explore = 0, int forecast = 0, int gain = 0) {
    Gene x{};
    x.g[16] = words(explore);
    x.g[16 + 9 * 5] = words(a);
    x.g[16 + 4 * 5] = words(forecast);
    x.g[16 + 5 * 5] = words(gain);
    return x;
}
static Contact flat{123, 123, 123};
static void warm(Brain &b) {
    b = Brain{};
    b.fuel = START;
    b.l.n = b.r.n = 1;
    b.l.p[0].key = b.l.p[0].previous = 123;
    b.pool.create(0, 0);
    Slot s = b.pool.read(0);
    s.q[1] = 12;
    s.q[2] = 10;
    b.pool.put(0, s);
}
static void prediction() {
    auto g = bias(0, 0, 1, 18);
    Brain b{};
    warm(b);
    for (int i = 0; i < 64; i++) {
        b.trace[i] = 16 * 1024;
        b.meal[i] = -8;
    }
    Brain u = b;
    auto r = u.act(g, flat, 4, NORMAL);
    assert(!r.flags && !r.queries && r.before == 1 && r.motor == 1 && u.fuel == START);
    ok("No successor, no query, debit or correction even with maximal scars");
    Slot s = b.pool.read(0);
    s.next[0] = 64 * 3 + 4;
    s.next[1] = 64 + 5;
    b.pool.put(0, s);
    b.meal[5] = 16;
    b.trace[5] = 0;
    Brain a = b, m = b, z = b;
    auto lead = a.act(g, flat, 4, NORMAL);
    auto off = m.act(g, flat, 4, NO_PLAN);
    auto bill = z.act(g, flat, 4, BILL);
    assert(lead.before == 1 && lead.motor == 2 && lead.queries == 2 && lead.flags == 3);
    assert(lead.net < 0 && lead.net2 > 0 && a.fuel == START - 12);
    assert(off.motor == 1 && !off.queries && m.fuel == START);
    assert(bill.queries == 2 && bill.flags == 1 && z.fuel == a.fuel && bill.motor == 1);
    s.next[1] = 0;
    b.pool.put(0, s);
    Brain h = b;
    auto alt = h.act(g, flat, 4, NORMAL);
    assert(alt.queries == 1 && !alt.option2 && !alt.net2 && h.fuel == START - 6);
    ok("Known successor changes the actual motor and only known finalists are billed");
    b.fuel = 6;
    auto fatal = b.act(g, flat, 4, NORMAL);
    assert(!fatal.options && fatal.died == 3 && fatal.queries == 1 && b.fuel == 0 && b.depth == 0);
    ok("Fatal query debit precedes access to future local utility");
    warm(b);
    b.pool.create(1, 0);
    s = b.pool.read(1);
    s.mark |= 8;
    s.next[0] = 196;
    b.pool.put(1, s);
    b.pool.quiet = 1;
    Brain c = b;
    auto old = b.act(g, flat, 2, NORMAL);
    auto unlinked = c.act(g, flat, 2, NO_BRANCH);
    assert(old.borrowed == 1 && old.queries == 1 && !unlinked.borrowed && !unlinked.queries);
    ok("Disable sibling forecast access without erasing a sleeper");
    g = bias(1, 9, 1, 1);
    b = Brain{};
    b.fuel = START;
    auto first = b.act(g, flat, 38, NORMAL);
    assert(first.motor > 0 && !first.signal && b.depth == 1);
    auto second = b.act(g, {0xfff222, 0xfff222, 0xfff222}, 7, NORMAL);
    assert(second.signal && b.pool.read(0).next[first.motor - 1] == 64 + second.at);
    assert(b.depth == 2 && b.pool.read(0).count(first.motor) == 0);
    b.pay(g, 0, NORMAL);
    assert(b.depth == 0 && b.pool.read(0).next[first.motor - 1] == 64 + second.at);
    ok("Neutral transition updates before the receipt and survives zero food");
    b = Brain{};
    b.fuel = START;
    g = bias();
    int total[6]{};
    for (U i = 0; i < 6000; i++) {
        Brain x = b;
        auto d = x.act(g, flat, i, NORMAL);
        total[d.motor]++;
    }
    for (int k : total)
        assert(k > 850 && k < 1150);
    ok("Zero and all five active motors both win and lose exact utility ties");
}
static void structures() {
    Brain b{};
    b.fuel = START;
    auto g = bias(2, 2);
    auto newborn = b.act(g, flat, 1, 0);
    assert(newborn.formed && newborn.ancestors == 2 && newborn.price == 192);
    assert(b.fuel == START - 192 && b.rent() == 6);
    b = Brain{};
    b.fuel = 192;
    auto dead = b.act(g, flat, 4, 0);
    assert(dead.died == 2 && !dead.motor && !b.depth && !b.fuel);
    ok("First construction bills two new parents plus a child before movement");
    warm(b);
    for (int i = 1; i < 16; i++) {
        Slot s = b.pool.read(i - 1);
        b.pool.unload(s);
        s.at = i;
        b.pool.put(i - 1, s);
        b.pool.create(i, i + 1);
    }
    assert(b.pool.n == 16 && b.load() <= 464);
    auto repl = b.act(g, flat, 1, 0);
    assert(repl.formed && repl.evicted && repl.price == 128 && b.fuel == START - 128);
    ok("Replacement costs a full new synthesis even with constant slot count");
    warm(b);
    g.g[16 + 6 * 5] = 1;
    auto pick = b.act(g, flat, 2, 0);
    assert(pick.motor == 1);
    auto q = b.pay(g, -48, 0);
    assert(q.sleep == 1 && b.pool.read(0).q[1] == 12 && b.dormant() == 1 && b.rent() == 3);
    Brain x = b, y = b;
    auto sib = b.act(g, flat, 2, 0);
    assert(sib.formed && sib.parallel && b.active() == 1 && b.dormant() == 1 && b.load() == 68);
    y.act(g, flat, 2, NO_BRANCH);
    assert(y.active() == 0 && y.dormant() == 1 && y.pool.n == 1);
    g.g[16 + 7 * 5] = 1;
    auto woke = x.act(g, flat, 2, 0);
    assert(woke.wake && !woke.price && x.pool.n == 1 && x.active() == 1);
    assert(x.pool.read(0).q[1] == 12);
    ok("Sleep preserves weights, costs rent and permits growth or immediate reactivation");
    warm(b);
    b.pool.create(1, 1);
    Slot s = b.pool.read(1);
    s.mark = 8;
    b.pool.put(1, s);
    b.pool.quiet = 1;
    b.pool.create(2, 2);
    s = b.pool.read(2);
    s.q[3] = 7;
    b.pool.put(2, s);
    b.pool.data[SPACE - 18 + 3] = 2;
    b.sensory.tick = 8;
    g = bias(0);
    g.g[16 + 10 * 5] = words(0, 1);
    x = b;
    auto trim = b.act(g, flat, 4, NORMAL);
    x.act(g, flat, 4, NO_PRUNE);
    assert(trim.pruned == 2 && trim.released == 34 && x.rent() == b.rent() + 1 && b.pool.n == 2);
    assert(x.load() == b.load() + 34 && b.fuel == x.fuel && b.pool.read(1).q[3] == 7);
    assert(b.pool.fine(b.pool.read(1), 3) == 2);
    ok("Programmed removal reclaims exact bytes, compacts a live tail and grants no refund");
    b.depth = 0;
    b.pool.remove(0);
    g = bias(1);
    auto again = b.act(g, flat, 4, 0);
    assert(again.formed && !again.evicted && again.price == 128);
    ok("Rebuilding a freed address is still taxed");
    warm(b);
    b.depth = 1;
    b.pending[0] = {0, 0, 1, 16, 8, 0, 0, 0};
    b.sensory.tick = 8;
    g.g[16 + 10 * 5] = 1;
    auto guard = b.act(g, {0xffffff, 0xffffff, 0xffffff}, 4, 0);
    assert(!guard.pruned && b.pool.read(0).at == 0);
    ok("Open tickets survive the collection interval");
}
static void billiard() {
    Brain b{};
    Step r{};
    auto g = bias();
    b.fuel = 40;
    r.begin(b);
    assert(r.death == 1 && b.fuel == 0);
    r = {};
    b = {};
    b.fuel = 40 + 64 + 80;
    r.begin(b);
    g = bias(0, 4);
    r.choose(b, g, flat, 2, 0);
    assert(!r.order && r.death == 4 && b.fuel == 0);
    r = {};
    b = {};
    b.fuel = 3072;
    r.order = 5;
    r.take(b, g, 0, -48);
    assert(r.death == 5 && !b.fuel && !r.c.paid);
    ok("Base, motion and injury at exact zero kill before any later credit");
    assert(ration(48, 16, 48) == 32 && ration(48, 48, 48) == 0 && ration(-48, 48, 48) == -48);
    int shared = 0, flips = 0, zero = 0;
    for (int u = 0; u < 256; u++) {
        Setting s{U(u), 4, 5, 0, 0, 0, 0, 0};
        Basin env{};
        env.open(s, 0);
        env.go(s, 0);
        for (int k = 0; k <= 5; k++)
            assert(!env.desire(s, k));
        int sources[5]{};
        std::set<int> outputs;
        for (int i = 0; i < 5; i++)
            for (int j = 1; j < 6; j++) {
                env.start = i;
                env.go(s, j);
                assert(!env.desire(s, 0));
                sources[env.dest] |= 1 << i;
                for (int k = 1; k <= 5; k++) {
                    int r1 = env.desire(s, k);
                    outputs.insert(r1);
                    zero += !r1;
                    env.season = 1;
                    env.stock = 32;
                    int r2 = env.desire(s, k);
                    env.season = 0;
                    env.stock = 48;
                    flips += (r1 > 0) != (r2 > 0);
                }
            }
        assert(outputs.count(-48) && outputs.count(48) && outputs.count(16) && outputs.count(0));
        for (auto d : sources)
            shared += d == 31;
    }
    assert(shared == 1280 && flips && zero);
    ok("Multiple access routes, distinct yield, reversal, zero food for a pause, bounded shared quota");
    Setting p{1, 1, 1, 0, 0, 0, 0, 0}, q{7, 7, 4, 0, 0, 3, 8, 2};
    Basin left{}, right{};
    left.open(p, 7);
    right.open(q, 7);
    assert(left.season != right.season);
    warm(b);
    Brain alias = b;
    auto one = b.act(g, flat, 539, 0);
    auto two = alias.act(g, flat, 539, 0);
    assert(!memcmp(&one, &two, sizeof(one)) && !memcmp(&b, &alias, sizeof(b)));
    ok("Equal input and local state, identical bytes without access to hidden descriptors");
}
static void checkpoint() {
    std::mt19937 random(123089);
    long verified = 0;
    for (int it = 0; it < 512; it++) {
        Gene g{};
        check3::DNA dna;
        for (auto &x : dna)
            x = int(random() % 31) - 15;
        memcpy(&g, dna.data(), sizeof(g));
        Brain b{};
        check3::Individual other{};
        b.fuel = other.energy = START;
        U codes[12];
        for (auto &x : codes)
            x = random() & 0xffffff;
        auto equal = [&](int t) {
            auto z = check3::encode(other);
            for (int i = 0; i < 964; i++)
                if (z[i] != ((unsigned char *)&b)[i]) {
                    fprintf(stderr, "case %d time %d byte %d check %d body %d\n", it, t, i, z[i],
                            ((unsigned char *)&b)[i]);
                    std::abort();
                }
            verified++;
        };
        for (int t = 0; t < 320 && b.fuel > 0; t++) {
            U v = codes[random() % 12], noise = random() & 0xffffff, rnd = random();
            int cut = t >= 160 ? it % 5 : 0;
            Contact x{v, v, noise};
            auto d = b.act(g, x, rnd, cut);
            auto u = other.think(dna, {v, v, noise}, rnd, cut);
            assert(d.motor == u.selected && d.queries == u.lookups && d.price == u.construction);
            equal(t);
            if (d.died)
                break;
            if (t % 2) {
                int y = (random() % 10 < 3) ? -48 : random() % 2 ? 32 : 0;
                b.pay(g, y, cut);
                other.collect(dna, y, cut);
                equal(t);
            }
        }
    }
    printf("paired byte images %ld x 964\n", verified);
    ok("Full state parity after action and receipt, independent scalar encoder");
}
int main() {
    prediction();
    structures();
    billiard();
    checkpoint();
    printf("PASS %d\n", done);
}
