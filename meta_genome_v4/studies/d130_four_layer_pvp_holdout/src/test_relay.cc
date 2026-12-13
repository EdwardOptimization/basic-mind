#include "relay.h"
#include "lockhouse.h"
#include <cassert>
#include <cstdio>
#include <set>
using namespace mg4;
static long long decisions, openings;
static World fresh(U id, int mode) {
    U key = seed(id);
    World w{id, U(mode), 3, (mode == 1 ? 6u : mode <= 2 ? 2u : 4u), 0, noise(key, 0, 61) % 4, 0, 0};
    for (U j = 0; j < w.phases; j++)
        w.weather |= (noise(key, j + 1, 89) % 4) << (j * 2);
    assert(key == audit::offsetSeed(w));
    return w;
}
static int taste(U key, int node) {
    return ((node % 8) - 3 + int(noise(key, node / 8, 7) % 5)) % 5;
}
struct Pair {
    Relay r;
    audit::House h;
    World w;
    U k;
    explicit Pair(World a, int bout) : w(a), k(seed(w.id)) {
        r.open(w, k, bout);
        h.reset(w, bout);
        agree();
        openings++;
    }
    void agree() { assert(r.flag() == h.trace() && r.node == h.site && r.skin(k) == h.surface(w)); }
    Frame move(int action) {
        Frame f{}, q{};
        r.act(w, k, action, f.a);
        h.walk(w, action, q.a);
        agree();
        decisions++;
        assert(std::memcmp(&f, &q, sizeof f) == 0);
        return f;
    }
};
// Exercise all legal directions from every reachable station and inlet.
static void branches(World w, int episode, int wanted, std::set<int> *rich) {
    Pair p(w, episode);
    unsigned pattern = 0;
    int steps = 0;
    for (int j = 0; j < 4; j++) {
        assert(p.r.node / 8 == j && p.r.node % 8 < 3);
        assert(p.r.latches == int(pattern));
        int by_kind[5]{}, chosen = -1;
        bool pick = wanted & (1 << j);
        for (int i = 0; i <= 5; i++) {
            Pair copy = p;
            auto start = copy.move(i);
            if (!i) {
                assert(copy.r.node == p.r.node && start.a[NATIVE] == STALL);
                continue;
            }
            assert(start.a[NATIVE] == SHIFT && start.a[NET] == 0 && start.a[LOT] == 0 &&
                   copy.r.node % 8 >= 3 && copy.r.node / 8 == j);
            int nature = taste(p.k, copy.r.node);
            by_kind[nature]++;
            if (nature == p.r.phase)
                rich[j].insert(copy.r.node);
            if (nature == (pick ? p.r.phase : 3))
                chosen = i;
            int good = 0, bad = 0, jam = 0;
            for (int a = 0; a <= 5; a++) {
                Pair check = copy;
                auto event = check.move(a);
                auto f = event.a;
                if (f[LOT] || f[NATIVE] == SETTLE) {
                    assert(a != 0 && (nature == 3 || nature == p.r.phase));
                    bool premium = nature == p.r.phase;
                    bool closed = j == 3 && premium && pattern != 7;
                    assert((f[NATIVE] == SETTLE) == closed);
                    assert(f[LOT] == (closed ? 0 : 2 * j + (premium ? 1 : 2)));
                    assert(f[CLAIM] ==
                           (closed ? 0 : 60 * (premium ? (p.r.phase ? 108 : 156) : (p.r.phase ? 30 : 48))));
                    assert(!f[NET]);
                    assert(j == 3 ? check.r.node < 0 : check.r.node / 8 == j + 1 && check.r.node % 8 < 3);
                    ++good;
                } else if (f[NATIVE] == REBOUND) {
                    assert(nature != p.r.phase && nature < 3 && check.r.port != copy.r.port);
                    assert(check.r.node / 8 == j && !f[NET]);
                    ++good;
                } else if (f[NATIVE] == HARM) {
                    assert(a != 0 && f[NET] == -(w.danger == 0 ? 1440 : w.danger == 3 ? 4320 : 2880));
                    assert(check.r.node == p.r.node);
                    ++bad;
                } else {
                    assert(f[NATIVE] == STALL && check.r.node == copy.r.node);
                    ++jam;
                }
            }
            assert(good == (nature != 4) && bad == (nature == 4 ? 5 : int(w.danger > 1)) &&
                   jam + bad + good == 6);
        }
        for (int i : by_kind)
            assert(i == 1);
        assert(chosen > 0);
        p.move(chosen);
        steps++;
        int lock = 1 + (5 - noise(p.k, p.r.node, 8) % 5) % 5;
        auto event = p.move(lock);
        steps++;
        if (j < 3) {
            assert(event.a[LOT] == 2 * j + (pick ? 1 : 2));
            if (pick)
                pattern |= 1 << j;
        } else {
            assert(p.r.node < 0 && steps == 8);
            if (!pick)
                assert(event.a[LOT] == 8);
            else if (pattern == 7)
                assert(event.a[LOT] == 7);
            else
                assert(!event.a[LOT] && event.a[NATIVE] == SETTLE);
        }
        // For a late arrival the same physical transition and flags are already committed.
        assert(!event.a[NET]);
    }
    assert(p.r.latches == int(pattern));
    p.r.open(w, p.k, episode + 1);
    p.h.reset(w, episode + 1);
    p.agree();
    assert(p.r.latches == 0);
}
int main() {
    int histories = 0, changed = 0;
    for (U id = 800010000; id < 800010096; id++) {
        World w = fresh(id, 2);
        Pair p(w, 0);
        std::set<int> touches;
        for (int j = 0; j < 32; j++) {
            auto r = p.r;
            r.node = j;
            touches.insert(r.skin(p.k));
        }
        assert(touches.size() == 32);
        std::set<int> paths[4];
        for (int when : {0, 36, 68})
            for (int mask = 0; mask < 16; mask++) {
                branches(w, when, mask, paths);
                histories++;
            }
        for (auto &layer : paths)
            assert(layer.size() == 3);
        for (int mode = 0; mode < 6; mode++) {
            w = fresh(id, mode);
            for (int t = 0; t < 240; t++) {
                Pair sample(w, t);
                if (sample.r.simple) {
                    assert(mode == 5 || (mode == 4 && t >= 64));
                    for (int a = 1; a <= 5; a++) {
                        Pair cp = sample;
                        auto f = cp.move(a);
                        assert(cp.r.node < 0 && f.a[CLAIM] == 8640 && f.a[LOT] == 1);
                    }
                } else
                    assert(mode != 5 && (mode != 4 || t < 64));
            }
        }
        for (int layer : {2, 3}) {
            std::set<int> routes;
            for (int f = 0; f < (1 << layer); f++) {
                auto a = p.r;
                a.node = 8 * layer;
                a.latches = f;
                assert(a.skin(p.k) == Byte((p.k | 1u) * U(8 * layer) + (p.k >> 17)));
                Frame m{};
                a.act(w, p.k, 1, m.a);
                routes.insert(a.node);
            }
            assert(routes.size() == size_t(layer == 2 ? 4 : 5));
            ++changed;
        }
    }
    printf("Synthetic worlds 96, matched openings %lld, route histories %d, physical directions %lld, "
           "hidden turnouts %d\n",
           openings, histories, decisions, changed);
}
