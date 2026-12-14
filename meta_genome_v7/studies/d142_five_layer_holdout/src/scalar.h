#pragma once
#include "wire.h"
#include <algorithm>
#include <cstdlib>
namespace ref {
using std::max;
using std::min;
inline int range(int n, int a, int b) { return max(a, min(n, b)); }
inline int pop(U t) { return __builtin_popcount(t); }
inline bool live(const Pool &p, int k) { return p.alive & (1u << k); }
inline void birth(Pool &p) {
    p.alive = 1;
    p.n = 1;
    p.yolk = 3840;
    p.cash = 320 * 240;
}
inline int calc(const I *g, int k, const Cell &c) {
    int x = 0;
    for (int t = 6; t; t--)
        x += c.r[t - 1] * int(g[k + t]);
    return x + g[k] * 16;
}
inline void identity(Cell &c, const I *g, bool secure) {
    c.tag = static_cast<B>(calc(g, 81, c) / 8 + g[80]);
    c.rec = static_cast<B>(calc(g, 89, c) / 8 + g[88]);
    c.motor = range(12 + calc(g, 64, c) / 16, secure ? 1 : 0, 32);
    c.write = range(16 + calc(g, 72, c) / 32, 0, 32);
    c.hold = range(16 + calc(g, 56, c) / 32, 0, 32);
    c.sense = range(16 + calc(g, 48, c) / 32, 1, 32);
}
inline int match(const Pool &p, const Cell &z, int i, int op) {
    if (op & FLAT)
        return 4;
    if (op & SHUFFLE) {
        do {
            i = (i + 1) % 24;
        } while (!live(p, i));
    }
    return 8 - pop(p.c[i].tag ^ z.rec);
}
inline bool firing(const Cell &u, int age, int flags) {
    if (!u.wrote || (!u.motor && (flags & MUTE)))
        return false;
    return u.wrote + 1 + (u.hold * u.hold) / 12 >= age;
}
inline void wash(Pool &p, const I *g) {
    int mean[6]{};
    for (int k = 0; k < 6; k++) {
        for (int i = 0; i < CAP; i++)
            if (live(p, i))
                mean[k] += p.c[i].r[k];
        mean[k] /= p.n;
    }
    for (int i = 0; i < CAP; i++)
        if (live(p, i)) {
            std::copy_n(mean, 6, p.c[i].r);
            identity(p.c[i], g, true);
        }
    p.folded = 1;
}
inline void revise(Pool &p, int flags, const I *g, Frame &r) {
    int j = p.cursor;
    p.cursor = (p.cursor + 1) % 24;
    if (!live(p, j))
        return;
    Cell &z = p.c[j];
    int age = p.age - z.last;
    if (j > 0 && j != p.driver && !(flags & KEEP_CELL) && age >= 97 &&
        age / 32 + g[101] > 20 + z.visits) {
        r.removed = j + 1;
        p.edges = 0;
        for (int i = 0; i < CAP; i++)
            if (i != j && live(p, i))
                for (Link &v : p.c[i].e) {
                    if (v.id == j + 1)
                        v = {};
                    else if (v.id)
                        p.edges++;
                }
        z = {};
        p.n--;
        p.alive &= ~(1u << j);
        return;
    }
    if (!(flags & KEEP_EDGE))
        for (Link &v : z.e) {
            if (!v.id)
                continue;
            bool gone = v.idle >= 3 && g[102] + v.idle > 8 + v.w;
            if (gone) {
                v = {};
                ++r.snip;
                --p.edges;
            } else
                v.idle = min(255, v.idle + 1);
        }
    if (flags & (MEAN | NODIFF) || !z.visits)
        return;
    int k = (p.age / 24) % 6;
    int v = calc(g, 8 * k, z) + z.stress * g[8 * k + 7];
    if (std::abs(v) > 96) {
        z.r[k] = range(z.r[k] + (v < 0 ? -1 : 1), -32, 32);
        identity(z, g, !j);
    }
}
inline int compete(Pool &p, const I *g, int skin, U rand, int flags, Frame &r) {
    if (!p.ready) {
        identity(p.c[0], g, true);
        p.c[0].skin = skin;
        p.ready = 1;
    }
    if (flags & LONE)
        return p.driver;
    revise(p, flags, g, r);
    int best = -99999, id = 0, closest = 9;
    for (int i = 0; i < CAP; ++i)
        if (live(p, i)) {
            Cell &v = p.c[i];
            int diff = pop(v.skin ^ skin);
            closest = min(closest, diff);
            int priority = (10 - diff * 3) * v.sense - v.stress + v.motor;
            if (v.motor > 0 && priority > best) {
                id = i;
                best = priority;
            }
        }
    Cell &par = p.c[id];
    if ((flags & STOP) || p.n == 24 || (!closest && par.stress < 8))
        return id;
    int vote =
        g[96] + p.n * g[99] / 16 + min(int(p.cash / 12000), 16) * g[100] / 8 + par.stress * g[98] / 8;
    if (closest)
        vote += g[97];
    if (vote <= 0)
        return id;
    r.milk = min(480, int(p.yolk));
    r.build = 480 - r.milk;
    p.yolk -= r.milk;
    p.cash -= r.build;
    r.cost += r.build;
    if (p.cash <= 0) {
        r.died = 2;
        return id;
    }
    int n = 0;
    while (live(p, n))
        n++;
    Cell &baby = p.c[n];
    baby.born = baby.last = p.age;
    baby.skin = skin;
    bool fixed = flags & (NODIFF | MEAN);
    for (int l = 0; l < 6; l++) {
        int delta = 0;
        if (!fixed)
            delta = calc(g, 8 * l, par) / 32 +
                    ((skin & (1 << l)) ? int(g[8 * l + 7]) : -int(g[8 * l + 7])) / 2 + int(rand % 4) -
                    1;
        rand >>= 4;
        int old = par.r[l];
        par.r[l] = range(old - delta / 2, -32, 32);
        baby.r[l] = range(old + delta, -32, 32);
    }
    identity(par, g, fixed || id == 0);
    identity(baby, g, fixed);
    p.n += 1;
    p.alive |= 1u << n;
    r.child = n + 1;
    return baby.motor ? n : par.motor ? id : 0;
}
inline void recruit(Pool &p, int receiver, const I *g, int flags, U rng, Frame &r) {
    if (flags & (FREEZE | LONE | OFF))
        return;
    Cell &z = p.c[receiver];
    int weakest = 999, which = 0;
    U possible = p.alive & ~(1u << receiver);
    for (int j = 3; j >= 0; j--) {
        auto &e = z.e[j];
        int val = -512;
        if (e.id) {
            possible &= ~(1u << (e.id - 1));
            val = int(e.w) - e.idle;
        }
        if (val <= weakest) {
            weakest = val;
            which = j;
        }
    }
    if (weakest >= 0 && weakest > 6 - g[105])
        return;
    int maxvolt = -1, chosen = -1;
    while (possible) {
        int i = __builtin_ctz(possible);
        possible &= possible - 1;
        if (!firing(p.c[i], p.age, flags))
            continue;
        int power = 32 * match(p, z, i, flags) + int((rng + 11 * i) % 16);
        if (power > maxvolt) {
            maxvolt = power;
            chosen = i;
        }
    }
    if (chosen < 0 || 16 * match(p, z, chosen, flags) + g[103] + z.stress / 2 < 64)
        return;
    r.wire = 60;
    r.cost += 60;
    p.cash -= 60;
    if (p.cash <= 0) {
        r.died = 3;
        return;
    }
    Link fresh{};
    fresh.id = chosen + 1;
    fresh.w = 8;
    if (!z.e[which].id)
        p.edges++;
    z.e[which] = fresh;
    r.bound = which + 1;
}
inline void collect(Pool &p, int n, const I *g, int flags, Frame &r) {
    if (flags & (OFF | LONE))
        return;
    Cell &z = p.c[n];
    int best = -1, single = 0;
    for (int j = 0; j < 4; j++) {
        const Link &e = z.e[j];
        int src = e.id - 1;
        if (src < 0 || !firing(p.c[src], p.age, flags))
            continue;
        int a = match(p, z, src, flags);
        if (a * 16 + g[104] + e.w < 72)
            continue;
        r.seen += 1 << j;
        if (a * 32 + e.w > best) {
            best = a * 32 + e.w;
            single = 1 << j;
        }
    }
    r.mask = flags & ONE ? single : r.seen;
    if (!r.mask)
        return;
    r.dual = (r.mask & (r.mask - 1)) != 0;
    for (int j = 0; j < 4; j++)
        if (r.mask & (1 << j)) {
            int i = z.e[j].id - 1;
            const Cell &u = p.c[i];
            int m = 2 + 2 * match(p, z, i, flags);
            r.signals[j] = int(u.pulse) / 16 + (__builtin_parity(u.code & B(g[112 + j])) ? m : -m);
            r.origin[j] = u.wrote;
            if (!u.motor)
                r.quiet |= 1 << j;
        }
    for (int a = 0; a < 4; a++) {
        const I *w = g + 120 + 8 * a;
        int sum = 16 * w[0];
        for (int j = 0; j < 4; j++)
            sum += w[j + 1] * r.signals[j];
        r.hidden[a] = range((sum + w[5] * z.r[0] + w[6] * z.r[1]) / 8, 0, 64);
    }
}
inline void begin(Pool &p, const DNA &d, int skin, U coin, int op, Frame &r) {
    if (p.cash <= 0)
        return;
    const auto *g = d.d;
    r.pre = p.cash;
    r.t = p.age + 1;
    ++p.age;
    if (p.age >= 129)
        p.yolk = 0;
    r.old = p.n;
    r.edges = p.edges;
    r.base = 96 + 4 * p.n + p.edges;
    p.cash -= r.base;
    r.cost = r.base;
    if (p.cash <= 0) {
        r.died = 1;
        return;
    }
    if ((op & MEAN) && !p.folded)
        wash(p, g);
    if (skin < 0)
        return;
    r.x = skin + 1;
    r.coin = int(coin);
    int k = compete(p, g, skin, coin, op, r);
    if (r.died)
        return;
    recruit(p, k, g, op, coin, r);
    if (r.died)
        return;
    collect(p, k, g, op, r);
    auto &u = p.c[k];
    int rank[6]{};
    for (int j = 0; j < 6; j++) {
        int wired = 0, hidden = 0;
        if (r.mask)
            for (int i = 0; i < 4; i++) {
                hidden += r.hidden[i] * g[152 + 4 * j + i];
                if (r.mask & (1 << i))
                    wired += u.e[i].q[j];
            }
        rank[j] = hidden / 32 + wired * (int(g[108]) + 16) / 32 + int(coin % 32) * (48 + g[107]) / 128 +
                  u.motor * u.q[j] / 16;
        if (!(u.tries & (1 << j)))
            rank[j] += g[106];
        coin >>= 5;
    }
    int move = int(std::max_element(rank, rank + 6) - rank);
    r.move = move == 0 ? 48 : 192;
    p.cash -= r.move;
    r.cost += r.move;
    if (p.cash <= 0) {
        r.died = 4;
        return;
    }
    p.driver = k;
    r.work = k + 1;
    r.a = move + 1;
}
inline void learn(Pool &p, const DNA &d, int op, Frame &r) {
    if (!r.a)
        return;
    p.cash += r.y;
    if (p.cash <= 0) {
        r.died = 5;
        return;
    }
    auto *g = d.d;
    int action = r.a - 1;
    Cell &z = p.c[p.driver];
    int prior = z.q[action];
    z.tries |= 1 << action;
    z.last = p.age;
    z.visits = min(z.visits + 1, 255);
    if (r.h != EMPTY) {
        switch (r.h) {
        case FOOD:
            r.goal = range(r.y / 240, 1, 112);
            break;
        case HARM:
            r.goal = range(r.y / 240, -112, -1);
            break;
        default:
            r.goal = op & ZERO ? 0 : g[175 + r.h];
            break;
        }
        auto step = [&](int q) { return (r.goal - q) * range(10 + g[109] / 4, 1, 16) / 16; };
        r.changed = step(prior);
        z.q[action] += r.changed;
        z.stress = min(32, (3 * z.stress + range((prior - r.goal) / 2, 0, 32)) / 4);
        for (int j = 0; j < 4; ++j)
            if (r.mask & (1 << j)) {
                Link &e = z.e[j];
                e.idle = 0;
                e.w = range(e.w + (r.goal > 0 ? 1 : r.goal < 0 ? -1 : 0), 1, 31);
                e.q[action] += step(e.q[action]);
            }
    }
    if (op & LONE || !(r.h == EMPTY || r.h == ADVANCE || r.h == FOOD))
        return;
    for (U m = p.alive; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        Cell &u = p.c[i];
        if (u.motor && i != p.driver)
            continue;
        int ds = pop(u.skin ^ (r.x - 1));
        if (u.write + g[110] < ds * 4)
            continue;
        if (!u.motor) {
            if (ds || (u.hold > u.write && firing(u, p.age, 0)))
                continue;
            u.last = p.age;
            ++r.quietwrite;
        }
        u.code = r.x - 1;
        u.pulse = prior;
        u.wrote = p.age;
    }
}
} // namespace ref
