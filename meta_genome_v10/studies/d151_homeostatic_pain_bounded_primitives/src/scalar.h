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
            i = (i + 1) % CAP;
        } while (!live(p, i));
    }
    return 8 - pop(p.c[i].tag ^ z.rec);
}
inline bool firing(const Cell &u, int age, int flags) {
    if (!u.wrote || (!u.motor && (flags & MUTE)))
        return false;
    int span = (u.hold * u.hold + 16) / 8;
    return u.wrote + span >= age;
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
    p.cursor = (p.cursor + 1) % CAP;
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
    int k = (p.age / CAP) % 6;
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
    bool silentHere = false;
    for (int i = 0; i < CAP; ++i)
        if (live(p, i)) {
            Cell &v = p.c[i];
            int diff = pop(v.skin ^ skin);
            if (v.motor)
                closest = min(closest, diff);
            else
                silentHere |= !diff;
            int priority = (10 - diff * 3) * v.sense - v.stress + v.motor;
            if (v.motor > 0 && priority > best) {
                id = i;
                best = priority;
            }
        }
    r.uncovered = silentHere && closest != 0;
    if (silentHere && (flags & ALL_NEAR))
        closest = 0;
    Cell &par = p.c[id];
    if ((flags & STOP) || p.n == CAP || (!closest && par.stress < 8))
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
    baby.last = p.age;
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
    int existing = int(z.e[which].id) - 1;
    if (existing >= 0 && !(flags & UNSTABLE)) {
        bool admits = 16 * match(p, z, existing, flags) + int(g[104]) + int(z.e[which].w) >= 72;
        if (admits && firing(p.c[existing], p.age, flags)) {
            r.guarded = 1;
            return;
        }
    }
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
inline int collect(Pool &p, int n, const I *g, int flags, Frame &r) {
    if (flags & LONE || flags & OFF)
        return 0;
    auto &u = p.c[n];
    int power = -1, winner = 0;
    for (int lane = 0; lane < 4; lane++) {
        const Link &e = u.e[lane];
        if (e.id && firing(p.c[e.id - 1], p.age, flags)) {
            int strength = match(p, u, e.id - 1, flags);
            if (strength * 16 + int(g[104]) + int(e.w) < 72)
                continue;
            r.seen += 1 << lane;
            int votes = e.w + 32 * strength;
            if (power < votes) {
                power = votes;
                winner = 1 << lane;
            }
        }
    }
    r.mask = (flags & ONE) ? winner : r.seen;
    if (!r.mask)
        return 0;
    r.dual = (r.mask & (r.mask - 1)) != 0;
    int address = 0;
    for (int j = 3; j >= 0; j--) {
        if (!(r.mask & (1 << j)))
            continue;
        auto &s = p.c[u.e[j].id - 1];
        if (s.motor == 0)
            r.quiet += 1 << j;
        r.origin[j] = s.wrote;
        int bit = __builtin_parity(B(g[112 + j]) & s.code);
        r.signals[j] = bit + 1;
        if (bit)
            address += ((g[116 + j] % 2) != 0) ? 2 : 1;
    }
    if (!(flags & POOL_CTX))
        r.ctx = address % 4 + 1;
    return r.ctx;
}
inline int effective(const Cell &t, int c, int a) {
    int n = t.q_base[a];
    if (c != 0)
        n += t.dq[c - 1][a];
    return n;
}
inline int divide(int signed_num, int divisor) {
    int half = divisor / 2;
    return (signed_num + (signed_num < 0 ? -half : half)) / divisor;
}
inline int adjust(Cell &v, int c, int a, int step) {
    const int old = effective(v, c, a);
    int move = 0;
    if (c > 0) {
        int extreme = v.dq[0][a];
        for (int j = 1; j != 4; j++)
            extreme = step < 0 ? min(extreme, int(v.dq[j][a])) : max(extreme, int(v.dq[j][a]));
        int gap = int(v.dq[c - 1][a]) + step - extreme;
        int share = range(gap, min(0, step / 3), max(0, step / 3));
        int penalty = divide(step - share, 4);
        // Compute admissible magnitude in each of the four signed directions.
        int k = std::abs(penalty);
        for (int r = 1; r <= 4; ++r) {
            int scale = (c == r ? 3 : -1) * (penalty < 0 ? -1 : 1);
            int limit = scale < 0 ? 16383 + v.dq[r - 1][a] : 16383 - v.dq[r - 1][a];
            k = min(k, limit / std::abs(scale));
        }
        move = penalty < 0 ? -k : k;
        for (int t = 0; t < 4; t++)
            v.dq[t][a] += (t + 1 == c ? 3 * move : -move);
    }
    v.q_base[a] = range(int(v.q_base[a]) - 3 * move + step, -32767, 32767);
    return effective(v, c, a) - old;
}
inline void cancel(Pool &p) {
    p.probe = 0;
    p.via = 0;
    p.door = p.bank = p.surface = 0;
    p.before = p.debit = 0;
}
inline void post(Pool &p, const I *g, int prediction, Frame &r, bool terminal, int flags) {
    auto &cell = p.c[p.driver];
    int ticks64 = p.delta * 64 + int(p.discount) * prediction * 8;
    int target = range(divide(ticks64, 512), -32767, 32767);
    int v = effective(cell, p.prior_ctx, p.prior_a);
    if (p.pending == 2) {
        p.probe = 1;
        p.door = p.prior_a;
        p.surface = p.prior_x;
        p.via = p.driver;
        p.bank = p.prior_ctx;
        p.before = v;
        p.debit = p.delta;
    }
    int step = target - v;
    int by = divide(range(11 + int(g[109]) / 5, 1, 16) * step, 16);
    if (step && by == 0)
        by = step > 0 ? 1 : -1;
    if (terminal && r.pain_bound)
        by = target - v;
    if (terminal && !(flags & (NO_RELAX | ECHO)) && (r.h == BUMP || r.h == REBOUND))
        by = range(min(0, v) + target, -32767, 0) - v;
    cell.stress = (cell.stress * 3 + range((-step) / 60, 0, 32)) / 4;
    r.changed += adjust(cell, p.prior_ctx, p.prior_a, by);
    r.goal = target;
    r.paidtd += terminal ? 2 : 1;
    p.pending = p.prior_a = p.prior_ctx = p.prior_x = p.discount = 0;
    p.delta = 0;
}
inline void begin(Pool &p, const DNA &d, int skin, U coin, int op, Frame &r) {
    if (p.cash <= 0)
        return;
    auto *g = d.d;
    r.pre = p.cash;
    r.t = ++p.age;
    r.old = p.n;
    r.edges = p.edges;
    if (p.age >= 129)
        p.yolk = 0;
    r.cost = r.base = 96 + 4 * p.n + p.edges;
    p.cash -= r.base;
    if (p.cash <= 0) {
        r.died = 1;
        return;
    }
    if (p.probe) {
        if (p.probe == 2 && skin == p.surface && !(op & ECHO) && (p.bank == 0 || !(op & POOL_CTX))) {
            auto &v = p.c[p.via];
            int cap = range(min(p.before, 0) + divide(p.debit, 8), -32767, 0);
            int difference = cap - effective(v, p.bank, p.door);
            r.changed += adjust(v, p.bank, p.door, difference);
            r.loop = 1;
        }
        cancel(p);
    }
    if ((op & MEAN) && !p.folded)
        wash(p, g);
    if (skin < 0)
        return;
    r.x = skin + 1;
    r.coin = int(coin);
    int id = compete(p, g, skin, coin, op, r);
    if (r.died)
        return;
    recruit(p, id, g, op, coin, r);
    if (r.died)
        return;
    auto &cell = p.c[id];
    int index = collect(p, id, g, op, r);
    int q[6];
    for (int a = 0; a < 6; a++)
        q[a] = effective(cell, index, a);
    if (p.pending) {
        int frontier = *std::max_element(q + 1, q + 6);
        if (p.discount)
            r.nextval = frontier;
        post(p, g, frontier, r, false, op);
    }
    int a = 0, votes[6];
    for (int j = 0; j < 6; j++) {
        q[j] = effective(cell, index, j);
        if (index && q[j] != cell.q_base[j])
            r.residual = 1;
        int extra = cell.tries_base & (1 << j) ? 0 : 8 * range(int(g[106]), 0, 48);
        votes[j] = 32 * (q[j] + extra) + int(coin % 32);
        coin /= 32;
    }
    a = int(std::max_element(votes, votes + 6) - votes);
    r.move = a == 0 ? 48 : 192;
    r.cost += r.move;
    p.cash -= r.move;
    if (p.cash <= 0) {
        r.died = 4;
        return;
    }
    p.driver = id;
    r.work = id + 1;
    r.a = 1 + a;
}
inline void learn(Pool &p, const DNA &d, int op, Frame &r) {
    if (!r.a)
        return;
    p.cash += r.y;
    if (p.cash <= 0) {
        r.died = 5;
        return;
    }
    const I *g = d.d;
    auto &z = p.c[p.driver];
    z.tries_base |= 1 << (r.a - 1);
    if (p.probe == 1) {
        if ((op & ECHO) || r.home || r.h != REBOUND)
            cancel(p);
        else {
            p.debit += p.cash - r.pre;
            p.probe = 2;
        }
    }
    z.visits = min(255, z.visits + 1);
    z.last = p.age;
    if (r.h != EMPTY) {
        p.delta = p.cash - r.pre;
        p.prior_ctx = r.ctx;
        p.prior_a = r.a - 1;
        p.prior_x = r.x - 1;
        p.pending = 1 + (r.h == ADVANCE && !r.home && !(op & ECHO));
        if (!(op & NO_BOOT))
            p.discount = range(g[107] + 44, 0, 63);
        if (!(op & NO_RELAX)) {
            int rate = range(int(g[111]) + 48, 0, 96);
            int skip = U(r.coin) % 5;
            for (int col = 0; col < 6; col++) {
                if (col + 1 == r.a || skip-- != 0)
                    continue;
                int ctx = op & POOL_CTX ? 0 : r.ctx;
                int loss = -effective(z, ctx, col);
                if (loss <= 0 || rate == 0)
                    break;
                if (!ctx) {
                    r.relaxed = 1 + (loss * rate - 1) / 256;
                    z.q_base[col] += r.relaxed;
                } else {
                    int step = min(loss / 4, 1 + (loss * rate - 1) / 1024);
                    step = min(step, 32767 - z.q_base[col]);
                    for (int k = 4; k; k--) {
                        int x = z.dq[k - 1][col];
                        step = min(step, k == ctx ? (16383 - x) / 3 : x + 16383);
                    }
                    z.q_base[col] += step;
                    for (auto &contrast : z.dq)
                        contrast[col] -= step;
                    z.dq[ctx - 1][col] += step * 4;
                    r.relaxed = step * 4;
                }
                break;
            }
        }
        r.pain_bound = !(op & UNBOUNDED) && r.y < 0;
        if (r.pain_bound || r.home || ((r.h == REBOUND || r.h == BUMP) && (op & ECHO) == 0))
            post(p, g, 0, r, true, op);
        for (int h = 0; h < 4; h++)
            if (r.mask >> h & 1) {
                auto &v = z.e[h];
                v.idle = 0;
                v.w = range(int(v.w) + (r.y < 0 ? -1 : r.y > 0 ? 1 : 0), 1, 31);
            }
    }
    if (op & LONE || !(r.h == EMPTY || r.h == ADVANCE || r.h == FOOD))
        return;
    for (int j = 0; j < CAP; j++) {
        if (!live(p, j))
            continue;
        auto &s = p.c[j];
        if (s.motor && p.driver != j)
            continue;
        int mismatch = pop(s.skin ^ (r.x - 1));
        int margin = int(g[110]) + s.write;
        if (margin < 0)
            continue;
        if (s.motor) {
            if (4 * mismatch > margin)
                continue;
        } else {
            int need = (s.sense / 4 + 3) * mismatch - g[108] / 4;
            if (need > margin)
                continue;
            if (!(op & UNHOLD) && firing(s, p.age, 0)) {
                ++r.protected_latch;
                continue;
            }
            r.broad += mismatch != 0;
            s.last = p.age;
            r.quietwrite++;
        }
        s.wrote = p.age;
        s.code = r.x - 1;
    }
}
} // namespace ref
