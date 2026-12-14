#pragma once
#include "wire.h"
namespace fast {
FN void birth(Pool &b) {
    b.cash = START;
    b.alive = b.n = 1;
    b.yolk = YOLK;
}
FN bool pay(Pool &b, Frame &f, int x, int why) {
    b.cash -= x;
    f.cost += x;
    if (b.cash > 0)
        return true;
    f.died = why;
    return false;
}
FN int width(const Cell &z) { return 1 + z.hold * z.hold / 12; }
FN bool emitting(const Pool &b, const Cell &z, int op) {
    return z.wrote && b.age - z.wrote <= width(z) && (!(op & MUTE) || z.motor);
}
FN int dot6(const I *w, const I *r) {
    int v = 16 * w[0];
#pragma unroll
    for (int k = 0; k < 6; k++)
        v += w[1 + k] * r[k];
    return v;
}
FN void express(Cell &z, const I *g, bool root) {
    z.sense = clip8(16 + dot6(g + 48, z.r) / 32, 1, 32);
    z.hold = clip8(16 + dot6(g + 56, z.r) / 32, 0, 32);
    z.motor = clip8(12 + dot6(g + 64, z.r) / 16, root ? 1 : 0, 32);
    z.write = clip8(16 + dot6(g + 72, z.r) / 32, 0, 32);
    z.tag = B(g[80] + dot6(g + 81, z.r) / 8);
    z.rec = B(g[88] + dot6(g + 89, z.r) / 8);
}
FN int affinity(const Pool &b, int i, const Cell &z, int op) {
    int tag = i;
    if (op & SHUFFLE) {
        U rest = b.alive & (~0u << (i + 1));
        tag = lowbit(rest ? rest : b.alive);
    }
    return op & FLAT ? 4 : 8 - bits8(b.c[tag].tag ^ z.rec);
}
FN void delete_cell(Pool &b, int j, Frame &f) {
    for (U m = b.alive; m; m &= m - 1) {
        int i = lowbit(m);
        for (auto &e : b.c[i].e)
            if (e.id && (i == j || e.id == j + 1)) {
                b.edges--;
                e = Link{};
            }
    }
    b.alive ^= 1u << j;
    b.n--;
    b.c[j] = Cell{};
    f.removed = j + 1;
}
FN void upkeep(Pool &b, const I *g, int op, Frame &f) {
    if (op & LONE)
        return;
    int i = b.cursor;
    b.cursor = (i + 1) % CAP;
    if (!(b.alive >> i & 1))
        return;
    Cell &z = b.c[i];
    if (i && i != b.driver && !(op & KEEP_CELL) && int(b.age) - z.last > 96 &&
        g[101] + (b.age - z.last) / 32 - z.visits > 20) {
        delete_cell(b, i, f);
        return;
    }
    if (!(op & KEEP_EDGE)) {
        for (auto &e : z.e)
            if (e.id) {
                if (e.idle >= 3 && int(e.idle) - e.w + g[102] > 8) {
                    e = Link{};
                    b.edges--;
                    f.snip++;
                } else if (e.idle < 255)
                    e.idle++;
            }
    }
    if (!(op & (NODIFF | MEAN)) && z.visits) {
        int k = (b.age / CAP) % 6;
        int v = dot6(g + 8 * k, z.r) + g[8 * k + 7] * z.stress;
        if (v > 96 || v < -96) {
            z.r[k] = clip8(z.r[k] + (v > 0 ? 1 : -1), -32, 32);
            express(z, g, i == 0);
        }
    }
}
FN void flatten(Pool &b, const I *g) {
    if (b.folded)
        return;
    int sums[6]{};
    for (U m = b.alive; m; m &= m - 1)
        for (int j = 0; j < 6; j++)
            sums[j] += b.c[lowbit(m)].r[j];
    for (U m = b.alive; m; m &= m - 1) {
        int i = lowbit(m);
        Cell &u = b.c[i];
        for (int j = 0; j < 6; j++)
            u.r[j] = sums[j] / b.n;
        express(u, g, true);
    }
    b.folded = 1;
}
FN int select(Pool &b, const I *g, int x, U coin, int op, Frame &f) {
    if (!b.ready) {
        b.ready = 1;
        b.c[0].skin = x;
        express(b.c[0], g, true);
    }
    if (op & LONE)
        return b.driver;
    upkeep(b, g, op, f);
    int win = 0, top = -10000, near = 9;
    for (U m = b.alive; m; m &= m - 1) {
        int i = lowbit(m);
        Cell &z = b.c[i];
        int d = bits8(x ^ z.skin);
        if (d < near)
            near = d;
        if (!z.motor)
            continue;
        int s = (10 - 3 * d) * z.sense + z.motor - z.stress;
        if (s > top) {
            top = s;
            win = i;
        }
    }
    Cell &z = b.c[win];
    int grow = g[96] + (near ? g[97] : 0) + g[98] * z.stress / 8 + g[99] * b.n / 16 +
               g[100] * clip8(b.cash / 12000, 0, 16) / 8;
    if ((near || z.stress >= 8) && b.n < CAP && grow > 0 && !(op & STOP)) {
        f.milk = b.yolk < 480 ? b.yolk : 480;
        b.yolk -= f.milk;
        f.build = 480 - f.milk;
        if (!pay(b, f, f.build, 2))
            return win;
        int j = lowbit(~b.alive);
        Cell &q = b.c[j];
        q.skin = x;
        q.last = b.age;
        if (op & (MEAN | NODIFF)) {
            for (int k = 0; k < 6; k++)
                q.r[k] = z.r[k];
        } else {
#pragma unroll
            for (int k = 0; k < 6; k++) {
                int a = dot6(g + 8 * k, z.r) / 32 + g[8 * k + 7] * ((x >> k) & 1 ? 1 : -1) / 2 +
                        int(coin >> (k * 4) & 3) - 1;
                q.r[k] = clip8(z.r[k] + a, -32, 32);
                z.r[k] = clip8(z.r[k] - a / 2, -32, 32);
            }
        }
        express(z, g, win == 0 || bool(op & (MEAN | NODIFF)));
        express(q, g, op & (MEAN | NODIFF));
        b.n++;
        b.alive |= 1u << j;
        f.child = j + 1;
        if (q.motor)
            win = j;
        else if (!z.motor)
            win = 0;
    }
    return win;
}
FN void wire(Pool &b, int win, const I *g, int op, Frame &f, U coin) {
    if (op & (FREEZE | LONE | OFF))
        return;
    Cell &z = b.c[win];
    U choices = b.alive & ~(1u << win);
    int slot = -1, least = 10000;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        Link &e = z.e[j];
        if (e.id)
            choices &= ~(1u << (e.id - 1));
        int quality = e.id ? int(e.w) - e.idle : -512;
        if (quality < least) {
            least = quality;
            slot = j;
        }
    }
    if (!choices || (least >= 0 && g[105] + least > 6))
        return;
    int best = -1, who = -1, aff = 0;
    for (U m = choices; m; m &= m - 1) {
        int i = lowbit(m);
        const auto &p = b.c[i];
        if (!emitting(b, p, op))
            continue;
        int chem = affinity(b, i, z, op);
        int v = chem * 32 + int((coin + i * 11) & 15);
        if (v > best) {
            best = v;
            who = i;
            aff = chem;
        }
    }
    if (who < 0 || 16 * (aff - 4) + g[103] + z.stress / 2 < 0)
        return;
    f.wire = 60;
    if (!pay(b, f, 60, 3))
        return;
    Link &e = z.e[slot];
    b.edges += !e.id;
    e = Link{};
    e.id = who + 1;
    e.w = 8;
    f.bound = slot + 1;
}
// The four projections have learned masks and place values. No action is a genetic output.
FN int activate(const Pool &b, int win, const I *g, int op, Frame &f) {
    if (op & (OFF | LONE))
        return 0;
    const Cell &z = b.c[win];
    int avail = 0, lead = 0, top = -1, quiet = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const Link &e = z.e[j];
        if (!e.id)
            continue;
        auto &p = b.c[e.id - 1];
        if (!emitting(b, p, op))
            continue;
        int a = affinity(b, e.id - 1, z, op);
        if (16 * (a - 4) + int(e.w) - 8 + g[104] < 0)
            continue;
        avail |= 1 << j;
        if (!p.motor)
            quiet |= 1 << j;
        int strength = a * 32 + e.w;
        if (strength > top) {
            lead = 1 << j;
            top = strength;
        }
    }
    f.seen = avail;
    int active = (op & ONE) ? lead : avail;
    f.mask = active;
    f.quiet = active & quiet;
    f.dual = bits8(active) >= 2;
    if (!active)
        return 0;
    int projected = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        if (active >> j & 1) {
            const Cell &s = b.c[z.e[j].id - 1];
            f.origin[j] = s.wrote;
            int v = bits8(s.code & B(g[112 + j])) & 1;
            f.signals[j] = 1 + v;
            projected += v * (1 + (B(g[116 + j]) & 1));
        }
    f.ctx = (op & POOL_CTX) ? 0 : 1 + (projected & 3);
    return f.ctx;
}
// Valuations in 8-tick quanta. A step pays every physical charge exactly once.
// Nonterminal credit is assigned only upon observing the next effective cell and bank.
FN int nearest(int v, int base) { return v >= 0 ? (v + base / 2) / base : -((-v + base / 2) / base); }
FN void commit(Pool &b, const I *g, int v, Frame &f, int bit) {
    Cell &source = b.c[b.driver];
    int16_t &slot = source.q[b.prior_ctx][b.prior_a];
    int goal = clip8(nearest(8 * b.delta + b.discount * v, 64), -32767, 32767);
    int diff = goal - int(slot), rate = clip8(11 + g[109] / 5, 1, 16);
    int inc = nearest(diff * rate, 16);
    if (!inc)
        inc = (diff > 0) - (diff < 0);
    slot += inc;
    source.stress = (3 * int(source.stress) + clip8(-diff / 60, 0, 32)) / 4;
    f.changed += inc;
    f.goal = goal;
    f.paidtd |= bit;
    b.pending = 0;
    b.delta = 0;
    b.prior_ctx = 0;
    b.prior_a = 0;
    b.discount = 0;
}
FN int choose(const Cell &z, int ctx, const I *g, U coin) {
    int chosen = 0, best = -2000000;
#pragma unroll
    for (int i = 0; i < 6; i++) {
        int bonus = ((z.tries[ctx] >> i) & 1) ? 0 : clip8(g[106], 0, 48) * 8;
        int score = (int(z.q[ctx][i]) + bonus) * 32 + int((coin >> (5 * i)) & 31);
        if (score > best) {
            chosen = i;
            best = score;
        }
    }
    return chosen;
}
FN void begin(Pool &b, const DNA &d, int x, U u, int op, Frame &f) {
    if (b.cash <= 0)
        return;
    const I *g = d.d;
    f.t = ++b.age;
    f.pre = b.cash;
    f.old = b.n;
    f.edges = b.edges;
    if (b.age > 128)
        b.yolk = 0;
    f.base = 96 + 4 * b.n + b.edges;
    if (!pay(b, f, f.base, 1))
        return;
    if (op & MEAN)
        flatten(b, g);
    if (x < 0)
        return;
    f.x = x + 1;
    f.coin = int(u);
    int k = select(b, g, x, u, op, f);
    if (f.died)
        return;
    wire(b, k, g, op, f, u);
    if (f.died)
        return;
    int ctx = activate(b, k, g, op, f);
    Cell &z = b.c[k];
    if (b.pending) {
        int v = z.q[ctx][1];
#pragma unroll
        for (int j = 2; j < 6; j++)
            if (v < z.q[ctx][j])
                v = z.q[ctx][j];
        f.nextval = b.discount ? v : 0;
        commit(b, g, v, f, 1);
    }
    int a = choose(z, ctx, g, u);
    f.move = a ? 192 : 48;
    if (!pay(b, f, f.move, 4))
        return;
    b.driver = k;
    f.a = a + 1;
    f.work = k + 1;
}
FN void learn(Pool &b, const DNA &d, int op, Frame &f) {
    if (!f.a)
        return;
    b.cash += f.y;
    if (b.cash <= 0) {
        f.died = 5;
        return;
    }
    const I *g = d.d;
    int k = b.driver, a = f.a - 1;
    Cell &z = b.c[k];
    z.last = b.age;
    if (z.visits < 255)
        z.visits++;
    z.tries[f.ctx] |= 1 << a;
    if (f.h != EMPTY) {
        b.pending = 1;
        b.delta = f.y - f.cost;
        b.prior_ctx = f.ctx;
        b.prior_a = a;
        b.discount = op & NO_BOOT ? 0 : clip8(44 + g[107], 0, 63);
        if (f.home)
            commit(b, g, 0, f, 2);
#pragma unroll
        for (int j = 0; j < 4; j++)
            if ((f.mask >> j) & 1) {
                auto &e = z.e[j];
                e.w = clip8(e.w + (f.y > 0) - (f.y < 0), 1, 31);
                e.idle = 0;
            }
    }
    if ((f.h == ADVANCE || f.h == FOOD || f.h == EMPTY) && !(op & LONE)) {
        for (U m = b.alive; m; m &= m - 1) {
            int i = lowbit(m);
            Cell &p = b.c[i];
            if (i != k && p.motor)
                continue;
            int gap = bits8(p.skin ^ (f.x - 1));
            if (!p.motor && gap)
                continue;
            if (int(p.write) + g[110] < gap * 4)
                continue;
            if (!p.motor && p.wrote && b.age - p.wrote <= width(p) && p.write < p.hold)
                continue;
            p.wrote = b.age;
            p.code = f.x - 1;
            if (!p.motor) {
                f.quietwrite++;
                p.last = b.age;
            }
        }
    }
}
} // namespace fast
