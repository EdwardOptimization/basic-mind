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
FN int width(const Cell &z, int op = 0) { return 2 + z.hold * z.hold / 8; }
FN bool emitting(const Pool &b, const Cell &z, int op) {
    return z.wrote && b.age - z.wrote <= width(z, op) && (!(op & MUTE) || z.motor);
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
    int win = 0, top = -10000, near = 9, silent_match = 0;
    for (U m = b.alive; m; m &= m - 1) {
        int i = lowbit(m);
        Cell &z = b.c[i];
        int d = bits8(x ^ z.skin);
        if (!z.motor) {
            silent_match |= d == 0;
            continue;
        }
        if (d < near)
            near = d;
        int s = (10 - 3 * d) * z.sense + z.motor - z.stress;
        if (s > top) {
            top = s;
            win = i;
        }
    }
    Cell &z = b.c[win];
    f.uncovered = silent_match && near > 0;
    if (op & ALL_NEAR && silent_match)
        near = 0;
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
    // A conducting bond retains its physical spine and hence its learned address.
    Link &e = z.e[slot];
    if (!(op & UNSTABLE) && e.id && emitting(b, b.c[e.id - 1], op) &&
        16 * (affinity(b, e.id - 1, z, op) - 4) + int(e.w) - 8 + g[104] >= 0) {
        f.guarded = 1;
        return;
    }
    f.wire = 60;
    if (!pay(b, f, 60, 3))
        return;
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
FN int value(const Cell &z, int ctx, int a) { return int(z.q_base[a]) + (ctx ? z.dq[ctx - 1][a] : 0); }
// Project a scalar innovation onto a shared intercept and a zero-sum contrast.
// Before clipping, selected Q moves by inc, each other context by inc-4*r.
// Saturation shrinks the *one common* r so the four residuals always sum to zero.
FN int move_value(Cell &z, int ctx, int a, int inc) {
    int r = 0;
    if (ctx) {
        // Limit cross-context transfer if other rows already predict the target or lie past it.
        int desired = int(z.dq[ctx - 1][a]) + inc;
        int cross = inc / 3;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int room = desired - z.dq[i][a];
            cross = (inc > 0) ? clip8(room, 0, cross) : clip8(room, cross, 0);
        }
        r = nearest(inc - cross, 4);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int x = z.dq[i][a];
            if (i == ctx - 1)
                r = clip8(r, (-16383 - x) / 3, (16383 - x) / 3);
            else
                r = clip8(r, x - 16383, x + 16383);
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
            z.dq[i][a] += (i == ctx - 1 ? 3 : -1) * r;
    }
    int old = z.q_base[a];
    z.q_base[a] = clip8(old + inc - 3 * r, -32767, 32767);
    return z.q_base[a] - old + 3 * r;
}
FN void commit(Pool &b, const I *g, int v, Frame &f, int bit, int op) {
    Cell &source = b.c[b.driver];
    int goal = clip8(nearest(8 * b.delta + b.discount * v, 64), -32767, 32767);
    int old = value(source, b.prior_ctx, b.prior_a);
    int diff = goal - old, rate = clip8(11 + g[109] / 5, 1, 16);
    int inc = nearest(diff * rate, 16);
    if (!inc)
        inc = (diff > 0) - (diff < 0);
    if (bit == 2) {
        // Direct loss is not a loan against an optimistic next room.
        if (f.pain_bound)
            inc = diff;
        else if (!(op & (NO_RELAX | ECHO)) && (f.h == BUMP || f.h == REBOUND))
            inc = clip8(goal + (old < 0 ? old : 0), -32767, 0) - old;
    }
    if (b.pending == 2) {
        b.probe = 1;
        b.via = b.driver;
        b.door = b.prior_a;
        b.bank = b.prior_ctx;
        b.surface = b.prior_x;
        b.before = old;
        b.debit = b.delta;
    }
    source.stress = (3 * int(source.stress) + clip8(-diff / 60, 0, 32)) / 4;
    f.changed += move_value(source, b.prior_ctx, b.prior_a, inc);
    f.goal = goal;
    f.paidtd |= bit;
    b.pending = b.delta = b.prior_ctx = b.prior_a = b.discount = b.prior_x = 0;
}
// A rebound may also be a long ejection. Require the same *observed* surface
// on the following input. Resolve before pruning, choice or any further learning.
FN void closure(Pool &b, int x, int op, Frame &f) {
    if (b.probe == 2 && x == b.surface && !(op & ECHO) && (!(op & POOL_CTX) || !b.bank)) {
        Cell &e = b.c[b.via];
        int goal = clip8((b.before < 0 ? b.before : 0) + nearest(b.debit, 8), -32767, 0);
        f.loop = 1;
        int old = value(e, b.bank, b.door);
        f.changed += move_value(e, b.bank, b.door, goal - old);
    }
    b.probe = b.via = b.door = b.bank = b.surface = 0;
    b.debit = b.before = 0;
}
FN int choose(const Cell &z, int ctx, const I *g, U coin) {
    int chosen = 0, best = -2000000;
#pragma unroll
    for (int i = 0; i < 6; i++) {
        int bonus = ((z.tries_base >> i) & 1) ? 0 : clip8(g[106], 0, 48) * 8;
        int q = value(z, ctx, i), tie = int((coin >> (5 * i)) & 31);
        int score = (q + bonus) * 32 + tie;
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
    if (b.probe)
        closure(b, x, op, f);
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
        int v = value(z, ctx, 1);
#pragma unroll
        for (int j = 2; j < 6; j++)
            if (v < value(z, ctx, j))
                v = value(z, ctx, j);
        f.nextval = b.discount ? v : 0;
        commit(b, g, v, f, 1, op);
    }
    if (ctx) {
#pragma unroll
        for (int i = 0; i < 6; i++)
            f.residual |= z.dq[ctx - 1][i] != 0;
    }
    int a = choose(z, ctx, g, u);
    f.move = a ? 192 : 48;
    if (!pay(b, f, f.move, 4))
        return;
    b.driver = k;
    f.a = a + 1;
    f.work = k + 1;
}
// Random-scan relaxation. Sample only an unchosen column, with no added clock or state.
// Relax a negative effective value in its own coordinate. A change of +4h
// is exactly expressed as +h to the shared mean, +3h here and -h elsewhere.
// The three other effective valuations stay invariant, even at saturation.
FN void rest(Cell &z, const I *g, int op, Frame &f) {
    int rate = clip8(48 + g[111], 0, 96);
    if (!rate || (op & NO_RELAX))
        return;
    int j = U(f.coin) % 5;
    j += j >= f.a - 1;
    int row = (op & POOL_CTX) ? 0 : f.ctx;
    int q = value(z, row, j);
    if (q >= 0)
        return;
    int inc = (-q * rate + 255) >> 8;
    if (!row) {
        z.q_base[j] += inc;
        f.relaxed = inc;
        return;
    }
    int h = (inc + 3) >> 2;
    h = clip8(h, 0, (-q) >> 2);
    h = clip8(h, 0, 32767 - z.q_base[j]);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int y = z.dq[k][j];
        h = clip8(h, 0, k == row - 1 ? (16383 - y) / 3 : 16383 + y);
    }
    z.q_base[j] += h;
#pragma unroll
    for (int k = 0; k < 4; k++)
        z.dq[k][j] += k == row - 1 ? 3 * h : -h;
    f.relaxed = h * 4;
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
    z.tries_base |= 1 << a;
    if (b.probe == 1) {
        if (f.h == REBOUND && !(op & ECHO) && !f.home) {
            b.probe = 2;
            b.debit += f.y - f.cost;
        } else
            b.probe = b.via = b.door = b.bank = b.surface = b.debit = b.before = 0;
    }
    if (f.h != EMPTY) {
        b.pending = f.h == ADVANCE && !f.home && !(op & ECHO) ? 2 : 1;
        b.prior_x = f.x - 1;
        b.delta = f.y - f.cost;
        b.prior_ctx = f.ctx;
        b.prior_a = a;
        b.discount = op & NO_BOOT ? 0 : clip8(44 + g[107], 0, 63);
        rest(z, g, op, f);
        f.pain_bound = f.y < 0 && !(op & UNBOUNDED);
        if (f.pain_bound || f.home || (!(op & ECHO) && (f.h == REBOUND || f.h == BUMP)))
            commit(b, g, 0, f, 2, op);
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
            int margin = p.write + int(g[110]);
            if (p.motor) {
                if (margin < gap * 4)
                    continue;
            } else {
                // Spatial tuning governs admission, never eviction within the refractory window.
                if (margin < 0 || margin + int(g[108]) / 4 < gap * (3 + p.sense / 4))
                    continue;
                if (!(op & UNHOLD) && p.wrote && b.age - p.wrote <= width(p, op)) {
                    ++f.protected_latch;
                    continue;
                }
                f.broad += gap > 0;
            }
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
