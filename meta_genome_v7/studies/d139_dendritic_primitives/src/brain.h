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
    z.sense = clip7(16 + dot6(g + 48, z.r) / 32, 1, 32);
    z.hold = clip7(16 + dot6(g + 56, z.r) / 32, 0, 32);
    z.motor = clip7(12 + dot6(g + 64, z.r) / 16, root ? 1 : 0, 32);
    z.write = clip7(16 + dot6(g + 72, z.r) / 32, 0, 32);
    z.tag = B(g[80] + dot6(g + 81, z.r) / 8);
    z.rec = B(g[88] + dot6(g + 89, z.r) / 8);
}
FN int affinity(const Pool &b, int i, const Cell &z, int op) {
    int tag = i;
    if (op & SHUFFLE) {
        U rest = b.alive & (~0u << (i + 1));
        tag = lowbit(rest ? rest : b.alive);
    }
    return op & FLAT ? 4 : 8 - bits7(b.c[tag].tag ^ z.rec);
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
        int k = (b.age / 24) % 6;
        int v = dot6(g + 8 * k, z.r) + g[8 * k + 7] * z.stress;
        if (v > 96 || v < -96) {
            z.r[k] = clip7(z.r[k] + (v > 0 ? 1 : -1), -32, 32);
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
        int d = bits7(x ^ z.skin);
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
               g[100] * clip7(b.cash / 12000, 0, 16) / 8;
    if ((near || z.stress >= 8) && b.n < CAP && grow > 0 && !(op & STOP)) {
        f.milk = b.yolk < 480 ? b.yolk : 480;
        b.yolk -= f.milk;
        f.build = 480 - f.milk;
        if (!pay(b, f, f.build, 2))
            return win;
        int j = lowbit(~b.alive);
        Cell &q = b.c[j];
        q.skin = x;
        q.last = q.born = b.age;
        if (op & (MEAN | NODIFF)) {
            for (int k = 0; k < 6; k++)
                q.r[k] = z.r[k];
        } else {
#pragma unroll
            for (int k = 0; k < 6; k++) {
                int a = dot6(g + 8 * k, z.r) / 32 + g[8 * k + 7] * ((x >> k) & 1 ? 1 : -1) / 2 +
                        int(coin >> (k * 4) & 3) - 1;
                q.r[k] = clip7(z.r[k] + a, -32, 32);
                z.r[k] = clip7(z.r[k] - a / 2, -32, 32);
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
// Signed masked projections in four independent input lanes.
FN int activate(const Pool &b, int win, const I *g, int op, Frame &f) {
    if (op & (OFF | LONE))
        return 0;
    const Cell &z = b.c[win];
    int mask = 0, top = -1, leader = 0, quiet = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        auto &e = z.e[j];
        if (!e.id)
            continue;
        auto &p = b.c[e.id - 1];
        if (!emitting(b, p, op))
            continue;
        int aff = affinity(b, e.id - 1, z, op);
        if (16 * (aff - 4) + int(e.w) - 8 + g[104] < 0)
            continue;
        int str = aff * 32 + e.w;
        mask |= 1 << j;
        if (!p.motor)
            quiet |= 1 << j;
        if (str > top) {
            leader = 1 << j;
            top = str;
        }
    }
    f.seen = mask;
    if (op & ONE)
        mask = leader;
    f.mask = mask;
    f.quiet = mask & quiet;
    f.dual = bits7(mask) >= 2;
    if (!mask)
        return 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        if (mask >> j & 1) {
            const Link &e = z.e[j];
            const Cell &p = b.c[e.id - 1];
            int aff = affinity(b, e.id - 1, z, op);
            f.origin[j] = p.wrote;
            int sign = bits7(p.code & B(g[112 + j])) & 1 ? 1 : -1;
            f.signals[j] = sign * (2 + aff * 2) + p.pulse / 16;
        }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int s = g[120 + 8 * k] * 16 + g[125 + 8 * k] * z.r[0] + g[126 + 8 * k] * z.r[1];
#pragma unroll
        for (int j = 0; j < 4; j++)
            s += f.signals[j] * g[121 + 8 * k + j];
        f.hidden[k] = clip7(s / 8, 0, 64);
    }
    return mask;
}
FN int decision(const Pool &b, const Cell &z, U coin, const I *g, Frame &f, int mask) {
    int chosen = 0, best = -100000;
#pragma unroll
    for (int a = 0; a < 6; a++) {
        int score = int(z.q[a]) * z.motor / 16 + ((z.tries >> a & 1) ? 0 : g[106]) +
                    int((coin >> (a * 5)) & 31) * (g[107] + 48) / 128;
        if (mask) {
            int v = 0, m = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                v += g[152 + 4 * a + j] * f.hidden[j];
                if (mask >> j & 1)
                    m += z.e[j].q[a];
            }
            score += v / 32 + (m * (16 + g[108])) / 32;
        }
        if (score > best) {
            best = score;
            chosen = a;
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
    int mask = activate(b, k, g, op, f);
    int a = decision(b, b.c[k], u, g, f, mask);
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
    const I *g = d.d;
    b.cash += f.y;
    if (b.cash <= 0) {
        f.died = 5;
        return;
    }
    int a = f.a - 1, k = f.work - 1, h = f.h;
    auto &z = b.c[k];
    z.last = b.age;
    z.tries |= 1 << a;
    if (z.visits < 255)
        z.visits++;
    int before = z.q[a];
    if (h != EMPTY) {
        int goal = h == FOOD   ? clip7(f.y / CAL, 1, 112)
                   : h == HARM ? clip7(f.y / CAL, -112, -1)
                               : ((op & ZERO) ? 0 : g[176 + h - 1]);
        f.goal = goal;
        int rate = clip7(10 + g[109] / 4, 1, 16);
        int dif = goal - before;
        z.q[a] = before + dif * rate / 16;
        f.changed = z.q[a] - before;
        z.stress = clip7((int(z.stress) * 3 + clip7(-dif / 2, 0, 32)) / 4, 0, 32);
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (f.mask >> j & 1) {
                Link &e = z.e[j];
                e.q[a] += (goal - e.q[a]) * rate / 16;
                e.w = clip7(e.w + (goal > 0) - (goal < 0), 1, 31);
                e.idle = 0;
            }
    }
    if ((h == ADVANCE || h == FOOD || h == EMPTY) && !(op & LONE)) {
        for (U m = b.alive; m; m &= m - 1) {
            int i = lowbit(m);
            Cell &p = b.c[i];
            if (i != k && p.motor)
                continue;
            int distance = bits7(p.skin ^ (f.x - 1));
            if (!p.motor && distance > 0)
                continue;
            if (int(p.write) + g[110] < distance * 4)
                continue;
            if (!p.motor && p.wrote && b.age - p.wrote <= width(p) && p.write < p.hold)
                continue;
            p.wrote = b.age;
            p.code = f.x - 1;
            p.pulse = before;
            if (!p.motor) {
                f.quietwrite++;
                p.last = b.age;
            }
        }
    }
}
} // namespace fast
