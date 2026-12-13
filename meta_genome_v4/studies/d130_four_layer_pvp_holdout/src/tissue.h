#pragma once
#include "util.h"
namespace mg4 {
// Shared, saturating 16 -> 4 -> 12 local program with direct paths.
enum Head { FORK, CUT, REVIVE, CONNECT, COPY, ALPHA, SEEK, JITTER, CAUTION, PLAN, RETURN, IMPACT };
struct Votes {
    U x[5];
    M4 void read(const Tissue &b, const DNA &g, const Cell &z, int missing, int policy) {
        int impulse = (!(policy & (UNWIRE | LONE)) && z.wire) ? b.pool[z.wire - 1].pulse : 0;
        x[0] = code(16, 16 * missing, z.strain, low(32, (int(b.age) - z.touched) / 8));
        x[1] = code(low(32, b.energy / 2700), b.size * 32 / CAP, (b.yolk > 0) * 16, low(32, z.visits));
        x[2] = code(z.yield / 4, z.pulse / 4, b.mood / 4, b.ache / 4);
        x[3] = code(impulse / 4, 16 * int(z.peer != 0), z.asym, 16 * int(b.trace != 0));
        U h = 0;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int total = 0;
#pragma unroll
            for (int j = 0; j < 4; j++)
                total = dot(four(g.w + 16 * u + 4 * j), x[j], total);
            h |= U(Byte(bound(total / 16, -24, 24))) << (8 * u);
        }
        x[4] = h;
    }
    M4 int operator()(const DNA &g, int head) const {
        int d = 0;
#pragma unroll
        for (int i = 0; i < 5; i++)
            d = dot(four(g.w + 64 + 20 * head + 4 * i), x[i], d);
        return bound(d / 16, -96, 96);
    }
};
M4 void conceive(Tissue &b, int dry) {
    b.energy = START;
    b.yolk = dry ? 0 : YOLK;
    b.size = b.live = b.last = 1;
}
M4 Cell &cell(Tissue &b, int i) {
    return b.pool[i - 1];
}
M4 int slide(int q, int to, int a) {
    int d = (to - q) * a;
    return q + (d + (d > 0 ? 15 : d < 0 ? -15 : 0)) / 16;
}
M4 void reclaim(Tissue &b, int k) {
    Cell &z = cell(b, k);
    if (b.root[z.skin] == k)
        b.root[z.skin] = z.peer;
    Bits alive = b.live & ~(Bits(1) << (k - 1));
    b.live = alive;
    while (alive) {
        Cell &n = cell(b, first(alive));
        if (n.wire == k)
            n.wire = 0;
        if (n.peer == k)
            n.peer = z.peer;
        alive &= alive - 1;
    }
    z = Cell{};
    --b.size;
}
// One local idle cell gets time on the shared maintenance bus per decision.
M4 void survey(Tissue &b, const DNA &g, int x, int policy, int *f) {
    if (b.size <= 1 || (policy & (NO_PRUNE | LONE)))
        return;
    Bits candidates = b.live & (~Bits(0) << b.cursor);
    int i = first(candidates ? candidates : b.live);
    b.cursor = i;
    Cell &z = cell(b, i);
    if (i == b.last || i == b.trace || i == b.root[x] || z.touched + 2 >= b.age)
        return;
    Votes v;
    v.read(b, g, z, 0, policy);
    if ((f[TRIMVOTE] = v(g, CUT)) > 0) {
        reclaim(b, i);
        f[RECYCLE] = i;
    }
}
M4 int divide(Tissue &b, int parent, int x, int share, int link, U coin, int *f) {
    Cell &z = cell(b, parent);
    int index = first(~b.live);
    Cell &q = cell(b, index);
    bool same = z.skin == x;
    q.skin = x;
    q.peer = b.root[x];
    q.wire = link ? parent : 0;
    q.asym = (int((coin >> 17) % 15) + 1) * ((coin & 1) ? 1 : -1);
    z.asym = -q.asym;
    z.strain /= 2;
#pragma unroll
    for (int j = 0; j < 6; j++) {
        q.q[j] = z.q[j] * share / 16;
        q.fear[j] = z.fear[j] * share / 16;
        if (same) {
            q.to[j] = z.to[j];
            q.conf[j] = z.conf[j];
        }
    }
    b.root[x] = index;
    b.live |= Bits(1) << (index - 1);
    b.size++;
    f[BABY] = index;
    f[MOTHER] = same ? -parent : parent;
    f[HOOK] = q.wire;
    return index;
}
// Rolling front of a sibling chain. No external phase or reset bit.
M4 int wake(Tissue &b, int i) {
    Cell &z = cell(b, i);
    int a = z.peer;
    int end = a;
    while (cell(b, end).peer)
        end = cell(b, end).peer;
    cell(b, end).peer = i;
    z.peer = 0;
    b.root[z.skin] = a;
    z.strain /= 2;
    cell(b, a).strain /= 2;
    return a;
}
M4 int recruit(Tissue &b, const DNA &g, Sensation s, int policy, int *f) {
    int x = s.texture;
    if (!b.ready) {
        cell(b, 1).skin = x;
        b.root[x] = 1;
        b.ready = 1;
    }
    if (policy & LONE)
        return b.last;
    survey(b, g, x, policy, f);
    int known = b.root[x], i = known ? known : b.last;
    Cell &z = cell(b, i);
    if (!known || z.strain >= 8) {
        Votes v;
        v.read(b, g, z, !known, policy);
        if (known && z.peer && v(g, REVIVE) > 0)
            return f[WOKE] = wake(b, i);
        f[NEWVOTE] = v(g, FORK);
        if (f[NEWVOTE] > 0 && b.size < CAP && !(policy & STOP_SPLIT)) {
            f[EMBRYO] = low(b.yolk, TAX);
            f[CHARGE] = TAX - f[EMBRYO];
            b.yolk -= f[EMBRYO];
            b.energy -= f[CHARGE];
            if (b.energy <= 0) {
                f[DIED] = 2;
                return 0;
            }
            return divide(b, i, x, bound(4 + v(g, COPY) / 3, 0, 16),
                          !(policy & UNWIRE) && v(g, CONNECT) > 0, s.coin, f);
        }
    }
    return i;
}
M4 int start(Tissue &b, int t, int *f) {
    f[TIME] = t + 1;
    f[CASH] = b.energy;
    f[Y0] = b.yolk;
    if (b.age >= TERM)
        b.yolk = 0;
    b.age++;
    f[COUNT0] = b.size;
    b.energy -= BASE + b.size;
    f[THEN] = b.energy;
    if (b.energy <= 0)
        f[DIED] = 1;
    return f[DIED];
}
M4 void choose(Tissue &b, const DNA &g, Sensation s, int policy, int *f) {
    f[TOKEN] = s.texture;
    f[COIN] = int(s.coin);
    f[PRE] = b.trace;
    int k = recruit(b, g, s, policy, f);
    if (!k)
        return;
    Cell &z = cell(b, k);
    f[ACTIVE] = k;
    Votes v;
    v.read(b, g, z, z.skin != s.texture, policy);
    if (!(policy & (LONE | UNWIRE)) && b.trace && b.trace != k && v(g, CONNECT) > 0 && z.wire != b.trace) {
        f[HOOK] = z.wire = b.trace;
    }
    int upstream = (!(policy & (LONE | UNWIRE)) && z.wire) ? cell(b, z.wire).pulse : 0;
    f[MESSAGE] = upstream;
    f[PULSE] = z.pulse;
    f[TENSION] = z.strain;
    f[AFTER] = bound(10 + v(g, ALPHA) / 4, 1, 16);
    f[GUIDE] = bound(v(g, RETURN), 0, 32);
    f[AIM] = bound(20 + v(g, IMPACT), 1, 72);
    int bonus = bound(14 + v(g, SEEK), -32, 96);
    int jitter = bound(6 + v(g, JITTER) / 3, 0, 48);
    int guard = bound(16 + v(g, CAUTION) / 2, 0, 64);
    int plan = (policy & (NO_PLAN | LONE)) ? 0 : bound(v(g, PLAN), 0, 64);
    int raw = -10000000, peak = raw;
    int pre = 0, pick = 0;
#pragma unroll
    for (int i = 0; i < 6; i++) {
        U coin = mix(s.coin + 0x9123b007u * U(i + 1));
        int drive =
            (z.attempts[i] == 0 ? bonus : 0) + int(z.q[i]) * (32 + bound(upstream / 8, -12, 12)) / 32;
        drive -= z.fear[i] * guard / 16;
        drive += (int(coin % 33) - 16) * jitter / 16;
        int tie = int(coin >> 24);
        int a = drive * 256 + tie;
        if (a > raw) {
            pre = i;
            raw = a;
        }
        int diff = 0;
        int j = z.conf[i] ? b.root[z.to[i]] : 0;
        if (j && j != k) {
            f[POSSIBLE] |= 1 << i;
            if (plan > 0) {
                f[READSET] |= 1 << i;
                if (!(policy & BILL_ONLY))
                    diff = cell(b, j).yield * plan / 24;
            }
        }
        int u = a + 256 * diff;
        if (u > peak) {
            peak = u;
            pick = i;
            f[ADJ] = diff;
        }
    }
    f[BEFORE] = pre;
    f[BET] = pick;
    f[READS] = pop(f[READSET]);
    f[BURDEN] = READ * f[READS];
    b.energy -= f[BURDEN];
    if (b.energy <= 0) {
        f[DIED] = 3;
        return;
    }
    f[DRIVE] = pick ? 48 : 12;
    b.energy -= f[DRIVE];
    if (b.energy <= 0) {
        f[DIED] = 4;
        return;
    }
    f[ACT] = pick + 1;
    z.touched = b.age;
    z.visits = low(255, z.visits + 1);
    z.attempts[pick] = low(255, z.attempts[pick] + 1);
    b.last = k;
}
M4 int put(Cell &z, int a, int target, int alpha) {
    int q = z.q[a];
    int r = slide(q, target, alpha);
    z.q[a] = r;
    return r - q;
}
M4 void experience(Tissue &b, Outcome o, int policy, int *f) {
    f[OUT] = o.type;
    f[NEXT] = o.next;
    f[NET] = o.net;
    b.energy += o.net;
    if (b.energy <= 0) {
        f[DIED] = 5;
        return;
    }
    Cell &z = cell(b, b.last);
    int a = f[ACT] - 1;
    int q = z.q[a];
    int fb = o.type;
    b.ache /= 2;
    if (fb == SHIFT) {
        if (z.conf[a]) {
            f[FORWARD] = 1;
            f[HIT] = (z.to[a] == o.next);
        }
        z.conf[a] = z.to[a] == o.next ? low(15, z.conf[a] + 1) : 1;
        z.to[a] = o.next;
        z.pulse = q;
        b.trace = b.last;
        b.move = a;
    } else if (fb == EMPTY) {
        // Censored plate. It never sets a calorie target, penalty or wrong successor.
        b.trace = 0;
    } else {
        int strength = f[AIM];
        int target = fb == MEAL      ? low(112, o.net / CAL)
                     : fb == HARM    ? -100
                     : fb == REBOUND ? -low(96, 2 * strength)
                                     : -strength;
        int damage = fb == HARM ? 112 : 0;
        b.ache = high(b.ache, damage);
        f[TARGET] = target;
        f[EFFECT] = put(z, a, target, f[AFTER]);
        z.fear[a] = slide(z.fear[a], damage, f[AFTER]);
        z.pulse = target;
        b.mood = slide(b.mood, target, 5);
        int surprise = high(0, q - target);
        z.strain = bound(z.strain * 3 / 4 + surprise / 8, 0, 48);
        if (fb != STALL || target > z.yield || z.yield <= 0)
            z.yield = slide(z.yield, target, fb == STALL ? 3 : f[AFTER]);
        if (fb != STALL) {
            if (b.trace && !(policy & (UNWIRE | LONE)) && z.wire == b.trace && f[GUIDE]) {
                f[TRACEBACK] = b.trace;
                Cell &p = cell(b, b.trace);
                int price = bound((f[AFTER] * f[GUIDE] + 15) / 32, 1, 16);
                f[SPREAD] = put(p, b.move, target, price);
                p.strain = bound(p.strain * 3 / 4 + high(0, int(p.pulse) - target) / 8, 0, 48);
                p.pulse = target;
            }
            b.trace = 0;
        }
    }
    f[NEWSCORE] = z.q[a];
    f[NEWFEAR] = z.fear[a];
    f[INTEGER] = int(z.q[a] != q || f[SPREAD] != 0);
}
} // namespace mg4
