#pragma once
#include "util.h"
namespace mg5 {
// Body-side decisions never inspect a World, a map, a seat, a competition outcome
// other than one's own contact, or the future schedule. All indices start at one.
enum Head {
    FORK,
    CUT,
    REVIVE,
    BIND,
    COPY,
    ALPHA,
    SEEK,
    JITTER,
    CAUTION,
    PLAN,
    RETURN,
    IMPACT,
    MODULATE,
    RELAY,
    SHEAR,
    EXPRESS
};
struct Votes {
    U x[5];
    M5 void read(const Tissue &b, const DNA &g, const Cell &z, int missing) {
        x[0] = code(16, 16 * missing, z.strain, low(32, (int(b.age) - z.touched) / 8));
        x[1] = code(low(32, b.energy / 10800), b.size * 32 / CAP, (b.yolk > 0) * 16, low(32, z.visits));
        x[2] = code(z.yield / 4, z.pulse / 4, b.mood / 4, b.ache / 4);
        x[3] = code(b.axons / 3, 16 * int(z.peer != 0), z.asym, low(32, (int(b.age) - z.born) / 16));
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
    M5 int operator()(const DNA &g, int head) const {
        int d = 0;
#pragma unroll
        for (int i = 0; i < 5; i++)
            d = dot(four(g.w + 64 + 20 * head + 4 * i), x[i], d);
        return bound(d / 16, -96, 96);
    }
};
M5 void conceive(Tissue &b, int dry = 0) {
    b.energy = START;
    b.yolk = dry ? 0 : YOLK;
    b.size = b.live = b.last = 1;
}
M5 Cell &cell(Tissue &b, int k) { return b.pool[k - 1]; }
M5 int slide(int q, int to, int rate) {
    int d = (to - q) * rate;
    return q + (d + (d > 0 ? 15 : d < 0 ? -15 : 0)) / 16;
}
M5 void express(Cell &z, int vote) {
    U profile = mix(code(z.skin, z.asym, vote, z.strain) ^ 0x98adced9u);
    z.ligand = Byte(profile);
    z.receptor = Byte(profile >> 16);
}
M5 void reclaim(Tissue &b, int k, int *f) {
    Cell &z = cell(b, k);
    if (b.root[z.skin] == k)
        b.root[z.skin] = z.peer;
    Bits mask = b.live;
    while (mask) {
        int i = first(mask);
        Cell &other = cell(b, i);
        if (other.peer == k)
            other.peer = z.peer;
#pragma unroll
        for (int j = 0; j < FAN; j++) {
            Edge &p = other.syn[j];
            if (p.source && (i == k || p.source == k)) {
                p = Edge{};
                --b.axons;
                ++f[DROPPED];
            }
        }
        mask &= mask - 1;
    }
    b.live &= ~(Bits(1) << (k - 1));
    z = Cell{};
    --b.size;
}
M5 void survey(Tissue &b, const DNA &g, int x, int policy, int *f) {
    if (b.size <= 1 || (policy & LONE))
        return;
    Bits candidates = b.live & (~Bits(0) << b.cursor);
    int i = first(candidates ? candidates : b.live);
    b.cursor = i;
    f[HARVEST] = i;
    Cell &z = cell(b, i);
    Votes v;
    v.read(b, g, z, 0);
    // First offer the cell a chance to retire. Incident edges are counted
    // separately from independently pruned living-to-living connections.
    if (i != b.last && i != b.trace && i != b.root[x] && z.touched + 2 < b.age) {
        f[TRIMVOTE] = v(g, CUT);
        if (!(policy & (NO_PRUNE | NO_DEATH)) && f[TRIMVOTE] > 0) {
            reclaim(b, i, f);
            f[RECYCLE] = i;
            return;
        }
    }
    int cut = v(g, SHEAR);
#pragma unroll
    for (int j = 0; j < FAN; j++) {
        Edge &p = z.syn[j];
        if (!p.source)
            continue;
        if (p.idle) {
            int fade = low(int(p.strength) - 1, 1 + p.idle / 4);
            p.strength -= fade;
            f[WEAK] += fade;
        }
        p.idle = low(255, p.idle + 1);
        if (!(policy & (NO_PRUNE | NO_TRIM)) && p.idle > 1 && cut + low(48, 4 * p.idle) > p.strength) {
            p = Edge{};
            --b.axons;
            f[SNIP] |= 1 << j;
            ++f[TRIMMED];
        }
    }
}
M5 int divide(Tissue &b, int parent, int x, int share, int chem, U coin, int *f) {
    Cell &z = cell(b, parent);
    int index = first(~b.live);
    Cell &q = cell(b, index);
    bool same = z.skin == x;
    q.skin = x;
    q.born = b.age;
    q.peer = b.root[x];
    q.asym = (int((coin >> 17) % 15) + 1) * ((coin & 1) ? 1 : -1);
    z.asym = -q.asym;
    z.strain /= 2;
    express(q, chem);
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
    ++b.size;
    f[BABY] = index;
    f[MOTHER] = same ? -parent : parent;
    return index;
}
M5 int wake(Tissue &b, int i) {
    Cell &z = cell(b, i);
    int a = z.peer, end = a;
    while (cell(b, end).peer)
        end = cell(b, end).peer;
    cell(b, end).peer = i;
    z.peer = 0;
    b.root[z.skin] = a;
    z.strain /= 2;
    cell(b, a).strain /= 2;
    return a;
}
M5 int recruit(Tissue &b, const DNA &g, Sensation s, int policy, int *f) {
    int x = s.texture;
    if (!b.ready) {
        Cell &z = cell(b, 1);
        z.skin = x;
        b.root[x] = 1;
        b.ready = 1;
        Votes v;
        v.read(b, g, z, 0);
        express(z, v(g, EXPRESS));
    }
    if (policy & LONE)
        return b.last;
    survey(b, g, x, policy, f);
    int known = b.root[x], i = known ? known : b.last;
    Cell &z = cell(b, i);
    if (!known || z.strain >= 8) {
        Votes v;
        v.read(b, g, z, !known);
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
            return divide(b, i, x, bound(4 + v(g, COPY) / 3, 0, 16), v(g, EXPRESS), s.coin, f);
        }
    }
    return i;
}
M5 int start(Tissue &b, int t, int *f) {
    f[TIME] = t + 1;
    f[CASH] = b.energy;
    f[Y0] = b.yolk;
    if (b.age >= TERM)
        b.yolk = 0;
    ++b.age;
    f[COUNT0] = b.size;
    f[EDGES0] = b.axons;
    b.energy -= BASE + 4 * b.size + b.axons;
    f[THEN] = b.energy;
    if (b.energy <= 0)
        f[DIED] = 1;
    return f[DIED];
}
// A short trace exposes only a local chemical encounter, never a direct cue
// to the motor policy. An existing bond must still recognize the emitted tag.
M5 int synapse(Tissue &b, Cell &z, int k, const DNA &g, const Votes &v, int policy, int *f) {
    if ((policy & (NO_EDGE | LONE)) || !b.trace || b.trace == k || b.age - b.sent > 8)
        return 0;
    int src = b.trace;
    Cell &a = cell(b, src);
    int donor = src;
    if (policy & SCRAMBLE) {
        Bits next = b.live & (~Bits(0) << src);
        donor = first(next ? next : b.live);
    }
    int tag = cell(b, donor).ligand ^ a.carry;
    f[ORIGIN] = src;
    f[TRUE_TAG] = a.ligand ^ a.carry;
    f[DONOR] = donor;
    f[TAG] = tag;
    f[RECEPTOR] = z.receptor;
    int liking = (policy & FLAT) ? 4 : 8 - pop(tag ^ z.receptor);
    f[AFFINITY] = liking;
    int slot = 0, fit = 0, hole = 0;
#pragma unroll
    for (int j = 0; j < FAN; ++j) {
        Edge &p = z.syn[j];
        if (p.source)
            ++f[INBOUND];
        if (!p.source && !hole)
            hole = j + 1;
        if (p.source == src) {
            int a2 = (policy & FLAT) ? 8 : 8 - pop(tag ^ p.lock);
            if (a2 >= 7 && a2 > fit) {
                fit = a2;
                slot = j + 1;
            }
        }
    }

    if (!slot && hole) {
        f[GROW] = v(g, BIND) + 4 * (liking - 4) + z.strain / 2 - 2 * (b.age - b.sent - 1);
        if (f[GROW] > 0) {
            f[BINDCOST] = BOND;
            b.energy -= BOND;
            if (b.energy <= 0) {
                f[DIED] = 2;
                return 0;
            }
            slot = hole;
            fit = 8;
            Edge &p = z.syn[slot - 1];
            p.source = src;
            p.lock = tag;
            p.strength = 8 + liking;
            ++b.axons;
            f[HOOK] = slot;
        }
    }
    if (!slot)
        return 0;
    Edge &p = z.syn[slot - 1];
    f[CONTACT] = slot;
    f[POWER] = p.strength;
    int rise = low(32 - p.strength, 1 + (fit == 8));
    p.strength += rise;
    p.idle = 0;
    f[POTENT] = rise;
    if (policy & SILENT)
        return 0;
    f[SPINE] = slot;
    f[HEIGHT] = low(255, a.hops + 1);
    f[MESSAGE] = a.pulse;
    f[GAIN] = bound(16 + v(g, MODULATE), 0, 36);
    f[BLEND] = low(32, f[GAIN] * low(16, int(p.strength)) / 16) * fit / 8;
    f[CASCADE] = (!(policy & NO_RELAY) && v(g, RELAY) > 0);
    f[PLASTIC] = v(g, EXPRESS) > 0;
    f[GUIDE] = bound(v(g, RETURN), 0, 32);
    return slot;
}

M5 void choose(Tissue &b, const DNA &g, Sensation s, int policy, int *f) {
    f[TOKEN] = s.texture;
    f[COIN] = int(s.coin);
    f[PRE] = b.trace;
    int k = recruit(b, g, s, policy, f);
    if (!k)
        return;
    f[ACTIVE] = k;
    Cell &z = cell(b, k);
    Votes v;
    v.read(b, g, z, z.skin != s.texture);
    int syn = synapse(b, z, k, g, v, policy, f);
    if (f[DIED])
        return;
    f[PULSE] = z.pulse;
    f[TENSION] = z.strain;
    f[AFTER] = bound(10 + v(g, ALPHA) / 4, 1, 16);
    f[AIM] = bound(24 + v(g, IMPACT), 1, 80);
    int bonus = bound(18 + v(g, SEEK), -32, 96);
    int jitter = bound(5 + v(g, JITTER) / 3, 0, 48);
    int guard = bound(16 + v(g, CAUTION) / 2, 0, 64);
    int plan = (policy & (NO_PLAN | LONE)) ? 0 : bound(v(g, PLAN), 0, 64);
    int peak = -10000000, raw = peak, blank = peak;
    int pre = 0, pick = 0, firstchoice = 0;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        U coin = mix(s.coin + 0x9123b007u * U(i + 1));
        int personal = int(z.q[i]) + ((z.tried >> i) & 1 ? 0 : bonus);
        int traffic = 0;
        if (syn) {
            int local = z.syn[syn - 1].q[i];
            int prediction = local ? local : bonus;
            traffic = (prediction - personal) * f[BLEND] / 32 + int(z.q[i]) * f[MESSAGE] / 1024;
        }
        int base = personal - z.fear[i] * guard / 16 + (int(coin % 33) - 16) * jitter / 16;
        base = base * 256 + int(coin >> 24);
        int a = base + 256 * traffic;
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
                ++f[READS];
                f[BURDEN] += READ;
                b.energy -= READ;
                if (b.energy <= 0) {
                    f[DIED] = 3;
                    return;
                }
                if (!(policy & BILL_ONLY))
                    diff = cell(b, j).yield * plan / 24;
            }
        }
        if (base + 256 * diff > blank) {
            firstchoice = i;
            blank = base + 256 * diff;
        }
        if (a + 256 * diff > peak) {
            peak = a + 256 * diff;
            pick = i;
            f[ADJ] = diff;
            f[DENDRITE] = traffic;
        }
    }
    f[BEFORE] = pre;
    f[BET] = pick;
    f[FIRSTPICK] = firstchoice;
    f[REDIRECT] = firstchoice != pick;
    f[DRIVE] = pick ? 192 : 48;
    b.energy -= f[DRIVE];
    if (b.energy <= 0) {
        f[DIED] = 4;
        return;
    }
    f[ACT] = pick + 1;
    z.touched = b.age;
    z.visits = low(255, z.visits + 1);
    z.tried |= 1 << pick;
    b.last = k;
}
M5 void experience(Tissue &b, Outcome o, int policy, int *f) {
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
    int q = z.q[a], fb = o.type, rate = f[AFTER], slot = f[SPINE];
    b.ache /= 2;
    if (fb == SHIFT) {
        if (z.conf[a]) {
            f[FORWARD] = 1;
            f[HIT] = z.to[a] == o.next;
        }
        z.conf[a] = z.to[a] == o.next ? low(15, z.conf[a] + 1) : 1;
        z.to[a] = o.next;
        z.pulse = q;
        z.carry = f[CASCADE] ? f[TAG] : 0;
        z.hops = f[CASCADE] ? f[HEIGHT] : 0;
        f[RELEASE] = z.ligand ^ z.carry;
        f[REWIRED] = z.hops;
        b.trace = b.last;
        b.move = a;
        b.sent = b.age;
    } else if (fb == EMPTY) {
        // Censored successful contact. Neither a negative nor an imputed target.
        b.trace = 0;
    } else {
        int goal = fb == MEAL      ? low(112, o.net / CAL)
                   : fb == HARM    ? -100
                   : fb == REBOUND ? -low(96, 2 * f[AIM])
                                   : -f[AIM];
        int pain = fb == HARM ? 112 : 0;
        f[TARGET] = goal;
        z.q[a] = slide(q, goal, rate);
        f[EFFECT] = z.q[a] - q;
        z.conf[a] = 0;
        z.fear[a] = slide(z.fear[a], pain, rate);
        z.pulse = goal;
        b.ache = high(b.ache, pain);
        b.mood = slide(b.mood, goal, 5);
        z.strain = bound(3 * z.strain / 4 + high(0, q - goal) / 8, 0, 48);
        if (fb != STALL || z.yield <= 0)
            z.yield = slide(z.yield, goal, fb == STALL ? 3 : rate);
        if (slot && !(policy & (SILENT | LONE | NO_EDGE))) {
            Edge &e = z.syn[slot - 1];
            int old = e.q[a];
            f[MEMORY] = old;
            e.q[a] = slide(old, goal, rate);
            f[SYNDELTA] = int(e.q[a]) - old;
            if (goal > 0 && f[PLASTIC]) {
                int change = int(z.receptor) ^ f[TAG];
                z.receptor ^= Byte(change & -change);
            }
            if (goal < 0 && old > 0) {
                int loss = low(5, e.strength - 1);
                e.strength -= loss;
                f[WEAK] += loss;
            }
            if (fb != STALL && f[GUIDE]) {
                Cell &p = cell(b, e.source);
                f[TRACEBACK] = e.source;
                int eta = bound((rate * f[GUIDE] + 15) / 32, 1, 16);
                int val = p.q[b.move];
                p.q[b.move] = slide(val, goal, eta);
                f[SPREAD] = int(p.q[b.move]) - val;
                p.strain = bound(p.strain * 3 / 4 + high(0, int(p.pulse) - goal) / 8, 0, 48);
                p.pulse = goal;
                p.yield = slide(p.yield, goal, eta);
            }
        }
        if (fb != STALL)
            b.trace = 0;
    }
    f[NEWSCORE] = z.q[a];
    f[NEWFEAR] = z.fear[a];
    f[INTEGER] = z.q[a] != q || f[SPREAD] != 0 || f[SYNDELTA] != 0;
}
} // namespace mg5
