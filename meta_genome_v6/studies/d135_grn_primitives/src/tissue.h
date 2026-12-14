#pragma once
#include "util.h"
// The body sees only a local 8-bit surface, its own tie draw and realized contact.
// No map, ordinal labels or phase enter the GRN, action or developmental updates.
namespace mg6 {
enum Reaction { DIVIDE, RETIRE, SHEAR, DOCK, LEARN, SEEK, NOISE, ECHO, BACK, TRANSMIT };
M6 Cell &at(Tissue &b, int i) { return b.pool[i - 1]; }
M6 int next(Bits live, int i) {
    Bits suffix = live & (~Bits(0) << i);
    return first(suffix ? suffix : live);
}
M6 int towards(int q, int to, int speed) {
    int d = (to - q) * speed;
    return q + (d + (d < 0 ? -15 : d > 0 ? 15 : 0)) / 16;
}
M6 void conceive(Tissue &b, int dry = 0) {
    b.live = b.size = b.last = 1;
    b.energy = START;
    b.yolk = dry ? 0 : YOLK;
}
M6 int start(Tissue &b, int t, int *f) {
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
struct Local {
    U words[4];
    M6 void init(const Tissue &b, const Cell &z, bool novel) {
        words[0] = code(16, 16 * int(novel), z.strain, low(32, (int(b.age) - z.touched) / 8));
        words[1] = code(low(32, b.energy / 10800), b.size, low(32, z.visits), z.value / 4);
        words[2] = code(z.pulse / 4, b.mood / 4, z.gene[0], z.gene[1]);
        words[3] = code(z.gene[2], z.gene[3], z.gene[4], z.gene[5]);
    }
    M6 int row(const DNA &g, int offset) const {
        int v = 0;
#pragma unroll
        for (int a = 0; a < 4; a++)
            v = dot(four(g.w + offset + 4 * a), words[a], v);
        return bound(v / 16, -96, 96);
    }
    M6 int operator()(const DNA &g, int id) const { return row(g, 352 + 16 * id); }
};
M6 int phenotype(const Cell &z) { return int(code(z.input, z.hold, z.motor, z.gate)); }
M6 void express(Cell &z, const DNA &g) {
    U a = code(16, z.gene[0], z.gene[1], z.gene[2]);
    U b = code(z.gene[3], z.gene[4], z.gene[5], int(z.gene[0]) * z.gene[1] / 32);
    U levels = 0;
    int labels = 0;
#pragma unroll
    for (int j = 0; j < 20; j++) {
        const Signed *w = g.w + 192 + 8 * j;
        int voltage = dot(four(w + 4), b, dot(four(w), a, 0));
        if (j < 4)
            levels |= U(bound(16 + voltage / 32, 0, 32)) << (8 * j);
        else
            labels |= int(voltage > 0) << (j - 4);
    }
    z.input = Byte(levels);
    z.hold = Byte(levels >> 8);
    z.motor = Byte(levels >> 16);
    z.gate = Byte(levels >> 24);
    z.ligand = Byte(labels);
    z.receptor = Byte(labels >> 8);
}
M6 void flatten(Tissue &b, const DNA &g, int op, int *f) {
    if (op & SHORT8) {
        for (Bits m = b.live; m; m &= m - 1) {
            Cell &c = at(b, first(m));
            if (c.stamp && b.age - c.stamp > 8) {
                c.signal = c.hops = c.move = c.burst = 0;
                c.pulse = 0;
                c.stamp = c.origin = 0;
            }
        }
    }
    if (b.folded || !(op & (FLATTEN | PERMUTE)))
        return;
    int sums[6] = {};
    Signed copy[6] = {};
    int head = first(b.live);
    for (Bits m = b.live; m; m &= m - 1) {
        Cell &u = at(b, first(m));
#pragma unroll
        for (int j = 0; j < 6; j++)
            sums[j] += u.gene[j];
    }
#pragma unroll
    for (int j = 0; j < 6; j++)
        copy[j] = at(b, head).gene[j];
    for (Bits m = b.live; m; m &= m - 1) {
        int i = first(m), source = next(b.live, i);
        Cell &z = at(b, i);
        int old = phenotype(z);
        int oldtag = z.ligand + 256 * z.receptor;
#pragma unroll
        for (int j = 0; j < 6; j++) {
            int level = (op & FLATTEN) ? sums[j] / b.size : source == head ? copy[j] : at(b, source).gene[j];
            f[MUTED] += mag(level - z.gene[j]);
            z.gene[j] = level;
        }
        express(z, g);
        f[CLAMPED] += int(old != phenotype(z) || oldtag != z.ligand + 256 * z.receptor);
    }
    b.folded = 1;
}
M6 int lifetime(const Cell &z) { return 1 + int(z.hold) * z.hold / 12; }
M6 bool conducting(const Cell &z, int t, int op) {
    int dt = t - int(z.stamp);
    return z.stamp && dt <= lifetime(z) && (!(op & SHORT8) || dt <= 8);
}
M6 int emission(Tissue &b, int k, int op) {
    int base = op & SCRAMBLE ? next(b.live, k) : k;
    return at(b, base).ligand ^ at(b, k).signal;
}
M6 int binding(int a, int b, int op) { return op & FLAT ? 8 : 8 - pop(a ^ b); }
M6 void erase(Tissue &b, int i, int *f) {
    for (Bits m = b.live; m; m &= m - 1) {
        int k = first(m);
#pragma unroll
        for (int j = 0; j < FAN; j++) {
            Edge &e = at(b, k).syn[j];
            if (e.source && (k == i || e.source == i)) {
                e = Edge{};
                --b.axons;
                ++f[DROPPED];
            }
        }
    }
    b.live &= ~(Bits(1) << (i - 1));
    at(b, i) = Cell{};
    --b.size;
}
// Subthreshold synaptic integration is possible even when another cell wins
// the current sensory competition. It uses an actual previously made synapse.
M6 void passive(Tissue &b, int k, int op, int *f) {
    Cell &z = at(b, k);
    if (op & (LONE | NO_EDGE | NO_BACKGROUND | SILENT) || z.gate <= z.input || !b.axons)
        return;
    int best = 0, pin = 0;
#pragma unroll
    for (int j = 0; j < FAN; j++) {
        Edge &e = z.syn[j];
        int i = e.source;
        if (!i)
            continue;
        Cell &a = at(b, i);
        if (!conducting(a, b.age, op) || a.stamp <= z.stamp)
            continue;
        int fit = binding(emission(b, i, op), e.lock, op);
        int strength = fit + z.gate - z.input + e.strength / 4;
        if (fit >= 7 && strength > best) {
            best = strength;
            pin = j + 1;
        }
    }
    if (!pin || best < (conducting(z, b.age, op) ? 12 + int(z.hold) / 2 : 9))
        return;
    int src = z.syn[pin - 1].source;
    Cell &a = at(b, src);
    z.signal = emission(b, src, op);
    z.hops = low(255, a.hops + 1);
    z.burst = bound((int(a.burst) + 2 * z.hold) / 2, 1, 127);
    z.origin = a.origin;
    z.stamp = b.age;
    z.pulse = a.pulse;
    z.move = 0;
    ++b.writes;
    f[BACKGROUND] = k;
    f[RELAY_SRC] = src;
    f[RELAY_PIN] = pin;
    f[RELAY_AGE] = b.age - z.origin;
    f[RELAY_CODE] = z.signal;
}
// One maintenance turn per sensory event, irrespective of the cell count.
M6 void maintain(Tissue &b, const DNA &g, int op, int *f) {
    if (op & LONE)
        return;
    int i = next(b.live, b.cursor);
    b.cursor = i;
    f[HARVEST] = i;
    Cell &z = at(b, i);
    Local v;
    v.init(b, z, false);
    if (i != b.last && b.age > z.touched + 2) {
        f[TRIMVOTE] = v(g, RETIRE);
        if (!(op & (NO_PRUNE | NO_DEATH)) && f[TRIMVOTE] > 0) {
            erase(b, i, f);
            f[RECYCLE] = i;
            return;
        }
    }
    if (!(op & (NODIFF | FLATTEN))) {
        f[OLD_FATE] = phenotype(z);
        int tags = z.ligand + 256 * z.receptor;
        // Slow relaxation with a dead band. No scheduled external role.
#pragma unroll
        for (int a = 0; a < 6; a++) {
            int delta = v.row(g, 96 + 16 * a);
            int before = z.gene[a];
            z.gene[a] = bound(before + (delta > 6) - (delta < -6), -32, 32);
            f[REGULATED] += mag(before - z.gene[a]);
        }
        if (f[REGULATED]) {
            z.regulation = low(255, 1 + int(z.regulation));
            express(z, g);
        }
        f[NEW_FATE] = phenotype(z);
        f[PLASTIC] = int(tags != z.ligand + 256 * z.receptor);
    }
    if (!b.axons)
        return;
    int cut = v(g, SHEAR);
#pragma unroll
    for (int j = 0; j < FAN; j++) {
        Edge &e = z.syn[j];
        if (!e.source)
            continue;
        if (e.idle) {
            int loss = low(e.strength - 1, 1 + e.idle / 4);
            e.strength -= loss;
            f[WEAK] += loss;
        }
        e.idle = low(255, 1 + int(e.idle));
        if (!(op & (NO_PRUNE | NO_TRIM)) && e.idle > 1 && cut + low(48, 4 * e.idle) > e.strength) {
            e = Edge{};
            --b.axons;
            f[SNIP] |= 1 << j;
            ++f[TRIMMED];
        }
    }
    passive(b, i, op, f);
}
M6 int split(Tissue &b, int parent, int x, const DNA &g, const Local &v, int op, int *f) {
    int i = first(~b.live);
    Cell &z = at(b, parent);
    Cell &q = at(b, i);
    q.skin = x;
    q.born = b.age;
    z.strain /= 2;
    int difference = 0;
#pragma unroll
    for (int a = 0; a < 6; a++) {
        int d = (op & (NODIFF | FLATTEN)) ? 0 : bound(v.row(g, 16 * a), -24, 24);
        q.gene[a] = bound(z.gene[a] + d, -32, 32);
        z.gene[a] = bound(z.gene[a] - d / 2, -32, 32);
        difference += mag(z.gene[a] - q.gene[a]);
        if (z.skin == x) {
            q.q[a] = z.q[a] / 4;
            q.fear[a] = z.fear[a];
        }
    }
    express(z, g);
    express(q, g);
    b.live |= Bits(1) << (i - 1);
    ++b.size;
    f[LOCAL_DIFF] = difference;
    f[WOKE] = phenotype(z) != phenotype(q) || z.ligand != q.ligand || z.receptor != q.receptor;
    f[BABY] = i;
    f[MOTHER] = z.skin == x ? -parent : parent;
    return i;
}
// Competition over a population, no lookup by an address derived from texture.
// The same cell can become a weakly driven interneuron over its lifetime.
M6 int sense(Tissue &b, const DNA &g, Sensation s, int op, int *f) {
    if (!b.ready) {
        b.ready = 1;
        Cell &z = at(b, 1);
        z.skin = s.texture;
        express(z, g);
    }
    if (op & LONE)
        return b.last;
    maintain(b, g, op, f);
    int best = -100000, winner = 0, nearest = 9;
    for (Bits m = b.live; m; m &= m - 1) {
        int i = first(m);
        Cell &z = at(b, i);
        int d = pop(z.skin ^ s.texture);
        int voltage = z.input * (10 - 3 * d) - z.strain + (z.motor >> 1);
        nearest = low(nearest, d);
        if (voltage > best) {
            winner = i;
            best = voltage;
            f[INPUT_FIT] = 8 - d;
        }
    }
    f[VOLTAGE] = best;
    Cell &z = at(b, winner);
    if (nearest || z.strain >= 8) {
        Local v;
        v.init(b, z, nearest > 0);
        f[NEWVOTE] = v(g, DIVIDE);
        if (!(op & STOP_SPLIT) && b.size < CAP && f[NEWVOTE] > 0) {
            f[EMBRYO] = low(b.yolk, TAX);
            b.yolk -= f[EMBRYO];
            f[CHARGE] = TAX - f[EMBRYO];
            b.energy -= f[CHARGE];
            if (b.energy <= 0) {
                f[DIED] = 2;
                return 0;
            }
            return split(b, winner, s.texture, g, v, op, f);
        }
        if (nearest && z.input > 24 && z.strain > 4) {
            int delta = z.skin ^ s.texture;
            z.skin ^= delta & -delta;
            z.tuned = low(255, z.tuned + 1);
        }
    }
    return winner;
}

// Firing priority is local adaptation, age, coupling and affinity. A non-winner
// receives no source id, payload, or credit. No global "last cue" register.
M6 int connect(Tissue &b, int k, const DNA &g, const Local &v, int op, int *f) {
    if (op & (LONE | NO_EDGE) || b.size < 2)
        return 0;
    Cell &z = at(b, k);
    int priority = -100000, src = 0;
    for (Bits m = b.live & ~(Bits(1) << (k - 1)); m; m &= m - 1) {
        int i = first(m);
        Cell &a = at(b, i);
        if (!conducting(a, b.age, op))
            continue;
        int elapsed = b.age - a.stamp;
        int chem = (op & FLAT) ? 4 : 8 - pop(emission(b, i, op) ^ z.receptor);
        int voltage = a.burst + 2 * a.hold - 2 * elapsed + chem * (1 + z.gate / 8);
        voltage += elapsed <= 1 ? z.input * 3 : 0;
        if (voltage > priority) {
            priority = voltage;
            src = i;
            f[AFFINITY] = chem;
        }
    }
    if (!src)
        return 0;
    Cell &a = at(b, src);
    int tag = emission(b, src, op);
    f[ORIGIN] = src;
    f[TRUE_TAG] = a.signal ^ a.ligand;
    f[TAG] = tag;
    f[DONOR] = op & SCRAMBLE ? next(b.live, src) : src;
    f[SOURCE_GAP] = b.age - a.stamp;
    f[INPUT_GAP] = b.age - a.origin;
    f[RECEPTOR] = z.receptor;
    f[PRE] = priority;
    int slot = 0, fit = 0, empty = 0;
#pragma unroll
    for (int j = 0; j < FAN; j++) {
        Edge &e = z.syn[j];
        f[INBOUND] += int(e.source != 0);
        if (!e.source && !empty)
            empty = j + 1;
        if (e.source != src)
            continue;
        f[EXISTING] = 1;
        if (binding(f[TRUE_TAG], e.lock, op) >= 7)
            f[UNSHIFTED] = 1;
        int value = binding(tag, e.lock, op);
        if (value >= 7 && value > fit) {
            slot = j + 1;
            fit = value;
        }
    }
    if (!slot && empty) {
        f[GROW] = v(g, DOCK) + 4 * (f[AFFINITY] - 4) + int(z.gate) / 2 - 8;
        if (f[GROW] > 0 && !(op & FREEZE)) {
            f[BINDCOST] = BOND;
            b.energy -= BOND;
            if (b.energy <= 0) {
                f[DIED] = 2;
                return 0;
            }
            slot = empty;
            fit = 8;
            Edge &e = z.syn[slot - 1];
            e.source = src;
            e.lock = tag;
            e.strength = 8 + f[AFFINITY];
            f[HOOK] = slot;
            ++b.axons;
        }
    }
    if (!slot)
        return 0;
    Edge &e = z.syn[slot - 1];
    f[CONTACT] = slot;
    f[POWER] = e.strength;
    f[POTENT] = low(32 - e.strength, 1 + int(fit == 8));
    e.strength += f[POTENT];
    e.idle = 0;
    if (op & SILENT)
        return 0;
    f[SPINE] = slot;
    f[MESSAGE] = a.pulse;
    f[HEIGHT] = low(255, a.hops + 1);
    f[GAIN] = z.gate;
    f[BLEND] = low(32, int(z.gate) * low(16, e.strength) / 16) * fit / 8;
    f[GUIDE] = bound(v(g, BACK), 0, 32);
    return slot;
}
// One paid synchronous relaxation of the current neuron's real dendritic fan.
// Each occupied conducting input contributes its learned response and current
// membrane. Scratch voltages are discarded. There is no successor lookup.
M6 void echo(Tissue &b, Cell &z, int power, int op, int *f, int *bias) {
    if (!b.axons || op & (SILENT | NO_EDGE | LONE | NO_PLAN) || !power)
        return;
    int n = 0, total[6] = {};
#pragma unroll
    for (int j = 0; j < FAN; j++) {
        Edge &e = z.syn[j];
        if (!e.source)
            continue;
        Cell &a = at(b, e.source);
        if (!conducting(a, b.age, op))
            continue;
        int fit = binding(emission(b, e.source, op), e.lock, op);
        if (fit < 7)
            continue;
        f[POSSIBLE] |= 1 << j;
    }
    if (!f[POSSIBLE])
        return;
    f[READS] = 1;
    f[READSET] = f[POSSIBLE] & -f[POSSIBLE];
    f[BURDEN] = READ;
    b.energy -= READ;
    if (b.energy <= 0) {
        f[DIED] = 3;
        return;
    }
    int basal = conducting(z, b.age, op) ? z.pulse * int(z.hold) / 32 : 0;
#pragma unroll
    for (int j = 0; j < FAN; j++) {
        if (!(f[POSSIBLE] & (1 << j)))
            continue;
        Edge &e = z.syn[j];
        Cell &a = at(b, e.source);
        int current = bound(32 + a.pulse / 8 + basal / 8 - (int(b.age) - a.stamp) / 4, 1, 56);
        ++n;
        f[VIRTUAL_SOURCE] = e.source;
#pragma unroll
        for (int w = 0; w < 6; w++) {
            int projection = bound((int(e.q[w]) - z.q[w]) * e.strength / 32, -96, 96);
            int projected = bound(basal + projection * current / 32, -112, 112);
            total[w] += projected - basal;
        }
    }
    f[VIRTUAL] = n;
    f[RESIDUE] = basal;
    f[EXTRA] = n - int(f[SPINE] != 0);
    if (op & BILL_ONLY)
        return;
#pragma unroll
    for (int w = 0; w < 6; w++)
        bias[w] = bound(total[w] * power * z.motor / (n * 1024), -96, 96);
}
M6 void choose(Tissue &b, const DNA &g, Sensation s, int op, int *f) {
    f[TOKEN] = s.texture;
    f[COIN] = int(s.coin);
    int k = sense(b, g, s, op, f);
    if (!k)
        return;
    f[ACTIVE] = k;
    Cell &z = at(b, k);
    Local v;
    v.init(b, z, z.skin != s.texture);
    f[AFF_INPUT] = z.input;
    f[TAU] = lifetime(z);
    f[EFFERENT] = z.motor;
    f[REWRITE] = z.gate;
    f[PULSE] = z.pulse;
    f[TENSION] = z.strain;
    f[STAMP] = z.stamp;
    f[CARRIER_AGE] = z.stamp ? int(b.age) - z.stamp : 0;
    f[REFRACT] = low(56, int(b.age) - z.touched);
    f[INGRESS] = conducting(z, b.age, op);
    int slot = connect(b, k, g, v, op, f);
    if (f[DIED])
        return;
    f[AFTER] = bound(10 + v(g, LEARN) / 4, 1, 16);
    f[AIM] = bound(24 + z.motor / 2 + z.strain / 2, 1, 80);
    f[CASCADE] = v(g, TRANSMIT);
    int bonus = bound(18 + v(g, SEEK), -32, 96);
    int jitter = bound(5 + v(g, NOISE) / 3, 0, 48);
    int bias[6] = {};
    echo(b, z, bound(v(g, ECHO), 0, 48), op, f, bias);
    if (f[DIED])
        return;
    int peak = -100000000, plain = peak, direct = peak;
    int pick = 0, raw = 0, noedge = 0;
#pragma unroll
    for (int a = 0; a < 6; a++) {
        U coin = mix(s.coin + 0x9123b007u * U(a + 1));
        int personal = z.q[a] + ((z.tried >> a) & 1 ? 0 : bonus);
        int traffic = 0;
        if (slot) {
            int learned = z.syn[slot - 1].q[a];
            int response = learned ? learned : bonus;
            traffic = (response - personal) * f[BLEND] / 32 + int(z.q[a]) * f[MESSAGE] * z.gate / 16384;
        }
        int base = personal - int(z.fear[a]) * (8 + z.input) / 24;
        int draw = (int(coin % 33) - 16) * jitter / 16 * 256 + int(coin >> 24);
        int before = draw + (base + traffic) * z.motor * 16;
        int after = before + 256 * bias[a];
        if (before > plain) {
            plain = before;
            raw = a;
        }
        int alone = draw + base * z.motor * 16;
        if (alone > direct) {
            direct = alone;
            noedge = a;
        }
        if (after > peak) {
            peak = after;
            pick = a;
            f[ADJ] = bias[a];
            f[DENDRITE] = traffic;
        }
    }
    f[HYPOTHESIS] = bias[raw];
    f[BEFORE] = raw;
    f[BET] = pick;
    f[FIRSTPICK] = noedge;
    f[REDIRECT] = noedge != raw;
    f[POST_DIRECT] = raw;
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
M6 void experience(Tissue &b, Outcome o, int /*restriction*/, int *f) {
    f[OUT] = o.type;
    f[NEXT] = o.next;
    f[NET] = o.net;
    b.energy += o.net;
    if (b.energy <= 0) {
        f[DIED] = 5;
        return;
    }
    Cell &z = at(b, b.last);
    int a = f[ACT] - 1, q = z.q[a], fb = o.type, rate = f[AFTER], slot = f[SPINE];
    b.ache /= 2;
    if (fb != SHIFT && fb != EMPTY) {
        int goal = fb == MEAL      ? low(112, o.net / CAL)
                   : fb == HARM    ? -100
                   : fb == REBOUND ? -low(96, 2 * f[AIM])
                                   : -f[AIM];
        f[TARGET] = goal;
        z.q[a] = towards(q, goal, rate);
        f[EFFECT] = z.q[a] - q;
        int pain = fb == HARM ? 112 : 0;
        z.fear[a] = towards(z.fear[a], pain, rate);
        b.ache = high(b.ache, pain);
        b.mood = towards(b.mood, goal, 5);
        z.strain = bound(3 * z.strain / 4 + high(0, q - goal) / 8, 0, 48);
        z.value = towards(z.value, goal, fb == STALL ? 3 : rate);
        if (slot) {
            Edge &e = z.syn[slot - 1];
            int old = e.q[a];
            f[MEMORY] = old;
            e.q[a] = towards(old, goal, rate);
            f[SYNDELTA] = e.q[a] - old;
            if (goal < 0 && old > 0) {
                int loss = low(5, e.strength - 1);
                e.strength -= loss;
                f[WEAK] += loss;
            }
            Cell &p = at(b, e.source);
            if (fb != STALL && f[GUIDE] && p.move && p.stamp) {
                int speed = bound((rate * f[GUIDE] + 15) / 32, 1, 16);
                int before = p.q[p.move - 1];
                p.q[p.move - 1] = towards(before, goal, speed);
                f[SPREAD] = p.q[p.move - 1] - before;
                f[TRACEBACK] = e.source;
            }
        }
    }
    if (fb == SHIFT || ((fb == MEAL || fb == EMPTY) && o.next >= 0)) {
        // Gated sample-and-hold. Neither a free-running global latch nor
        // the identity of a relative is available to the next neuron.
        int pressure = f[INGRESS] ? int(z.hold) : 0;
        int drive = slot ? z.gate + f[CASCADE] : -128;
        bool relay = drive >= z.input && drive >= pressure;
        if (relay || !f[INGRESS] || z.input >= pressure) {
            z.signal = relay ? f[TAG] : (z.input ? f[TOKEN] : 0);
            z.origin = relay ? b.age - f[INPUT_GAP] : b.age;
            z.hops = relay ? f[HEIGHT] : 0;
            z.move = a + 1;
            z.stamp = b.age;
            z.burst = bound(12 + f[REFRACT] + int(z.hold) - z.input / 2, 1, 127);
            z.pulse = relay ? bound((f[MESSAGE] + q) / 2, -127, 127) : q;
            f[WRITTEN] = 1;
            ++b.writes;
            f[REWIRED] = int(relay);
        }
        f[EMITTED] = z.signal;
        f[RELEASE] = z.signal ^ z.ligand;
        f[AGE_MAX] = b.age - z.origin;
    }
    f[NEWSCORE] = z.q[a];
    f[NEWFEAR] = z.fear[a];
    f[INTEGER] = z.q[a] != q || f[SPREAD] != 0 || f[SYNDELTA] != 0;
}
} // namespace mg6
