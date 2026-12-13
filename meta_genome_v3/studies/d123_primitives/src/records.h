#pragma once
#include "check.h"
namespace check3 {
// Replay in signed, unpacked integers. Only serialization follows the
// published column order. Wallet fields are checked by subtraction too.
inline I two(int low, int high) {
    return I(uint16_t(low)) + (I(uint16_t(high)) << 16);
}
struct Entry {
    int origin, cortex, waking, slots, memory, remaining, action, fee, isLast, demand, amount, already, cap,
        position, stop;
    Sense sense;
    I dice;
    Intention plan;
    Payment credit;
    template <class Agent> void rent(Agent &a) {
        origin = a.energy;
        memory = a.volume();
        cortex = a.banks();
        waking = a.awake();
        slots = a.asleep();
        remaining = origin - (40 + 4 * waking + cortex + slots);
        a.energy = remaining;
        if (remaining <= 0)
            stop = 1;
    }
    template <class Agent, class D> void execute(Agent &a, const D &dna, Sense x, I number, int mode) {
        sense = x;
        dice = number;
        plan = a.think(dna, x, number, mode);
        assert(a.energy == remaining - plan.construction - 6 * plan.lookups);
        if (plan.cause) {
            stop = plan.cause;
            return;
        }
        fee = 24 + 56 * (plan.selected > 0);
        a.energy -= fee;
        if (a.energy <= 0)
            stop = 4;
        else
            action = plan.selected + 1;
    }
    template <class Agent, class D> void outcome(Agent &a, const D &dna, int reward, int mode) {
        assert(action);
        isLast = 1;
        amount = reward;
        a.energy += reward * 64;
        if (a.energy > 0)
            credit = a.collect(dna, reward, mode);
        else
            stop = 5;
    }
    template <class Agent> void log(const Agent &a, int t, I &h, Book &book, Frame *out) const {
        auto &u = book.z;
        auto &d = plan;
        ++u[2];
        u[3] += action != 0;
        u[4] += 40;
        u[5] += 4 * waking + cortex + slots;
        u[6] += 6 * d.lookups;
        u[7] += fee;
        u[8] += max(0, amount * 64);
        u[9] += max(0, -64 * amount);
        u[10] += amount >= 12;
        u[11] += amount < 0;
        u[12] += bool(d.bits & 1);
        u[13] += bool(d.bits & 2);
        u[14] += d.swapped + credit.asleep;
        u[15] += d.woke;
        u[16] += d.replace;
        u[17] += d.birth;
        u[18] += d.record > 0;
        u[19] += int(d.record >> 27) % 2;
        u[20] += d.transferred;
        u[21] += waking;
        u[22] += memory;
        u[23] += isLast;
        u[24] = max(u[24], a.volume());
        u[25] = max(u[25], a.awake());
        u[26] = stop;
        u[29] += d.parallel;
        u[30] += d.available;
        u[31] += d.aligned;
        u[32] += credit.folded;
        u[33] += credit.paid;
        u[34] += amount <= -192;
        u[36] += d.construction;
        u[37] += d.newParents;
        u[38] += action == 1;
        u[39] += action && !d.candidate;
        u[40] += d.prune != 0;
        u[41] += max(0, demand);
        u[42] += demand - amount;
        u[43] += slots;
        u[44] += d.lookups;
        u[45] += d.borrowed;
        u[46] += cortex;
        u[47] += slots > 0;
        h = perm(h + I(t) + 65536u * I(action) + I(amount) * 59u + 101u * I(a.energy) + 17u * I(stop));
        if (out) {
            auto &z = out[t].z;
            z[0] = t + 1;
            for (int j = 0; j < 3; j++)
                z[j + 1] = sense.v[j];
            z[4] = dice;
            z[5] = origin;
            z[6] = join(cortex, waking, slots, stop);
            z[7] = remaining;
            z[8] = d.code;
            z[9] = d.mask;
            z[10] = join(d.position, d.idx + 1, d.older, d.prior);
            z[11] = d.record;
            z[12] = join(d.candidate, d.runnerup, d.selected, d.bits);
            z[13] = d.predict;
            z[14] = two(d.proposal, d.reject);
            z[15] = remaining - d.construction;
            z[16] = z[15] - 6 * d.lookups;
            z[17] = two(action + 256 * isLast, amount);
            z[18] = a.energy;
            z[19] = two(memory, a.volume());
            z[20] = join(d.birth, d.replace, d.woke, d.swapped);
            z[21] = credit.change[0];
            z[22] = credit.change[1];
            z[23] = join(credit.paid, credit.asleep, credit.folded, d.transferred);
            z[24] = d.selection;
            z[25] = d.auxiliary;
            z[26] = d.alpha;
            z[27] = d.rollup;
            z[28] = join(d.parallel, d.available, d.aligned, a.awake());
            z[29] = h;
            z[30] = join(d.prune, d.freed, d.newParents, a.asleep());
            z[31] = join(d.lookups, d.borrowed, d.third, d.duel);
            z[32] = d.another;
            z[33] = two(d.adj[0], d.adj[1]);
            z[34] = z[16] - fee;
            z[35] = two(demand, already);
            z[36] = two(cap, position);
            z[37] = two(fee, d.construction);
            z[38] = join(a.banks(), d.cause, action, d.prior);
        }
    }
};
template <class Agent> inline void conclude(const Agent &a, Book &book, I h, int duration) {
    auto &x = book.z;
    x[0] = a.energy;
    x[1] = max(0, a.energy - 32768);
    x[27] = a.energy > 0;
    x[28] = int(h);
    assert(x[0] == 32768 - x[4] - x[5] - x[6] - x[7] + x[8] - x[9] - x[36]);
    assert((!x[26]) == x[27] && (!x[27] || x[3] == duration));
    assert(x[5] == x[21] * 4 + x[43] + x[46] && x[36] == 128 * x[17] + 32 * x[37]);
    assert(x[24] <= 464 && x[25] <= 16 && x[8] == 64 * (x[41] - x[42]));
}
} // namespace check3
