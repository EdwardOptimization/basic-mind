#pragma once
#include "format.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <cstdlib>
// Independent C++17 observer. Does not include the accelerator, environment or accounting kernel.
// Numbered scalar cells and unpacked local perceptron. The entire cold arena is serialized.
namespace mg4::audit {
using std::clamp;
using std::max;
using std::min;
inline U avalanche(U x) {
    auto smear = [](U v, int bits) { return (v >> bits) ^ v; };
    return smear(smear(smear(x, 16) * 2146121005u, 15) * 2221713035u, 16);
}
struct Neuron {
    int value[6]{}, hurt[6]{}, future[6]{}, reliability[6]{}, tried[6]{};
    int address = 0, behind = 0, partner = 0, load = 0, uses = 0, asymmetry = 0, output = 0, estimate = 0,
        date = 0;
};
struct Net {
    int v[20]{};
    static int score(const Signed *weights, const int *inputs, int n) {
        int acc = 0;
        while (n--)
            acc += weights[n] * inputs[n];
        return acc / 16;
    }
    int operator()(const DNA &d, int id) const { return clamp(score(d.w + 64 + 20 * id, v, 20), -96, 96); }
};
inline int approach(int before, int target, int step) {
    int distance = std::abs(target - before) * step;
    int amount = (distance + 15) / 16;
    return target < before ? before - amount : before + amount;
}
struct Animal {
    Neuron c[CAP + 1]{};
    bool in[CAP + 1]{}, started = false;
    int at[256]{};
    int money = START, reserve = YOLK, time = 0, body = 1, focus = 1, sender = 0, choice = 0, pain = 0,
        temper = 0, scan = 0;
    explicit Animal(bool dry = false) {
        in[1] = true;
        if (dry)
            reserve = 0;
    }
    int message(const Neuron &n, int flags) const {
        if ((flags & 6) || !n.partner)
            return 0;
        assert(in[n.partner]);
        return c[n.partner].output;
    }
    Net local(const DNA &d, int i, int flags, bool absent) const {
        const auto &n = c[i];
        Net y{{16, 16 * int(absent), n.load, min(32, (time - n.date) / 8), min(32, money / 2700),
               32 * body / CAP, reserve ? 16 : 0, min(32, n.uses), n.estimate / 4, n.output / 4, temper / 4,
               pain / 4, message(n, flags) / 4, n.behind ? 16 : 0, n.asymmetry, sender ? 16 : 0}};
        for (int r = 0; r < 4; r++)
            y.v[16 + r] = clamp(Net::score(&d.w[16 * r], y.v, 16), -24, 24);
        return y;
    }
    void housekeeping(const DNA &d, int tex, int flags, int *e) {
        if ((flags & 36) || body == 1)
            return;
        do {
            scan = 1 + scan % CAP;
        } while (!in[scan]);
        auto &n = c[scan];
        if (scan == focus || scan == sender || scan == at[tex] || time - n.date < 3)
            return;
        e[TRIMVOTE] = local(d, scan, flags, false)(d, 1);
        if (e[TRIMVOTE] <= 0)
            return;
        int *edge = &at[n.address];
        while (*edge != scan) {
            assert(*edge && in[*edge]);
            edge = &c[*edge].behind;
        }
        *edge = n.behind;
        for (auto &other : c)
            if (other.partner == scan)
                other.partner = 0;
        e[RECYCLE] = scan;
        n = Neuron{};
        in[scan] = false;
        body--;
    }
    int select(const DNA &d, int tex, U toss, int flags, int *e) {
        if (!started) {
            started = true;
            at[tex] = 1;
            c[1].address = tex;
        }
        if (flags & 4)
            return focus;
        housekeeping(d, tex, flags, e);
        const bool missing = at[tex] == 0;
        int current = missing ? focus : at[tex];
        Neuron &mother = c[current];
        if (!missing && mother.load < 8)
            return current;
        auto gate = local(d, current, flags, missing);
        if (!missing && mother.behind && gate(d, 2) > 0) {
            int winner = mother.behind;
            int *slot = &at[tex];
            *slot = winner;
            while (*slot)
                slot = &c[*slot].behind;
            *slot = current;
            mother.behind = 0;
            c[winner].load /= 2;
            mother.load /= 2;
            return e[WOKE] = winner;
        }
        e[NEWVOTE] = gate(d, 0);
        if (flags & 1 || body == CAP || e[NEWVOTE] < 1)
            return current;
        int fromReserve = min(120, reserve);
        e[CHARGE] = 120 - fromReserve;
        e[EMBRYO] = fromReserve;
        reserve -= fromReserve;
        money -= 120 - fromReserve;
        if (money <= 0) {
            e[DIED] = 2;
            return 0;
        }
        int child = 1;
        while (in[child])
            child++;
        body++;
        in[child] = true;
        Neuron &daughter = c[child];
        int inherited = clamp(4 + gate(d, 4) / 3, 0, 16);
        daughter.address = tex;
        daughter.behind = at[tex];
        at[tex] = child;
        if (!(flags & 2) && gate(d, 3) > 0)
            e[HOOK] = daughter.partner = current;
        for (int a = 5; a >= 0; --a) {
            daughter.value[a] = mother.value[a] * inherited / 16;
            daughter.hurt[a] = mother.hurt[a] * inherited / 16;
            if (!missing) {
                daughter.future[a] = mother.future[a];
                daughter.reliability[a] = mother.reliability[a];
            }
        }
        mother.load /= 2;
        mother.asymmetry = int(toss / 131072u % 15 + 1) * (toss % 2 ? -1 : 1);
        daughter.asymmetry = -mother.asymmetry;
        e[MOTHER] = missing ? current : -current;
        return e[BABY] = child;
    }
    bool pay(int amount, int stage, int *e) {
        money -= amount;
        if (money > 0)
            return true;
        e[DIED] = stage;
        return false;
    }
    bool clock(int *e) {
        if (money <= 0)
            return false;
        e[CASH] = money;
        e[COUNT0] = body;
        e[Y0] = reserve;
        e[TIME] = ++time;
        if (time > 128)
            reserve = 0;
        bool ok = pay(24 + body, 1, e);
        e[THEN] = money;
        return ok;
    }
    void sense(const DNA &d, int tex, U rng, int flags, int *e) {
        e[COIN] = int(rng);
        e[TOKEN] = tex;
        e[PRE] = sender;
        int address = select(d, tex, rng, flags, e);
        if (address == 0)
            return;
        assert(in[address]);
        e[ACTIVE] = address;
        auto &n = c[address];
        auto h = local(d, address, flags, n.address != tex);
        if (!(flags & 6) && sender && sender != address && sender != n.partner && h(d, 3) > 0) {
            e[HOOK] = n.partner = sender;
        }
        e[MESSAGE] = message(n, flags);
        e[PULSE] = n.output;
        e[TENSION] = n.load;
        e[AIM] = clamp(20 + h(d, 11), 1, 72);
        e[AFTER] = clamp(10 + h(d, 5) / 4, 1, 16);
        e[GUIDE] = clamp(h(d, 10), 0, 32);
        int curiosity = clamp(14 + h(d, 6), -32, 96);
        int variation = clamp(6 + h(d, 7) / 3, 0, 48);
        int caution = clamp(16 + h(d, 8) / 2, 0, 64);
        int plan = flags & 12 ? 0 : clamp(h(d, 9), 0, 64);
        int scores[6], changes[6]{};
        for (int k = 0; k < 6; k++) {
            U r = avalanche(rng + U(k + 1) * 0x9123b007u);
            int b = n.value[k] * (32 + clamp(e[MESSAGE] / 8, -12, 12)) / 32;
            b += n.tried[k] == 0 ? curiosity : 0;
            b += (int(r % 33) - 16) * variation / 16;
            b -= n.hurt[k] * caution / 16;
            scores[k] = 256 * b + int(r >> 24);
            if (!n.reliability[k])
                continue;
            int next = at[n.future[k]];
            if (!next || next == address)
                continue;
            assert(in[next]);
            e[POSSIBLE] += 1 << k;
            if (!plan)
                continue;
            e[READSET] += 1 << k;
            e[READS]++;
            if (!(flags & 16))
                changes[k] = c[next].estimate * plan / 24;
        }
        e[BEFORE] = int(std::max_element(scores, scores + 6) - scores);
        for (int i = 0; i < 6; i++)
            scores[i] += 256 * changes[i];
        int motor = e[BET] = int(std::max_element(scores, scores + 6) - scores);
        e[ADJ] = changes[motor];
        e[BURDEN] = 2 * e[READS];
        if (!pay(e[BURDEN], 3, e))
            return;
        e[DRIVE] = motor == 0 ? 12 : 48;
        if (!pay(e[DRIVE], 4, e))
            return;
        focus = address;
        e[ACT] = motor + 1;
        n.tried[motor] = min(n.tried[motor] + 1, 255);
        n.uses = min(n.uses + 1, 255);
        n.date = time;
    }
    void hear(int evt, int net, int after, int flags, int *e) {
        e[OUT] = evt;
        e[NEXT] = after;
        e[NET] = net;
        if (!pay(-net, 5, e))
            return;
        auto &n = c[focus];
        int key = e[ACT] - 1;
        int old = n.value[key];
        pain /= 2;
        switch (evt) {
        case SHIFT:
            if (n.reliability[key] > 0) {
                e[FORWARD] = 1;
                e[HIT] = n.future[key] == after;
            }
            if (n.future[key] != after)
                n.reliability[key] = 0;
            n.reliability[key] = min(15, n.reliability[key] + 1);
            n.future[key] = after;
            n.output = old;
            sender = focus;
            choice = key;
            break;
        case EMPTY:
            sender = 0;
            break;
        default: {
            int impulse = -e[AIM];
            if (evt == MEAL)
                impulse = min(net / 60, 112);
            if (evt == REBOUND)
                impulse = max(-96, 2 * impulse);
            if (evt == HARM) {
                impulse = -100;
                pain = 112;
            }
            e[TARGET] = impulse;
            int rate = e[AFTER];
            n.value[key] = approach(old, impulse, rate);
            e[EFFECT] = n.value[key] - old;
            n.hurt[key] = approach(n.hurt[key], evt == HARM ? 112 : 0, rate);
            n.output = impulse;
            temper = approach(temper, impulse, 5);
            n.load = min(48, n.load * 3 / 4 + max(0, (old - impulse) / 8));
            if (!(evt == STALL && n.estimate > 0 && n.estimate >= impulse))
                n.estimate = approach(n.estimate, impulse, evt == STALL ? 3 : rate);
            if (evt == STALL)
                break;
            if (!(flags & 6) && sender && n.partner == sender && e[GUIDE]) {
                auto &source = c[sender];
                int was = source.value[choice];
                int weight = clamp((rate * e[GUIDE] + 15) / 32, 1, 16);
                source.value[choice] = approach(was, impulse, weight);
                source.load = min(48, 3 * source.load / 4 + max((source.output - impulse) / 8, 0));
                source.output = impulse;
                e[TRACEBACK] = sender;
                e[SPREAD] = source.value[choice] - was;
            }
            sender = 0;
        }
        }
        e[NEWSCORE] = n.value[key];
        e[NEWFEAR] = n.hurt[key];
        e[INTEGER] = (n.value[key] != old || e[SPREAD] != 0);
    }
    void conclude(bool end, int *e) {
        if (money > 0 && end)
            sender = 0;
        e[COUNT1] = body;
        e[END] = money;
        e[Y1] = reserve;
        e[TRAIL] = int(U(sender) + U(choice) * 256 + U(pain) * 65536 + U(Byte(temper)) * 16777216);
        e[LASTCODE] = int(U(focus) + 256u * scan + 65536u * started + 16777216u * Byte(time));
    }
    void dump(Byte *p) const {
        auto shortat = [&](int off, U value) {
            p[off] = Byte(value);
            p[off + 1] = Byte(value >> 8);
        };
        shortat(0, U(money));
        shortat(2, U(money) >> 16);
        shortat(4, time);
        shortat(6, reserve);
        std::memset(p + 8, 0, 8);
        p[16] = body;
        p[17] = focus;
        p[18] = sender;
        p[19] = choice;
        p[20] = pain;
        p[21] = Byte(temper);
        p[22] = scan;
        p[23] = started;
        for (int j = 0; j < 256; j++)
            p[24 + j] = at[j];
        for (int k = 1; k <= CAP; k++) {
            if (in[k])
                p[8 + (k - 1) / 8] |= 1 << ((k - 1) % 8);
            int pos = 280 + 40 * (k - 1);
            const auto &z = c[k];
            for (int j = 0; j < 6; j++) {
                p[pos + j] = Byte(z.value[j]);
                p[pos + j + 6] = z.hurt[j];
                p[pos + j + 12] = z.future[j];
                p[pos + j + 18] = z.reliability[j];
                p[pos + j + 24] = z.tried[j];
            }
            p[pos + 30] = z.address;
            p[pos + 31] = z.behind;
            p[pos + 32] = z.partner;
            p[pos + 33] = z.load;
            p[pos + 34] = z.uses;
            p[pos + 35] = Byte(z.asymmetry);
            p[pos + 36] = Byte(z.output);
            p[pos + 37] = Byte(z.estimate);
            shortat(pos + 38, z.date);
        }
    }
    void check() const {
        assert(body > 0 && body <= CAP && in[focus] && (!sender || in[sender]) && reserve >= 0 &&
               reserve <= YOLK);
        if (!started) {
            assert(body == 1);
            return;
        }
        bool found[CAP + 1]{};
        int numbered = 0;
        for (int j = 0; j < 256; j++) {
            int k = at[j];
            while (k) {
                assert(k <= CAP && in[k] && !found[k] && c[k].address == j);
                found[k] = true;
                numbered++;
                k = c[k].behind;
            }
        }
        assert(numbered == body);
        for (int i = 1; i <= CAP; i++) {
            assert(found[i] == in[i]);
            assert(!c[i].partner || (in[c[i].partner] && i != c[i].partner));
        }
    }
};
} // namespace mg4::audit
