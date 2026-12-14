#pragma once
#include "format.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <cstdlib>
// CPU witness. Expanded integer state, list operations, independent arithmetic,
// and explicit byte serialization. No accelerator or environment headers.
namespace mg5::audit {
using std::clamp;
using std::max;
using std::min;
inline U avalanche(U x) {
    auto smear = [](U v, int bits) { return (v >> bits) ^ v; };
    return smear(smear(smear(x, 16) * 2146121005u, 15) * 2221713035u, 16);
}
inline int approach(int before, int target, int step) {
    int distance = std::abs(target - before) * step;
    int amount = (distance + 15) / 16;
    return target < before ? before - amount : before + amount;
}
struct Syn {
    int from = 0, motif = 0, power = 0, silence = 0, log[6]{};
};
struct Neuron {
    int value[6]{}, hurt[6]{}, future[6]{}, reliability[6]{};
    int address = 0, behind = 0, load = 0, uses = 0, history = 0, send = 0, accept = 0, state = 0;
    int asymmetry = 0, output = 0, estimate = 0, length = 0, date = 0, created = 0;
    Syn input[3]{};
    void differentiate(int gate) {
        U z = Byte(address) + 256u * Byte(asymmetry) + 65536u * Byte(gate) + 16777216u * Byte(load);
        U pattern = avalanche(z ^ 0x98adced9u);
        send = pattern % 256;
        accept = (pattern / 65536) % 256;
    }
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
struct Animal {
    Neuron c[33]{};
    bool in[33]{}, started = false;
    int at[256]{};
    int money = 288000, reserve = 3840, time = 0, body = 1, focus = 1, sender = 0, choice = 0, pain = 0,
        temper = 0, scan = 0, contacts = 0, stamp = 0;
    explicit Animal(bool dry = false) {
        in[1] = true;
        if (dry)
            reserve = 0;
    }
    Net local(const DNA &d, int i, bool absent) const {
        const auto &n = c[i];
        Net y{{16, 16 * int(absent), n.load, min(32, (time - n.date) / 8), min(32, money / 10800), body,
               reserve ? 16 : 0, min(32, n.uses), n.estimate / 4, n.output / 4, temper / 4, pain / 4,
               contacts / 3, n.behind ? 16 : 0, n.asymmetry, min(32, (time - n.created) / 16)}};
        for (int r = 0; r < 4; r++)
            y.v[16 + r] = clamp(Net::score(d.w + 16 * r, y.v, 16), -24, 24);
        return y;
    }
    int successor(int i) const {
        do {
            i = i % 32 + 1;
        } while (!in[i]);
        return i;
    }
    void housekeeping(const DNA &d, int tex, int flags, int *e) {
        if (body == 1 || (flags & 4))
            return;
        e[HARVEST] = scan = successor(scan);
        auto &n = c[scan];
        Net net = local(d, scan, false);
        if (scan != focus && scan != sender && scan != at[tex] && time - n.date > 2) {
            e[TRIMVOTE] = net(d, 1);
            if (e[TRIMVOTE] > 0 && !(flags & (32 + 1024))) {
                int *p = at + n.address;
                while (*p != scan) {
                    assert(*p && in[*p]);
                    p = &c[*p].behind;
                }
                *p = n.behind;
                for (int i = 1; i <= 32; i++) {
                    if (!in[i])
                        continue;
                    for (Syn &s : c[i].input) {
                        if (s.from && (s.from == scan || i == scan)) {
                            s = Syn{};
                            e[DROPPED]++;
                        }
                    }
                }
                contacts -= e[DROPPED];
                e[RECYCLE] = scan;
                n = Neuron{};
                in[scan] = false;
                body--;
                return;
            }
        }
        int preference = net(d, 14);
        for (int i = 2; i >= 0; --i) {
            Syn &s = n.input[i];
            if (!s.from)
                continue;
            int old = s.power;
            if (s.silence > 0)
                s.power = max(1, old - 1 - s.silence / 4);
            e[WEAK] += old - s.power;
            s.silence = min(255, s.silence + 1);
            if (flags & (32 + 512))
                continue;
            if (s.silence >= 2 && preference > s.power - 4 * min(12, s.silence)) {
                s = Syn{};
                contacts--;
                e[SNIP] += 1 << i;
                e[TRIMMED]++;
            }
        }
    }
    bool pay(int amount, int stage, int *e) {
        money -= amount;
        if (money > 0)
            return true;
        e[DIED] = stage;
        return false;
    }
    int select(const DNA &d, int tex, U toss, int flags, int *e) {
        if (!started) {
            started = true;
            at[tex] = 1;
            c[1].address = tex;
            c[1].differentiate(local(d, 1, false)(d, 15));
        }
        if (flags & 4)
            return focus;
        housekeeping(d, tex, flags, e);
        bool absent = !at[tex];
        int current = absent ? focus : at[tex];
        Neuron &mother = c[current];
        if (!absent && mother.load < 8)
            return current;
        auto gate = local(d, current, absent);
        if (!absent && mother.behind && gate(d, 2) > 0) {
            int winner = mother.behind;
            int *slot = at + tex;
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
        if ((flags & 1) || body == 32 || e[NEWVOTE] < 1)
            return current;
        int reserveUse = min(480, reserve);
        e[EMBRYO] = reserveUse;
        e[CHARGE] = 480 - reserveUse;
        reserve -= reserveUse;
        if (!pay(e[CHARGE], 2, e))
            return 0;
        int child = 1;
        while (in[child])
            child++;
        body++;
        in[child] = true;
        auto &n = c[child];
        n.created = time;
        n.address = tex;
        n.behind = at[tex];
        at[tex] = child;
        int inherit = clamp(4 + gate(d, 4) / 3, 0, 16);
        for (int i = 5; i >= 0; --i) {
            n.value[i] = mother.value[i] * inherit / 16;
            n.hurt[i] = mother.hurt[i] * inherit / 16;
            if (!absent) {
                n.future[i] = mother.future[i];
                n.reliability[i] = mother.reliability[i];
            }
        }
        mother.asymmetry = int(toss / 131072u % 15 + 1) * (toss % 2 ? -1 : 1);
        n.asymmetry = -mother.asymmetry;
        n.differentiate(gate(d, 15));
        mother.load /= 2;
        e[MOTHER] = absent ? current : -current;
        return e[BABY] = child;
    }
    bool clock(int *e) {
        if (money <= 0)
            return false;
        e[CASH] = money;
        e[COUNT0] = body;
        e[Y0] = reserve;
        e[EDGES0] = contacts;
        e[TIME] = ++time;
        if (time > 128)
            reserve = 0;
        bool ok = pay(96 + 4 * body + contacts, 1, e);
        e[THEN] = money;
        return ok;
    }
    static int matches(int x, int y) {
        int equal = 8;
        for (int unequal = x ^ y; unequal; unequal &= unequal - 1)
            equal--;
        return equal;
    }
    Syn *encounter(const DNA &d, int id, const Net &gate, int flags, int *e) {
        if (!sender || sender == id || time - stamp >= 9 || flags & 260)
            return nullptr;
        const auto &prior = c[sender];
        auto &n = c[id];
        int src = (flags & 16) ? successor(sender) : sender;
        e[ORIGIN] = sender;
        e[TRUE_TAG] = prior.send ^ prior.state;
        e[DONOR] = src;
        int smell = e[TAG] = c[src].send ^ prior.state;
        e[RECEPTOR] = n.accept;
        bool featureless = flags & 2048;
        int affinity = e[AFFINITY] = featureless ? 4 : matches(smell, n.accept);
        int vacant = -1, best = -1, strength = 6;
        for (int ix = 2; ix >= 0; ix--) {
            const auto &r = n.input[ix];
            if (!r.from)
                vacant = ix;
            else {
                e[INBOUND]++;
                if (r.from != sender)
                    continue;
                int m = featureless ? 8 : matches(r.motif, smell);
                if (m >= 7 && m >= strength) {
                    best = ix;
                    strength = m;
                }
            }
        }
        if (best < 0) {
            if (vacant < 0)
                return nullptr;
            int threshold = 4 * (4 - affinity) + 2 * (time - stamp - 1) - n.load / 2;
            e[GROW] = gate(d, 3) - threshold;
            if (e[GROW] <= 0)
                return nullptr;
            e[BINDCOST] = 60;
            if (!pay(60, 2, e))
                return nullptr;
            best = vacant;
            e[HOOK] = best + 1;
            auto &r = n.input[best];
            r.from = sender;
            r.motif = smell;
            r.power = affinity + 8;
            strength = 8;
            contacts++;
        }
        e[CONTACT] = best + 1;
        auto &r = n.input[best];
        e[POWER] = r.power;
        r.power = min(32, r.power + strength - 6);
        r.silence = 0;
        e[POTENT] = r.power - e[POWER];
        if (flags & 2)
            return nullptr;
        e[SPINE] = 1 + best;
        e[HEIGHT] = min(prior.length + 1, 255);
        e[MESSAGE] = prior.output;
        e[GAIN] = clamp(gate(d, 12) + 16, 0, 36);
        int gain = (min(16, r.power) * e[GAIN]) / 16;
        e[BLEND] = min(gain, 32) * strength / 8;
        e[CASCADE] = !(flags & 4096) && gate(d, 13) > 0;
        e[PLASTIC] = gate(d, 15) > 0;
        e[GUIDE] = clamp(gate(d, 10), 0, 32);
        return &r;
    }

    void sense(const DNA &d, int tex, U rng, int flags, int *e) {
        e[COIN] = int(rng);
        e[TOKEN] = tex;
        e[PRE] = sender;
        int address = select(d, tex, rng, flags, e);
        if (!address)
            return;
        assert(in[address]);
        e[ACTIVE] = address;
        auto &n = c[address];
        auto h = local(d, address, n.address != tex);
        const Syn *active = encounter(d, address, h, flags, e);
        if (money <= 0)
            return;
        e[PULSE] = n.output;
        e[TENSION] = n.load;
        e[AIM] = clamp(24 + h(d, 11), 1, 80);
        e[AFTER] = clamp(10 + h(d, 5) / 4, 1, 16);
        int curiosity = clamp(18 + h(d, 6), -32, 96);
        int variation = clamp(5 + h(d, 7) / 3, 0, 48);
        int caution = clamp(16 + h(d, 8) / 2, 0, 64);
        int plan = flags & 12 ? 0 : clamp(h(d, 9), 0, 64);
        int scores[6], simple[6], extra[6]{}, traffic[6]{};
        for (int k = 0; k < 6; k++) {
            U r = avalanche(rng + U(k + 1) * 0x9123b007u);
            int value = n.value[k] + ((n.history & (1 << k)) ? 0 : curiosity);
            if (active) {
                int target = active->log[k] ? active->log[k] : curiosity;
                traffic[k] = (target - value) * e[BLEND] / 32 + e[MESSAGE] * n.value[k] / 1024;
            }
            int amplitude = value + variation * (int(r % 33) - 16) / 16 - caution * n.hurt[k] / 16;
            simple[k] = amplitude * 256 + int(r / 16777216);
            scores[k] = simple[k] + traffic[k] * 256;
            if (!n.reliability[k] || at[n.future[k]] == 0 || at[n.future[k]] == address)
                continue;
            e[POSSIBLE] += 1 << k;
            if (!plan)
                continue;
            e[READSET] += 1 << k;
            e[READS]++;
            e[BURDEN] += 8;
            if (!pay(8, 3, e)) {
                // A fatal query interrupts a scan. The public trace holds the
                // provisional adjustment of the leading *completed* prefix only.
                // No score from k, motor command, private write or future read.
                if (k) {
                    for (int j = 0; j < k; ++j)
                        scores[j] += extra[j];
                    int lead = int(std::max_element(scores, scores + k) - scores);
                    e[ADJ] = extra[lead] / 256;
                    e[DENDRITE] = traffic[lead];
                }
                return;
            }
            if (!(flags & 8192))
                extra[k] = 256 * (plan * c[at[n.future[k]]].estimate / 24);
        }
        auto argmax = [](const int *a) { return int(std::max_element(a, a + 6) - a); };
        e[BEFORE] = argmax(scores);
        for (int i = 0; i < 6; i++) {
            scores[i] += extra[i];
            simple[i] += extra[i];
        }
        int motor = e[BET] = argmax(scores);
        e[FIRSTPICK] = argmax(simple);
        e[REDIRECT] = motor != e[FIRSTPICK];
        e[ADJ] = extra[motor] / 256;
        e[DENDRITE] = traffic[motor];
        e[DRIVE] = motor ? 192 : 48;
        if (!pay(e[DRIVE], 4, e))
            return;
        focus = address;
        e[ACT] = motor + 1;
        n.history |= 1 << motor;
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
        int key = e[ACT] - 1, old = n.value[key];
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
            n.state = n.length = 0;
            if (e[CASCADE]) {
                n.state = e[TAG];
                n.length = e[HEIGHT];
            }
            e[RELEASE] = n.send ^ n.state;
            e[REWIRED] = n.length;
            sender = focus;
            choice = key;
            stamp = time;
            break;
        case EMPTY:
            sender = 0;
            break;
        default: {
            int impulse = -e[AIM];
            if (evt == MEAL)
                impulse = min(net / 240, 112);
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
            n.reliability[key] = 0;
            n.output = impulse;
            temper = approach(temper, impulse, 5);
            n.load = min(48, n.load * 3 / 4 + max(0, (old - impulse) / 8));
            if (evt != STALL || n.estimate <= 0)
                n.estimate = approach(n.estimate, impulse, evt == STALL ? 3 : rate);
            if (e[SPINE]) {
                assert(!(flags & 262));
                auto &r = n.input[e[SPINE] - 1];
                assert(r.from == sender);
                int prev = e[MEMORY] = r.log[key];
                r.log[key] = approach(prev, impulse, rate);
                e[SYNDELTA] = r.log[key] - prev;
                if (e[PLASTIC] && impulse > 0) {
                    for (int m = 1; m < 256; m *= 2) {
                        if ((e[TAG] ^ n.accept) & m) {
                            n.accept ^= m;
                            break;
                        }
                    }
                }
                if (prev > 0 && impulse < 0) {
                    int prior = r.power;
                    r.power = max(1, r.power - 5);
                    e[WEAK] += prior - r.power;
                }
                if (evt != STALL && e[GUIDE]) {
                    auto &source = c[sender];
                    int was = source.value[choice];
                    int weight = max(1, (rate * e[GUIDE] + 15) / 32);
                    source.value[choice] = approach(was, impulse, weight);
                    source.load = min(48, 3 * source.load / 4 + max((source.output - impulse) / 8, 0));
                    source.output = impulse;
                    source.estimate = approach(source.estimate, impulse, weight);
                    e[TRACEBACK] = sender;
                    e[SPREAD] = source.value[choice] - was;
                }
            }
            if (evt != STALL)
                sender = 0;
        }
        }
        e[NEWSCORE] = n.value[key];
        e[NEWFEAR] = n.hurt[key];
        e[INTEGER] = (n.value[key] != old || e[SPREAD] || e[SYNDELTA]);
    }
    void conclude(bool end, int *e) {
        if (money > 0 && end)
            sender = 0;
        e[COUNT1] = body;
        e[EDGES1] = contacts;
        e[END] = money;
        e[Y1] = reserve;
        e[TRAIL] = int(U(sender) + U(choice) * 256 + U(pain) * 65536 + U(Byte(temper)) * 16777216);
        e[LASTCODE] = int(U(focus) + 256u * scan + 65536u * started + 16777216u * Byte(time));
    }
    void dump(Byte *p) const {
        auto small = [&](int off, U value) {
            p[off] = Byte(value);
            p[off + 1] = Byte(value >> 8);
        };
        auto large = [&](int off, U value) {
            small(off, value);
            small(off + 2, value >> 16);
        };
        large(0, U(money));
        small(4, time);
        small(6, reserve);
        std::memset(p + 8, 0, 8);
        p[16] = body;
        p[17] = focus;
        p[18] = sender;
        p[19] = choice;
        p[20] = pain;
        p[21] = Byte(temper);
        p[22] = scan;
        p[23] = started;
        large(24, contacts);
        large(28, stamp);
        for (int j = 0; j < 256; j++)
            p[32 + j] = at[j];
        for (int k = 1; k <= 32; k++) {
            if (in[k])
                p[8 + (k - 1) / 8] |= 1 << ((k - 1) % 8);
            int pos = 288 + 70 * (k - 1);
            const auto &n = c[k];
            for (int j = 0; j < 6; j++) {
                p[pos + j] = Byte(n.value[j]);
                p[pos + j + 6] = n.hurt[j];
                p[pos + j + 12] = n.future[j];
                p[pos + j + 18] = n.reliability[j];
            }
            p[pos + 24] = n.address;
            p[pos + 25] = n.behind;
            p[pos + 26] = n.load;
            p[pos + 27] = n.uses;
            p[pos + 28] = n.history;
            p[pos + 29] = n.send;
            p[pos + 30] = n.accept;
            p[pos + 31] = n.state;
            p[pos + 32] = Byte(n.asymmetry);
            p[pos + 33] = Byte(n.output);
            p[pos + 34] = Byte(n.estimate);
            p[pos + 35] = n.length;
            small(pos + 36, n.date);
            small(pos + 38, n.created);
            for (const auto &r : n.input) {
                int off = pos + 40 + 10 * int(&r - n.input);
                p[off] = r.from;
                p[off + 1] = r.motif;
                p[off + 2] = r.power;
                p[off + 3] = r.silence;
                for (int j = 0; j < 6; j++)
                    p[off + 4 + j] = Byte(r.log[j]);
            }
        }
    }
    void check() const {
        assert(body > 0 && body <= 32 && in[focus] && (!sender || in[sender]) && reserve >= 0 &&
               reserve <= 3840);
        if (!started) {
            assert(body == 1 && !contacts);
            return;
        }
        bool seen[33]{};
        int count = 0, total = 0;
        for (int x = 0; x < 256; x++) {
            int i = at[x];
            while (i) {
                assert(i <= 32 && in[i] && !seen[i] && c[i].address == x);
                seen[i] = true;
                ++count;
                i = c[i].behind;
            }
        }
        assert(count == body);
        for (int i = 1; i <= 32; i++) {
            assert(seen[i] == in[i]);
            for (const Syn &s : c[i].input) {
                if (s.from) {
                    assert(s.from <= 32 && in[i] && in[s.from] && i != s.from && s.power >= 1 &&
                           s.power <= 32);
                    ++total;
                } else
                    assert(!s.power && !s.motif && !s.silence);
            }
        }
        assert(total == contacts);
    }
};
} // namespace mg5::audit
