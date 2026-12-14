#pragma once
#include "format.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
// Integer oracle. No accelerator bodies, helpers or environment includes.
// Expanded state, direct products and explicit wire serialization.
namespace mg6::audit {
using std::clamp;
using std::max;
using std::min;
inline U avalanche(U x) {
    auto xor_top = [](U q, int l) { return q ^ (q >> l); };
    return xor_top(2221713035u * xor_top(2146121005u * xor_top(x, 16), 15), 16);
}
inline int progress(int old, int goal, int fraction) {
    int step = (std::abs(old - goal) * fraction + 15) / 16;
    return goal < old ? old - step : old + step;
}
inline int pack(int a, int b, int c, int d) {
    return int(U(Byte(d)) * 16777216u + 65536u * Byte(c) + 256u * Byte(b) + Byte(a));
}
inline int agreement(int a, int b) { return 8 - __builtin_popcount(U(a ^ b)); }
struct Link {
    int from = 0, signature = 0, weight = 0, delay = 0;
    int memory[6]{};
};
struct Unit {
    int value[6]{}, risk[6]{}, r[6]{};
    int sense = 0, duration = 0, action = 0, admit = 0, send = 0, accept = 0;
    int address = 0, visits = 0, history = 0, conflict = 0;
    int time = 0, birthday = 0, written = 0, started = 0;
    int bit = 0, steps = 0, key = 0, strength = 0;
    int output = 0, average = 0, changes = 0, adapt = 0;
    Link in[5]{};
    int output_tuple() const { return pack(sense, duration, action, admit); }
    int life() const { return duration * duration / 12 + 1; }
    bool alive(int now, int policy) const {
        int limit = life();
        if (policy & 65536)
            limit = min(8, limit);
        return written > 0 && written + limit >= now;
    }
    void decode(const DNA &p) {
        int gate[20]{};
        for (int j = 0; j < 20; j++) {
            auto w = p.w + 192 + j * 8;
            int net = 16 * w[0] + w[7] * (r[0] * r[1] / 32);
            for (int k = 0; k < 6; k++)
                net += r[k] * w[k + 1];
            gate[j] = j < 4 ? clamp(16 + net / 32, 0, 32) : int(net > 0);
        }
        sense = gate[0];
        duration = gate[1];
        action = gate[2];
        admit = gate[3];
        send = accept = 0;
        for (int j = 7; j >= 0; --j) {
            send = 2 * send + gate[4 + j];
            accept = 2 * accept + gate[12 + j];
        }
    }
};
struct Signal {
    int x[16]{};
    int operator()(const DNA &p, int j) const {
        int v = 0;
        const Signed *w = p.w + 16 * j;
        for (int b = 0; b < 16; b++)
            v += w[b] * x[b];
        return clamp(v / 16, -96, 96);
    }
};
struct Animal {
    Unit c[33]{};
    bool in[33]{};
    int money = 288000, time = 0, reserve = 3840, body = 1, focus = 1, cursor = 0;
    int ready = 0, pain = 0, mood = 0, adapted = 0, contacts = 0, updates = 0;
    explicit Animal(bool noreserve = false) {
        in[1] = true;
        if (noreserve)
            reserve = 0;
    }
    int following(int k) const {
        do
            k = k == 32 ? 1 : k + 1;
        while (!in[k]);
        return k;
    }
    bool clock(int *e) {
        e[CASH] = money;
        e[TIME] = ++time;
        e[COUNT0] = body;
        e[EDGES0] = contacts;
        e[Y0] = reserve;
        if (time > 128)
            reserve = 0;
        money -= 96 + 4 * body + contacts;
        e[THEN] = money;
        if (money <= 0)
            e[DIED] = 1;
        return money > 0;
    }
    void fold(const DNA &d, int restrictions, int *e) {
        if (restrictions & 65536) {
            for (int j = 1; j <= 32; j++)
                if (in[j] && c[j].written > 0 && c[j].written + 8 < time) {
                    c[j].written = c[j].started = c[j].strength = c[j].steps = c[j].bit = c[j].key =
                        c[j].output = 0;
                }
        }
        if (adapted || !(restrictions & (16384 | 262144)))
            return;
        int totals[6]{}, seq[32]{}, before[32][6]{}, n = 0;
        for (int i = 1; i <= 32; i++)
            if (in[i]) {
                seq[n] = i;
                for (int j = 0; j < 6; ++j)
                    totals[j] += before[n][j] = c[i].r[j];
                ++n;
            }
        for (int k = 0; k < n; k++) {
            auto &u = c[seq[k]];
            int old = u.output_tuple(), sender = u.send, receiver = u.accept;
            for (int j = 0; j < 6; ++j) {
                int v = restrictions & 16384 ? totals[j] / n : before[(k + 1) % n][j];
                e[MUTED] += std::abs(u.r[j] - v);
                u.r[j] = v;
            }
            u.decode(d);
            if (old != u.output_tuple() || u.send != sender || u.accept != receiver)
                ++e[CLAMPED];
        }
        adapted = 1;
    }
    Signal inputs(const Unit &a, bool missing) const {
        return Signal{{16, missing ? 16 : 0, a.conflict, min(32, (time - a.time) / 8), min(32, money / 10800),
                       body, min(a.visits, 32), a.average / 4, a.output / 4, mood / 4, a.r[0], a.r[1], a.r[2],
                       a.r[3], a.r[4], a.r[5]}};
    }
    int label(int k, int flags) const { return c[k].bit ^ c[flags & 16 ? following(k) : k].send; }
    int match(const Link &l, int flags) const {
        if (flags & 2048)
            return 8;
        return agreement(label(l.from, flags), l.signature);
    }
    void internal(int i, int flags, int *e) {
        Unit &n = c[i];
        if (n.admit <= n.sense || (flags & (2 + 4 + 256 + 131072)))
            return;
        int chosen = -1, top = -1;
        for (int j = 4; j >= 0; j--) {
            auto &l = n.in[j];
            if (!l.from || !c[l.from].alive(time, flags) || c[l.from].written <= n.written)
                continue;
            int fit = match(l, flags);
            if (fit < 7)
                continue;
            int score = l.weight / 4 + fit + n.admit - n.sense;
            if (score >= top) {
                chosen = j;
                top = score;
            }
        }
        if (top < (n.alive(time, flags) ? 12 + n.duration / 2 : 9))
            return;
        int x = n.in[chosen].from;
        const auto &other = c[x];
        n.output = other.output;
        n.bit = label(x, flags);
        n.steps = min(255, 1 + other.steps);
        n.strength = clamp(other.strength / 2 + n.duration, 1, 127);
        n.started = other.started;
        n.written = time;
        n.key = 0;
        updates++;
        e[RELAY_PIN] = chosen + 1;
        e[BACKGROUND] = i;
        e[RELAY_SRC] = x;
        e[RELAY_CODE] = n.bit;
        e[RELAY_AGE] = time - n.started;
    }
    void cycle(const DNA &d, int flags, int *e) {
        e[HARVEST] = cursor = following(cursor);
        auto &u = c[cursor];
        Signal s = inputs(u, false);
        if (cursor != focus && (time - u.time) >= 3) {
            int exit = s(d, 23);
            e[TRIMVOTE] = exit;
            if (exit > 0 && !(flags & (32 + 1024))) {
                for (int k = 1; k < 33; k++)
                    if (in[k])
                        for (Link &l : c[k].in) {
                            if (l.from && (k == cursor || l.from == cursor)) {
                                ++e[DROPPED];
                                l = Link{};
                                contacts--;
                            }
                        }
                in[cursor] = false;
                --body;
                u = Unit{};
                e[RECYCLE] = cursor;
                return;
            }
        }
        if (!(flags & (4096 + 16384))) {
            e[OLD_FATE] = u.output_tuple();
            int ligand = u.send, receptor = u.accept;
            for (int j = 5; j >= 0; j--) {
                int change = s(d, 6 + j);
                if (change >= 7 && u.r[j] < 32) {
                    u.r[j]++;
                    e[REGULATED]++;
                }
                if (change <= -7 && u.r[j] > -32) {
                    u.r[j]--;
                    e[REGULATED]++;
                }
            }
            if (e[REGULATED]) {
                u.changes = min(255, 1 + u.changes);
                u.decode(d);
            }
            e[NEW_FATE] = u.output_tuple();
            e[PLASTIC] = ligand != u.send || receptor != u.accept;
        }
        int snip = s(d, 24);
        for (int j = 0; j < 5; j++) {
            Link &l = u.in[j];
            if (!l.from)
                continue;
            if (l.delay > 0) {
                int prev = l.weight;
                l.weight = max(1, l.weight - 1 - l.delay / 4);
                e[WEAK] += prev - l.weight;
            }
            l.delay = min(255, l.delay + 1);
            if (!(flags & (32 + 512)) && l.delay >= 2 && snip + 4 * min(12, l.delay) > l.weight) {
                l = Link{};
                --contacts;
                e[SNIP] += 1 << j;
                e[TRIMMED]++;
            }
        }
        if (contacts)
            internal(cursor, flags, e);
    }
    int recruit(const DNA &d, int tex, int flags, int *e) {
        if (!ready) {
            ready = 1;
            c[1].address = tex;
            c[1].decode(d);
        }
        if (flags & 4)
            return focus;
        cycle(d, flags, e);
        bool novel = true;
        int id = 0, top = -99999;
        for (int j = 32; j >= 1; j--)
            if (in[j]) {
                const auto &u = c[j];
                int fit = agreement(tex, u.address);
                if (fit == 8)
                    novel = false;
                int score = (3 * fit - 14) * u.sense + u.action / 2 - u.conflict;
                if (score >= top) {
                    id = j;
                    top = score;
                }
            }
        auto &old = c[id];
        e[VOLTAGE] = top;
        e[INPUT_FIT] = agreement(tex, old.address);
        if (!novel && old.conflict < 8)
            return id;
        auto s = inputs(old, novel);
        e[NEWVOTE] = s(d, 22);
        if (body == 32 || (flags & 1) || e[NEWVOTE] <= 0) {
            if (novel && old.sense >= 25 && old.conflict >= 5) {
                int k = 1;
                while (!((tex ^ old.address) & k))
                    k *= 2;
                old.address ^= k;
                old.adapt = min(old.adapt + 1, 255);
            }
            return id;
        }
        int residual = max(0, 480 - reserve);
        money -= residual;
        reserve -= 480 - residual;
        e[CHARGE] = residual;
        e[EMBRYO] = 480 - residual;
        if (money <= 0) {
            e[DIED] = 2;
            return 0;
        }
        int i = 1;
        while (in[i])
            ++i;
        in[i] = true;
        ++body;
        auto &child = c[i];
        bool same = tex == old.address;
        child.address = tex;
        child.birthday = time;
        old.conflict /= 2;
        for (int j = 5; j >= 0; j--) {
            int step = flags & (4096 + 16384) ? 0 : clamp(s(d, j), -24, 24);
            child.r[j] = clamp(old.r[j] + step, -32, 32);
            old.r[j] = clamp(old.r[j] - step / 2, -32, 32);
            e[LOCAL_DIFF] += std::abs(child.r[j] - old.r[j]);
            if (same) {
                child.value[j] = old.value[j] / 4;
                child.risk[j] = old.risk[j];
            }
        }
        old.decode(d);
        child.decode(d);
        e[BABY] = i;
        e[MOTHER] = same ? -id : id;
        e[WOKE] = child.output_tuple() != old.output_tuple() || child.send != old.send ||
                  child.accept != old.accept;
        return i;
    }

    int synaptic(const DNA &d, int id, const Signal &s, int flags, int *e) {
        if (flags & (4 + 256))
            return 0;
        auto &crown = c[id];
        int rank = -10000, origin = 0;
        for (int j = 32; j > 0; j--) {
            if (!in[j] || j == id || !c[j].alive(time, flags))
                continue;
            const auto &v = c[j];
            int fit = (flags & 2048) ? 4 : agreement(crown.accept, label(j, flags));
            int points = 2 * (v.duration + v.written - time) + v.strength + fit * (crown.admit / 8 + 1);
            if (v.written >= time - 1)
                points += 3 * crown.sense;
            if (points >= rank) {
                origin = j;
                rank = points;
                e[AFFINITY] = fit;
            }
        }
        if (!origin)
            return 0;
        Unit &p = c[origin];
        int code = label(origin, flags);
        e[TAG] = code;
        e[TRUE_TAG] = p.send ^ p.bit;
        e[ORIGIN] = origin;
        e[PRE] = rank;
        e[SOURCE_GAP] = time - p.written;
        e[INPUT_GAP] = time - p.started;
        e[DONOR] = flags & 16 ? following(origin) : origin;
        e[RECEPTOR] = crown.accept;
        int index = -1, free = -1, quality = 6;
        for (int pos = 4; pos >= 0; pos--) {
            auto &link = crown.in[pos];
            if (!link.from)
                free = pos;
            else
                e[INBOUND]++;
            if (link.from == origin) {
                e[EXISTING] = 1;
                if (match(link, flags & ~16) >= 7)
                    e[UNSHIFTED] = 1;
            }
            if (link.from == origin && match(link, flags) >= 7 && match(link, flags) >= quality) {
                quality = match(link, flags);
                index = pos;
            }
        }
        if (index < 0 && free >= 0) {
            int test = s(d, 25) + 4 * e[AFFINITY] - 24 + crown.admit / 2;
            e[GROW] = test;
            if (!(flags & 32768) && test > 0) {
                money -= 60;
                e[BINDCOST] = 60;
                if (money <= 0) {
                    e[DIED] = 2;
                    return 0;
                }
                index = free;
                auto &entry = crown.in[index];
                entry.from = origin;
                entry.signature = code;
                entry.weight = 8 + e[AFFINITY];
                ++contacts;
                e[HOOK] = index + 1;
                quality = 8;
            }
        }
        if (index < 0)
            return 0;
        auto &edge = crown.in[index];
        e[CONTACT] = index + 1;
        e[POWER] = edge.weight;
        edge.weight = min(32, edge.weight + quality - 6);
        edge.delay = 0;
        e[POTENT] = edge.weight - e[POWER];
        if (flags & 2)
            return 0;
        e[SPINE] = index + 1;
        e[MESSAGE] = p.output;
        e[HEIGHT] = min(p.steps + 1, 255);
        e[GAIN] = crown.admit;
        e[BLEND] = quality * (min(16, edge.weight) * crown.admit / 16) / 8;
        e[GUIDE] = clamp(s(d, 30), 0, 32);
        return e[SPINE];
    }
    void imaginary(const Unit &n, int command, int flags, int *e, int *increment) {
        if (command <= 0 || flags & (2 + 4 + 8 + 256) || !contacts)
            return;
        int amount = 0, slots[5]{};
        for (int j = 0; j < 5; j++) {
            const auto &l = n.in[j];
            if (l.from && c[l.from].alive(time, flags) && match(l, flags) >= 7) {
                slots[amount++] = j;
                e[POSSIBLE] += 1 << j;
            }
        }
        if (!amount)
            return;
        e[READSET] = 1 << slots[0];
        e[READS] = 1;
        money -= 8;
        e[BURDEN] = 8;
        if (money <= 0) {
            e[DIED] = 3;
            return;
        }
        int voltage = n.alive(time, flags) ? n.duration * n.output / 32 : 0;
        e[RESIDUE] = voltage;
        e[VIRTUAL] = amount;
        e[EXTRA] = amount - (e[SPINE] > 0);
        e[VIRTUAL_SOURCE] = n.in[slots[amount - 1]].from;
        if (flags & 8192)
            return;
        for (int a = 0; a < 6; a++) {
            int ripple = 0;
            for (int j = 0; j < amount; j++) {
                const auto &l = n.in[slots[j]];
                const auto &u = c[l.from];
                int field = clamp(32 + u.output / 8 + voltage / 8 - (time - u.written) / 4, 1, 56);
                int change = clamp(l.weight * (l.memory[a] - n.value[a]) / 32, -96, 96);
                ripple += clamp(voltage + field * change / 32, -112, 112) - voltage;
            }
            increment[a] = clamp(ripple * min(48, command) * n.action / (1024 * amount), -96, 96);
        }
    }
    void sense(const DNA &d, int tex, U random, int flags, int *e) {
        e[TOKEN] = tex;
        e[COIN] = int(random);
        int elected = recruit(d, tex, flags, e);
        if (!elected)
            return;
        e[ACTIVE] = elected;
        Unit &n = c[elected];
        auto s = inputs(n, n.address != tex);
        e[AFF_INPUT] = n.sense;
        e[TAU] = n.life();
        e[EFFERENT] = n.action;
        e[REWRITE] = n.admit;
        e[PULSE] = n.output;
        e[TENSION] = n.conflict;
        e[STAMP] = n.written;
        if (n.written)
            e[CARRIER_AGE] = time - n.written;
        e[REFRACT] = min(56, time - n.time);
        e[INGRESS] = n.alive(time, flags);
        int attached = synaptic(d, elected, s, flags, e);
        if (money <= 0)
            return;
        e[AFTER] = clamp(10 + s(d, 26) / 4, 1, 16);
        e[AIM] = 24 + n.action / 2 + n.conflict / 2;
        e[CASCADE] = s(d, 31);
        int incentive = clamp(18 + s(d, 27), -32, 96);
        int variance = clamp(5 + s(d, 28) / 3, 0, 48);
        int change[6]{}, local[6]{}, joint[6]{}, full[6]{}, syn[6]{};
        imaginary(n, s(d, 29), flags, e, change);
        if (money <= 0)
            return;
        for (int a = 0; a < 6; a++) {
            int gain = n.value[a] + (n.history & (1 << a) ? 0 : incentive);
            if (attached) {
                int outcome = n.in[attached - 1].memory[a];
                syn[a] = ((outcome ? outcome : incentive) - gain) * e[BLEND] / 32;
                syn[a] += n.value[a] * e[MESSAGE] * n.admit / 16384;
            }
            U sample = avalanche(random + U(a + 1) * 0x9123b007u);
            int error = (int(sample % 33) - 16) * variance / 16;
            int basic = gain - n.risk[a] * (8 + n.sense) / 24;
            local[a] = basic * n.action * 16 + 256 * error + int(sample / 16777216u);
            joint[a] = local[a] + 16 * n.action * syn[a];
            full[a] = joint[a] + 256 * change[a];
        }
        auto winner = [](int *v) { return int(std::max_element(v, v + 6) - v); };
        e[FIRSTPICK] = winner(local);
        e[POST_DIRECT] = e[BEFORE] = winner(joint);
        e[HYPOTHESIS] = change[e[BEFORE]];
        e[REDIRECT] = int(e[BEFORE] != e[FIRSTPICK]);
        int decision = e[BET] = winner(full);
        e[DENDRITE] = syn[decision];
        e[ADJ] = change[decision];
        e[DRIVE] = decision == 0 ? 48 : 192;
        money -= e[DRIVE];
        if (money <= 0) {
            e[DIED] = 4;
            return;
        }
        focus = elected;
        e[ACT] = decision + 1;
        n.visits = min(255, n.visits + 1);
        n.time = time;
        n.history |= 1 << decision;
    }
    void hear(int kind, int reward, int next, int /*flags*/, int *e) {
        e[OUT] = kind;
        e[NET] = reward;
        e[NEXT] = next;
        money += reward;
        if (money <= 0) {
            e[DIED] = 5;
            return;
        }
        int a = e[ACT] - 1;
        auto &n = c[focus];
        const int old = n.value[a], eta = e[AFTER], slot = e[SPINE];
        pain /= 2;
        if (kind != 1 && kind != 6) {
            int y = -e[AIM];
            if (kind == 5)
                y = min(reward / 240, 112);
            else if (kind == 4)
                y = -100;
            else if (kind == 3)
                y = max(-96, 2 * y);
            e[TARGET] = y;
            n.value[a] = progress(old, y, eta);
            e[EFFECT] = n.value[a] - old;
            int hazard = kind == 4 ? 112 : 0;
            n.risk[a] = progress(n.risk[a], hazard, eta);
            pain = max(pain, hazard);
            mood = progress(mood, y, 5);
            n.conflict = min(48, 3 * n.conflict / 4 + max(0, (old - y) / 8));
            n.average = progress(n.average, y, kind == 2 ? 3 : eta);
            if (slot) {
                auto &syn = n.in[slot - 1];
                int memory = e[MEMORY] = syn.memory[a];
                syn.memory[a] = progress(memory, y, eta);
                e[SYNDELTA] = syn.memory[a] - memory;
                if (memory > 0 && y < 0) {
                    int before = syn.weight;
                    syn.weight = max(1, before - 5);
                    e[WEAK] += before - syn.weight;
                }
                Unit &p = c[syn.from];
                if (kind != 2 && e[GUIDE] && p.written && p.key) {
                    int &entry = p.value[p.key - 1];
                    int before = entry;
                    entry = progress(before, y, clamp((eta * e[GUIDE] + 15) / 32, 1, 16));
                    e[SPREAD] = entry - before;
                    e[TRACEBACK] = syn.from;
                }
            }
        }
        if (kind == 1 || ((kind == 5 || kind == 6) && next >= 0)) {
            int oldpressure = e[INGRESS] ? n.duration : 0;
            bool inherit = slot && n.admit + e[CASCADE] >= max(n.sense, oldpressure);
            if (inherit || n.sense >= oldpressure) {
                n.bit = inherit ? e[TAG] : (n.sense ? e[TOKEN] : 0);
                n.steps = inherit ? e[HEIGHT] : 0;
                n.written = time;
                n.started = inherit ? c[e[ORIGIN]].started : time;
                n.strength = clamp(n.duration + 12 + e[REFRACT] - n.sense / 2, 1, 127);
                n.output = inherit ? (old + e[MESSAGE]) / 2 : old;
                n.key = a + 1;
                e[WRITTEN] = 1;
                e[REWIRED] = inherit;
                ++updates;
            }
            e[EMITTED] = n.bit;
            e[RELEASE] = n.bit ^ n.send;
            e[AGE_MAX] = time - n.started;
        }
        e[NEWSCORE] = n.value[a];
        e[NEWFEAR] = n.risk[a];
        e[INTEGER] = int(old != n.value[a] || e[SPREAD] || e[SYNDELTA]);
    }
    void conclude(bool /*end_of_lap*/, int *e) const {
        e[END] = money;
        e[COUNT1] = body;
        e[EDGES1] = contacts;
        e[Y1] = reserve;
        e[TRAIL] = pack(updates, adapted, pain, mood);
        e[LASTCODE] = pack(focus, cursor, ready, time);
    }

    void dump(Byte *p) const {
        auto wide = [p](int off, int v) {
            U x = U(v);
            for (int j = 0; j < 4; j++, x >>= 8)
                p[off + j] = Byte(x);
        };
        auto narrow = [p](int off, int v) {
            p[off] = Byte(v);
            p[off + 1] = Byte(v / 256);
        };
        wide(0, money);
        narrow(4, time);
        narrow(6, reserve);
        wide(8, 0);
        wide(12, 0);
        wide(16, pack(body, focus, cursor, ready));
        wide(20, pack(pain, mood, adapted, 0));
        wide(24, contacts);
        wide(28, updates);
        for (int i = 1; i <= 32; ++i) {
            int b = 32 + 94 * (i - 1);
            if (!in[i]) {
                std::memset(p + b, 0, 94);
                continue;
            }
            p[8 + (i - 1) / 8] |= 1 << ((i - 1) % 8);
            const auto &n = c[i];
            for (int j = 0; j < 6; j++) {
                p[b + j] = Byte(n.value[j]);
                p[b + 6 + j] = Byte(n.risk[j]);
                p[b + 12 + j] = Byte(n.r[j]);
            }
            wide(b + 18, n.output_tuple());
            p[b + 22] = n.send;
            p[b + 23] = n.accept;
            wide(b + 24, pack(n.address, n.visits, n.history, n.conflict));
            narrow(b + 28, n.time);
            narrow(b + 30, n.birthday);
            narrow(b + 32, n.written);
            narrow(b + 34, n.started);
            wide(b + 36, pack(n.bit, n.steps, n.key, n.strength));
            wide(b + 40, pack(n.output, n.average, n.changes, n.adapt));
            for (int j = 0; j < 5; j++) {
                int address = b + 44 + 10 * j;
                const Link &l = n.in[j];
                wide(address, pack(l.from, l.signature, l.weight, l.delay));
                for (int k = 0; k < 6; k++)
                    p[address + 4 + k] = Byte(l.memory[k]);
            }
        }
    }
    void check() const {
        assert(body >= 1 && body <= 32 && in[focus] && (ready || body == 1));
        assert(reserve >= 0 && reserve <= 3840);
        int count = 0, links = 0;
        for (int j = 1; j <= 32; ++j) {
            count += int(in[j]);
            auto &n = c[j];
            for (int x : n.r)
                assert(x >= -32 && x <= 32);
            assert(n.started <= n.written && n.written <= time && n.time <= time);
            for (auto &l : n.in)
                if (l.from) {
                    assert(in[j] && j != l.from && l.from <= 32 && in[l.from] && l.weight > 0 &&
                           l.weight <= 32);
                    ++links;
                } else
                    assert(!l.delay && !l.weight && !l.signature);
        }
        assert(count == body && links == contacts);
    }
};
} // namespace mg6::audit
