#pragma once
#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <string.h>
#ifdef __CUDACC__
#define V3 __host__ __device__ __forceinline__
#else
#define V3 inline
#endif
namespace v3 {
using U = uint32_t;
using B = uint8_t;
using S = int8_t;
using H = uint16_t;
constexpr int WEIGHTS = 284, SPACE = 464, START = 512 * 64, WORDS = 48, COLS = 48;
enum Cut : int { NORMAL = 0, NO_PLAN = 1, NO_BRANCH = 2, NO_PRUNE = 3, BILL = 4 };
enum Counter : int {
    ENERGY,
    SURPLUS,
    TICKS,
    MOVES,
    BASE,
    UPKEEP,
    THINK,
    MOTION,
    FOOD,
    INJURY,
    HITS,
    ATTACKS,
    PLANS,
    VETO,
    SLEEPS,
    WAKES,
    EVICT,
    BIRTH,
    UPDATE,
    ZERO,
    TRANSFER,
    ACTIVE,
    LOAD,
    RECEIPTS,
    HIGH,
    LOW,
    DEATH,
    ALIVE,
    HASH,
    PARALLEL,
    PREDICT,
    CORRECT,
    RETIRED,
    DRIFT,
    HEAVY,
    INVALID,
    BUILD,
    PARENT_BIRTH,
    IDLE,
    LEAD_ZERO,
    PRUNES,
    CLAIM,
    DENIED,
    REST,
    QUERIED,
    BORROW,
    PARENT_RENT,
    DEACT_RENT
};
struct Gene {
    U g[WEIGHTS / 4];
};
static_assert(sizeof(Gene) == WEIGHTS);
struct Setting {
    U key, kind, count, noise, damage, stable, dice, pad;
};
struct Contact {
    U x, y, z;
};
struct Decision {
    int before, next, motor, flags, formed, evicted, wake, slept, parallel, transfer, valid, correct;
    int slot, at, queued, age, gate, refuse, alpha, signature;
    int price, ancestors, pruned, released, queries, borrowed, died;
    int option2, net, net2, third, final2;
    U code, mask, parents, options, signal, route;
};
struct Changes {
    U delta[2];
    int sleep, paid, fold, retired;
};
struct Stats {
    int v[COLS];
};
struct Event {
    U w[WORDS];
};
V3 int min2(int x, int y) {
    return x < y ? x : y;
}
V3 int max2(int x, int y) {
    return x > y ? x : y;
}
V3 int limit(int x, int a, int b) {
    return min2(b, max2(x, a));
}
V3 int soil(int x) {
    return limit(x, -16, 16);
}
V3 int magnitude(int x) {
    return x < 0 ? -x : x;
}
V3 int near(int x, int y) {
    return (x + (x < 0 ? -y / 2 : y / 2)) / y;
}
V3 int sig(U x) {
    return int(x & 127) - int(x & 128);
}
V3 U words(int a, int b = 0, int c = 0, int d = 0) {
    return B(a) | (U(B(b)) << 8) | (U(B(c)) << 16) | (U(B(d)) << 24);
}
V3 U pair16(int a, int b) {
    return U(H(a)) | (U(H(b)) << 16);
}
V3 U mix(U x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
V3 U roll(U seed, U at, U channel) {
    return mix(seed + 0x9e3779b9u * at + 0x6c8e9cf5u * channel);
}
V3 int bits(U n) {
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
V3 int dot(U a, U b, int start = 0) {
#ifdef __CUDA_ARCH__
    return __dp4a(int(a), int(b), start);
#else
    for (int i = 0; i < 4; i++) {
        start += sig(a) * sig(b);
        a >>= 8;
        b >>= 8;
    }
    return start;
#endif
}
V3 U maj(U x, U y, U z) {
    return (x & y) | (x & z) | (y & z);
}
struct Input {
    U x, y, z, t, h;
    V3 int direct(const U *a) const { return dot(t, a[3], dot(z, a[2], dot(y, a[1], dot(x, a[0])))); }
    V3 void project(const Gene &p) {
        h = words(soil(direct(p.g) / 16), soil(direct(p.g + 4) / 16), soil(direct(p.g + 8) / 16),
                  soil(direct(p.g + 12) / 16));
    }
    V3 int vote(const Gene &p, int j) const {
        const U *a = p.g + 16 + 5 * j;
        return dot(h, a[4], direct(a));
    }
};
struct Senses {
    U disagree[4], motion[8], previous;
    int tick;
    V3 U see(Contact x, U &mask) {
        U code = maj(x.x, x.y, x.z) & 0xffffff;
        disagree[tick % 4] = ((x.x ^ x.y) | (x.y ^ x.z)) & 0xffffff;
        motion[tick % 8] = tick ? previous ^ code : 0;
        previous = code;
        ++tick;
        U a = disagree[0], b = disagree[1], c = disagree[2], d = disagree[3];
        U reliable = 0xffffff & ~((a & b) | (c & d) | ((a | b) & (c | d)));
        U changed = 0;
        for (int j = 0; j < 8; ++j)
            changed |= motion[j];
        mask = tick >= 9 ? reliable & changed : reliable;
        for (int j = 0; j < 2; j++) {
            U half = 4095u << (12 * j);
            if (bits(mask & half) < 4)
                mask |= reliable & half;
            if (bits(mask & half) < 4)
                mask |= half;
        }
        return code;
    }
};
struct Parent {
    H key, previous;
    S q[6];
    B ready, pad;
    V3 int add(int m, int target) {
        int d = target - q[m];
        int actual = ready & (1 << m) ? near(d, 4) : d;
        ready |= B(1 << m);
        q[m] = S(q[m] + actual);
        return actual;
    }
};
struct Bank {
    Parent p[8];
    int n;
    V3 int label(U x, U mask, int &distance) {
        int k = 0, best = 13;
        x &= 4095;
        mask &= 4095;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int d = bits((p[i].key ^ x) & mask);
            if (i < n && d < best)
                best = d, k = i;
        }
        if (n < 8 && best > max2(1, bits(mask) / 6)) {
            k = n++;
            p[k].key = p[k].previous = H(x);
            best = 0;
        } else {
            auto &c = p[k];
            c.key = H(maj(c.key, c.previous, x));
            c.previous = H(x);
        }
        distance += best;
        return k;
    }
};
struct Slot {
    H last;
    B at, mark;
    S q[6];
    B counts[3], hurt, times, tail;
    B next[5], pain[5], stress, trust;
    V3 int count(int j) const { return (counts[j / 2] >> (4 * (j & 1))) & 15; }
    V3 void advance(int j) {
        int shift = 4 * (j & 1);
        if (count(j) < 15)
            counts[j / 2] = B(counts[j / 2] + (1 << shift));
    }
    V3 bool off() const { return mark & 8; }
    V3 int lead() const { return mark & 7; }
};
static_assert(sizeof(Slot) == 28 && offsetof(Slot, tail) == 15);
struct Pool {
    alignas(4) B data[SPACE];
    int n, extra, quiet;
    V3 int occupied() const { return n * 28 + extra * 6; }
    V3 Slot read(int i) const {
        Slot c;
        memcpy(&c, data + 28 * i, 28);
        return c;
    }
    V3 void put(int i, const Slot &c) { memcpy(data + 28 * i, &c, 28); }
    V3 int fine(const Slot &c, int j) const { return c.tail ? sig(data[SPACE - 6 * c.tail + j]) : 0; }
    V3 void unload(Slot &s) {
        if (!s.tail)
            return;
        if (s.tail != extra) {
            for (int j = 0; j < 6; j++)
                data[SPACE - 6 * s.tail + j] = data[SPACE - 6 * extra + j];
            for (int i = 0; i < n; i++)
                if (data[28 * i + 15] == extra)
                    data[28 * i + 15] = s.tail;
        }
        for (int j = 0; j < 6; j++)
            data[SPACE - 6 * extra + j] = 0;
        s.tail = 0;
        --extra;
    }
    V3 void remove(int i) {
        assert(i >= 0 && i < n);
        Slot c = read(i);
        quiet -= int(c.off());
        unload(c);
        if (i != n - 1)
            put(i, read(n - 1));
        put(n - 1, Slot{});
        --n;
    }
    V3 void create(int pos, int a) {
        assert(pos >= 0 && pos <= n && pos < 16 && (pos < n || occupied() + 28 <= SPACE));
        if (pos == n)
            ++n;
        else {
            Slot old = read(pos);
            quiet -= old.off();
            unload(old);
        }
        Slot c{};
        c.at = B(a);
        if (occupied() + 6 <= SPACE) {
            c.tail = B(++extra);
            for (int j = 0; j < 6; j++)
                data[SPACE - 6 * extra + j] = 0;
        }
        put(pos, c);
    }
};
struct Ticket {
    S id, at, motor, up, down, expected;
    B born, reserve;
};

struct Brain {
    Senses sensory;
    Bank l, r;
    Pool pool;
    H trace[64];
    S meal[64]; // 5 x 2-bit action scars, a 6-bit surface risk, expected local yield
    Ticket pending[2];
    int depth, fuel, last, shock, harm, baseline;
    V3 int parents() const { return l.n + r.n; }
    V3 int active() const { return pool.n - pool.quiet; }
    V3 int dormant() const { return pool.quiet; }
    V3 int load() const { return pool.occupied(); }
    V3 int age(const Slot &s) const { return min2(16, (sensory.tick - s.last + 1) / 3); }
    V3 int energy_feature() const { return soil(fuel / 4096 - 8); }
    V3 int fill_feature() const { return load() * 16 / SPACE; }
    V3 int rent() const { return parents() + 4 * active() + pool.quiet; }
    V3 int readiness(const Gene &g, int head, const Slot &c, int x, int error, int ef, int load,
                     int peer) const {
        int j = c.lead();
        Input f{words(8, c.off() * 8, j ? 8 : 0, min2(16, c.times)),
                words(age(c), soil(c.q[j]), c.stress, bits(c.hurt) * 4),
                words(soil(error), shock, harm, soil(last)), words(ef, load, peer, x), 0};
        f.project(g);
        return f.vote(g, head);
    }
    // Next sensory identity is observed before the new motor or any subsequent outcome.
    V3 void observe_next(int dest, Decision &d) {
        if (!depth)
            return;
        Ticket prev = pending[0];
        if (!prev.motor || prev.id < 0)
            return;
        Slot s = pool.read(prev.id);
        int old = s.next[prev.motor - 1];
        int conf = old >> 6, pos = old & 63;
        d.valid = conf > 0;
        d.correct = conf && pos == dest;
        int now = (!conf || (pos != dest && conf == 1)) ? (dest | 64)
                  : pos == dest                         ? (pos | min2(3, conf + 1) * 64)
                                                        : old - 64;
        d.signal = words(old, now, prev.id + 1, prev.motor + 8);
        s.next[prev.motor - 1] = B(now);
        pool.put(prev.id, s);
    }
    // The outstanding eligibility ticket is never moved. Audit at most one
    // stale slot every eight contacts, only when there is no unpaid ticket.
    V3 void prune(const Gene &g, int at, int distance, int cut, Decision &d) {
        if (cut == NO_PRUNE || depth || (sensory.tick & 7) != 1)
            return;
        int high = 0, win = -1;
        for (int i = 0; i < pool.n; i++) {
            Slot c = pool.read(i);
            if (c.at == at || sensory.tick - c.last < 8)
                continue;
            int peer = 0;
            for (int k = 0; k < pool.n; k++)
                if (k != i && pool.data[k * 28 + 2] == c.at) {
                    peer = 8;
                    break;
                }
            int v = readiness(g, 10, c, distance, c.stress, energy_feature(), fill_feature(), peer);
            if (v > high)
                win = i, high = v;
        }
        if (win >= 0) {
            int was = load();
            d.pruned = win + 1;
            pool.remove(win);
            d.released = was - load();
        }
    }
    V3 int choose_slot(const Gene &g, int a, int distance, int ef, int load, int cut, Decision &d) {
        int available = -1, alternative = -1, merit = 0, asleep = 0;
        int reserved = depth ? pending[0].id : -1;
        bool busy = false;
        B *data = pool.data;
        for (int i = 0; i < pool.n; i++) {
            if (data[i * 28 + 2] != a)
                continue;
            if (i == reserved) {
                busy = true;
                continue;
            }
            if (data[28 * i + 3] & 8)
                ++asleep;
            else
                available = i;
        }
        if (busy)
            return -1;
        int current = available >= 0 ? pool.read(available).stress : 16;
        if (asleep && cut != NO_BRANCH) {
            for (int i = 0; i < pool.n; i++) {
                if (data[28 * i + 2] != a || !(data[28 * i + 3] & 8))
                    continue;
                Slot old = pool.read(i);
                int vote = readiness(g, 7, old, distance, old.stress, ef, load, current);
                if (vote > merit)
                    merit = vote, alternative = i;
            }
        }
        int pos = available;
        if (alternative >= 0) {
            if (available >= 0) {
                data[28 * available + 3] |= 8;
                Slot z = pool.read(available);
                z.last = H(sensory.tick);
                pool.put(available, z);
                d.slept++;
                ++pool.quiet;
            }
            pos = alternative;
            data[28 * pos + 3] &= B(~8);
            --pool.quiet;
            d.wake = 1;
        } else if (pos < 0 && !(cut == NO_BRANCH && asleep)) {
            Slot probe{};
            int growth = readiness(g, 9, probe, distance, shock, ef, load, min2(16, asleep * 8));
            if (growth > 0) {
                if (pool.n < 16 && pool.occupied() + 28 <= SPACE)
                    pos = pool.n;
                else {
                    int best = -1000000;
                    for (int i = 0; i < pool.n; i++) {
                        if (i == reserved)
                            continue;
                        Slot n = pool.read(i);
                        int score = readiness(g, 8, n, distance, n.stress, ef, load, 8 * (a == n.at));
                        if (score > best)
                            pos = i, best = score;
                    }
                }
                if (pos >= 0) {
                    d.evicted = pos < pool.n;
                    d.formed = 1;
                    d.parallel = asleep > 0;
                    pool.create(pos, a);
                }
            }
        }
        d.route = words(available + 1, alternative + 1, asleep, pos + 1);
        return pos;
    }
    V3 Input features(const Gene &g, const Slot &s, int a, int j, int ef, int fill) const {
        int cnt = s.count(j), risk = 5 * int((trace[a] >> (2 * (j - 1))) & 3);
        Input f{words(8, soil(s.q[j]), cnt, !cnt ? 8 : 0),
                words(soil(l.p[a & 7].q[j]), soil(r.p[a >> 3].q[j]), s.pain[j - 1], risk),
                words(s.stress, harm, shock, soil(last)), words(ef, fill, min2(16, s.times), depth * 8), 0};
        f.project(g);
        return f;
    }
    V3 static int tie(U r, int j) { return 8 * int(mix(r + 31u * j) & 255u) + (j + int(r % 6)) % 6; }
    V3 int successor(const Slot &s, int a, int j, int cut, int &borrowed) const {
        int link = s.next[j - 1];
        if (cut != NO_BRANCH && pool.quiet) {
            for (int i = 0; i < pool.n; i++) {
                if (pool.data[28 * i + 2] != a || !(pool.data[28 * i + 3] & 8))
                    continue;
                int rival = pool.data[28 * i + 15 + j];
                if ((rival >> 6) > (link >> 6)) {
                    borrowed = 1;
                    link = rival;
                }
            }
        }
        return link;
    }
    // This is the only value lookup from a forecast. Check confidence before
    // charging. No predicted outcome can be read on a fatal debit.
    V3 int preview(const Gene &g, int link, int prior, int gap, int ef, int fill, const Slot &s,
                   U &record) const {
        assert((link >> 6) > 0 && fuel > 0);
        int key = link & 63, confidence = link >> 6, expected = meal[key], hazard = int(trace[key] >> 10);
        int relative = expected - near(baseline, 16);
        Input f{words(8, confidence * 5, hazard, soil(expected)),
                words(soil(relative), soil(prior), soil(gap), s.stress),
                words(soil(last), harm, shock, depth * 8), words(ef, fill, min2(16, s.times), bits(s.hurt) * 4),
                0};
        f.project(g);
        int gain = limit(f.vote(g, 5) / 12, 0, 24);
        record = words(link, hazard, expected, gain);
        return near((relative - 2 * hazard) * confidence * gain, 3);
    }
    V3 Decision act(const Gene &g, Contact sense, U random, int cut) {
        assert(fuel > 0 && depth < 2);
        Decision d{};
        int before = parents();
        U code = sensory.see(sense, d.mask);
        d.code = code;
        int diff = 0;
        int left = l.label(code, d.mask, diff);
        int right = r.label(code >> 12, d.mask >> 12, diff);
        int a = left + 8 * right;
        d.at = a;
        d.queued = depth;
        observe_next(a, d);
        int dist = min2(16, diff * 4);
        prune(g, a, dist, cut, d);
        int id = choose_slot(g, a, dist, energy_feature(), fill_feature(), cut, d);
        d.slot = id;
        d.ancestors = parents() - before;
        d.price = 32 * d.ancestors + 128 * d.formed;
        fuel -= d.price;
        if (fuel <= 0) {
            d.died = 2;
            return d;
        }
        int ef = energy_feature(), fill = fill_feature();
        Slot s{};
        if (id >= 0) {
            s = pool.read(id);
            s.last = H(sensory.tick);
            pool.put(id, s);
        }
        d.age = s.times;
        int highest = tie(random, 0), second = -100000000, third = -100000000, first = 0, other = 0, spare = 0;
        int gate = 0, gate2 = 0;
        U summary = U(highest);
        for (int j = 1; j <= 5; j++) {
            int cnt = s.count(j), q = s.q[j], p1 = l.p[left].q[j], p2 = r.p[right].q[j];
            int learned = s.pain[j - 1], scar = 5 * int((trace[a] >> (2 * (j - 1))) & 3);
            Input f = features(g, s, a, j, ef, fill);
            int want = limit(f.vote(g, 0) / 12, 0, 48);
            int cost = limit(f.vote(g, 1) / 12, 0, 32);
            int combine = limit(f.vote(g, 2) / 24, 0, 6);
            int prior = (8 - combine) * q + near(combine * (p1 + p2), 2);
            int score = prior +
                        want * (cnt == 0   ? 8
                                : cnt == 1 ? 4
                                : cnt < 4  ? 2
                                           : 1) -
                        max2(learned, scar) * cost;
            int value = 2048 * score + tie(random, j);
            summary = summary * 33 + U(value);
            if (value > highest) {
                third = second;
                spare = other;
                second = highest;
                other = first;
                gate2 = gate;
                highest = value;
                first = j;
                gate = f.vote(g, 4);
            } else if (value > second) {
                third = second;
                spare = other;
                second = value;
                other = j;
                gate2 = f.vote(g, 4);
            } else if (value > third)
                third = value, spare = j;
        }
        d.before = first;
        d.next = other;
        d.third = spare;
        d.signature = int(summary);
        d.gate = gate;
        d.refuse = gate2;
        int chosen = first;
        if (first && cut != NO_PLAN && gate > 0) {
            int b1 = 0, b2 = 0, link = successor(s, a, first, cut, b1);
            if (link >> 6) {
                int link2 = other && gate2 > 0 ? successor(s, a, other, cut, b2) : 0;
                d.queries = 1 + int((link2 >> 6) != 0);
                d.borrowed = b1 + b2;
                fuel -= 6 * d.queries;
                if (fuel <= 0) {
                    d.died = 3;
                    return d;
                }
                d.flags = 1;
                int gap = (highest - second) / (2048 * 8);
                d.net = preview(g, link, s.q[first], gap, ef, fill, s, d.options);
                if (d.queries == 2) {
                    U x = 0;
                    d.net2 = preview(g, link2, s.q[other], -gap, ef, fill, s, x);
                    d.option2 = int(x);
                }
                int best = highest + 2048 * d.net, alt = second + 2048 * d.net2;
                d.final2 = (alt > best) ? other : first;
                if (cut != BILL) {
                    chosen = max2(best, alt) > third ? d.final2 : spare;
                    if (chosen != first)
                        d.flags |= 2;
                }
            }
        }
        int estimate = 0, down = 8;
        if (chosen) {
            int j = chosen;
            int p1 = l.p[left].q[j], p2 = r.p[right].q[j];
            int scar = 5 * int((trace[a] >> (2 * (j - 1))) & 3);
            Input f = features(g, s, a, j, ef, fill);
            d.transfer = int(scar > s.pain[j - 1] && f.vote(g, 1) >= 12);
            down = limit(8 + f.vote(g, 3) / 16, 1, 16);
            estimate = s.q[j];
            d.parents = words(p1, p2, scar, s.pain[j - 1]);
        }
        d.motor = chosen;
        d.alpha = words(16, down, estimate, s.mark);
        pending[depth++] = {S(id), S(a), S(chosen), 16, S(down), S(estimate), B(d.formed), 0};
        return d;
    }
    V3 Changes pay(const Gene &g, int y, int cut) {
        Changes res{};
        int target = limit(y, -8, 24);
        int previous = pending[depth - 1].expected;
        const int ef = energy_feature();
        for (int k = 0; k < depth; k++) {
            Ticket t = pending[k];
            int j = t.motor, id = t.id, a = t.at;
            int error = soil(previous - y);
            if (j) {
                int shift = 2 * (j - 1);
                int old = (trace[a] >> shift) & 3;
                int newrisk = y < 0 ? 3 : max2(old - 1, 0);
                int locality = int(trace[a] >> 10);
                int risk = k + 1 == depth ? limit((locality * 3 + (y < 0 ? 16 : 0) + 2) / 4, 0, 16) : locality;
                trace[a] = H((trace[a] & 1023 & ~(3 << shift)) | (newrisk << shift) | (risk << 10));
                if (k + 1 == depth) {
                    meal[a] = S(near(3 * meal[a] + target, 4));
                    baseline += near(16 * target - baseline, 8);
                }
            }
            int delta_l = 0, delta_r = 0, delta_s = 0, halt = 0;
            if (id >= 0) {
                Slot s = pool.read(id);
                assert(!s.off() && s.at == a);
                error = soil(t.expected - y);
                int pressure = min2(16, max2(error, 0));
                bool sleep =
                    cut != NO_BRANCH && readiness(g, 6, s, j ? 8 : 0, error, ef, fill_feature(), pressure) > 0;
                s.stress = B((s.stress * 2 + 2 * pressure + 2) / 4);
                if (j) {
                    int old = s.pain[j - 1];
                    s.pain[j - 1] = B(y < 0 ? 16 : (3 * old) / 4);
                    s.hurt = B((s.hurt & ~(1 << j)) | ((y < 0) << j));
                }
                // A sleep preserves all candidate action weights. Only traces receive the event.
                if (sleep) {
                    s.mark |= 8;
                    pool.quiet++;
                    res.sleep++;
                    halt = 1;
                } else if (j) {
                    int alpha = s.count(j) ? (target >= s.q[j] ? t.up : t.down) : 16;
                    int fine = s.q[j] * 16 + pool.fine(s, j);
                    fine += near((16 * target - fine) * alpha, 16);
                    int v = near(fine, 16);
                    delta_s = v - s.q[j];
                    s.q[j] = S(v);
                    if (s.tail)
                        pool.data[SPACE - 6 * s.tail + j] = B(fine - v * 16);
                    if (y >= 12) {
                        s.mark = B(j);
                        s.trust = B(min2(16, s.trust + 1));
                    }
                }
                if (!sleep) {
                    s.advance(j);
                    s.times = B(min2(255, s.times + 1));
                    if (s.tail && s.times >= 4)
                        pool.unload(s), ++res.fold;
                }
                pool.put(id, s);
            }
            if (j && !halt) {
                delta_l = l.p[a & 7].add(j, target);
                delta_r = r.p[a >> 3].add(j, target);
            }
            res.delta[k] = words(delta_l, delta_r, delta_s, halt + 2 * (id >= 0) + 4 * j);
            res.paid++;
        }
        shock = min2(16, (shock * 2 + 2 * max2(0, previous - y) + 2) / 4);
        harm = min2(16, (3 * harm + (y < 0 ? 24 : 0)) / 4);
        last = soil(y);
        depth = 0;
        return res;
    }
};
static_assert(sizeof(Brain) <= 1024 && sizeof(Ticket) == 8 && sizeof(Parent) == 12);
static_assert(sizeof(Pool) == 476 && sizeof(Senses) == 56 && sizeof(Bank) == 100);
} // namespace v3
