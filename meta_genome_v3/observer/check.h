#pragma once
// Integer scalar model. Only the byte-layout of observations, genotypes and
// outputs is shared by contract. No code or includes from the CUDA body.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cassert>
#include <cstdlib>
namespace check3 {
using I = uint32_t;
using std::max;
using std::min;
using DNA = std::array<int8_t, 284>;
struct Scene {
    I seed, mode, total, flips, loss, fixed, rng, offset;
};
struct Sense {
    I v[3];
};
struct Book {
    int z[48];
};
struct Frame {
    I z[48];
};
inline I join(int a, int b = 0, int c = 0, int d = 0) {
    return I(uint8_t(a)) + I(uint8_t(b)) * 256u + I(uint8_t(c)) * 65536u + I(uint8_t(d)) * 16777216u;
}
inline int bound(int n, int l = -16, int u = 16) {
    return min(u, max(n, l));
}
inline int average(int n, int k) {
    int m = (std::abs(n) + k / 2) / k;
    return n < 0 ? -m : m;
}
inline I perm(I state) {
    state = (state ^ (state >> 16)) * 2146121005u;
    state = (state ^ (state >> 15)) * 2221713035u;
    return state ^ (state >> 16);
}
inline I random(I x, int step, int line) {
    return perm(I(uint64_t(x) + uint64_t(2654435769u) * step + uint64_t(1821285621u) * line));
}
inline I damaged(const Scene &w, int change) {
    I z = 0;
    for (int half = 0; half < 2; half++) {
        I start = random(w.seed, 0, 120 + half) + I(change * 6);
        for (I i = 0; i < w.loss; i++)
            z |= 1u << (half * 12 + int((start % 12 + i) % 12));
    }
    return z;
}
inline Sense read_surface(const Scene &w, int step, int a, int b, I damage) {
    Sense out{};
    I target = random(w.seed, a, 101) % 4096 + 4096 * (random(w.seed, b, 102) % 4096);
    I stuck = w.seed % 3 == 0 ? 0 : w.seed % 3 == 1 ? 16777215 : 5592405;
    for (int k = 0; k < 3; k++) {
        int col = 16 + 8 * k;
        I e = w.flips ? 16777215 : 0;
        if (w.flips)
            for (int j = 0; j < 3 + int(w.flips >= 4) + int(w.flips >= 5); j++)
                e &= random(w.seed, step, col + j);
        I frozen = stuck & random(w.seed, 0, 106);
        I loose = (~stuck) & random(w.seed, step, col + 5);
        out.v[k] = (((target ^ e) & ~damage) | ((frozen | loose) & damage)) % 16777216;
    }
    return out;
}
struct Feature {
    int k[20];
    inline int eval(const DNA &gene, int start, int n) const {
        int ans = 0;
        for (int j = 0; j < n; j++)
            ans += gene[start + j] * k[j];
        return ans;
    }
    inline void prepare(const DNA &g) {
        for (int j = 0; j < 4; j++)
            k[16 + j] = bound(eval(g, 16 * j, 16) / 16);
    }
    inline int apply(const DNA &g, int h) const { return eval(g, 64 + h * 20, 20); }
};
struct Code {
    I centroid, prior;
    std::array<int, 6> weight;
    bool known[6];
    int learn(int j, int target) {
        int distance = target - weight[j];
        if (known[j])
            distance = average(distance, 4);
        weight[j] += distance;
        known[j] = true;
        return distance;
    }
};
struct Map {
    Code area[8];
    int used;
    int find(I data, I mask, int &lost) {
        int best = 0;
        int dev = 100;
        for (int j = 0; j < used; j++) {
            int x = __builtin_popcount((area[j].centroid ^ data) & mask);
            if (dev > x)
                dev = x, best = j;
        }
        if (used < 8 && dev > max(1, __builtin_popcount(mask) / 6)) {
            area[used].centroid = data;
            area[used].prior = data;
            return used++;
        }
        auto &s = area[best];
        lost += dev;
        s.centroid = (s.centroid & s.prior) | ((s.prior | s.centroid) & data);
        s.prior = data;
        return best;
    }
};
struct Channel {
    int address, hit, stamp, age, slot, pressure, success;
    bool sleeping, damaged[6];
    int reward[6], use[6], rem[6], threat[6], direction[6], cert[6];
    int forecast(int j) const { return cert[j] * 64 + direction[j]; }
};
struct Receipt {
    int i, state, cmd, rise, fall, q, newborn;
};
struct Intention {
    I code, mask, record, predict, selection, auxiliary, alpha, rollup;
    int position, idx, older, prior, candidate, runnerup, selected, bits, proposal, reject;
    int swapped, birth, replace, woke, parallel, transferred, available, aligned;
    int construction, newParents, prune, freed, lookups, borrowed, cause, third, adj[2], duel;
    I another;
};
struct Payment {
    I change[2];
    int paid, asleep, folded;
};
struct Option {
    int motor, score, gen, protection, up, down, record;
    I left;
};
struct Individual {
    Map area[2];
    I bad[4], altered[8], last;
    int clock, number, underway;
    Channel cells[16];
    Receipt queue[2];
    int risk[64][6], context[64], expected[64];
    int count, mean;
    int energy, impulse, shock, hurt;
    int volume() const { return 28 * number + 6 * underway; }
    int awake() const {
        int v = 0;
        for (int j = 0; j < number; j++)
            v += !cells[j].sleeping;
        return v;
    }
    int asleep() const { return number - awake(); }
    int banks() const { return area[0].used + area[1].used; }
    int sensation() const { return bound(energy / 4096 - 8); }
    int occupancy() const { return volume() * 16 / 464; }
    int charge() const { return banks() + number + 3 * awake(); }
    void release(Channel &e) {
        if (!e.slot)
            return;
        if (e.slot < underway)
            for (int k = 0; k < number; k++)
                if (cells[k].slot == underway)
                    cells[k].slot = e.slot;
        --underway;
        e.slot = 0;
        for (int &x : e.rem)
            x = 0;
    }
    int surface(const Sense &x, Intention &y) {
        I a = x.v[0], b = x.v[1], c = x.v[2];
        I seen = (a & b) | ((a | b) & c);
        bad[clock % 4] = (a | b | c) ^ (a & b & c);
        altered[clock % 8] = clock ? seen ^ last : 0;
        ++clock;
        last = seen;
        I multiple = 0, temporary = 0, moving = 0;
        for (I s : bad) {
            multiple |= temporary & s;
            temporary |= s;
        }
        for (I s : altered)
            moving |= s;
        I good = 16777215 ^ multiple;
        I mask = clock <= 8 ? good : (good & moving);
        int loss = 0;
        for (int j = 0; j < 2; j++) {
            I half = 4095u << (12 * j);
            if (__builtin_popcount(mask & half) < 4)
                mask |= half & good;
            if (__builtin_popcount(mask & half) < 4)
                mask |= half;
            int index = area[j].find((seen >> (12 * j)) % 4096, (mask >> (12 * j)) % 4096, loss);
            y.position += index * (j ? 8 : 1);
        }
        y.mask = mask;
        y.code = seen;
        if (count && queue[0].cmd && queue[0].i >= 0) {
            int chosen = queue[0].cmd, previous = queue[0].i;
            auto &x0 = cells[previous];
            auto &confidence = x0.cert[chosen];
            auto &location = x0.direction[chosen];
            int was = x0.forecast(chosen);
            y.available = confidence != 0;
            y.aligned = y.available && location == y.position;
            if (confidence && location == y.position)
                confidence = min(3, confidence + 1);
            else if (confidence > 1)
                --confidence;
            else
                confidence = 1, location = y.position;
            y.record = join(was, x0.forecast(chosen), previous + 1, chosen + 8);
        }
        return min(16, loss * 4);
    }
    int control(const DNA &g, int output, const Channel &c, int contrast, int err, int companion) const {
        int traces = 0;
        for (int m = 1; m <= 5; m++)
            traces += c.damaged[m];
        Feature v{{8, 8 * int(c.sleeping), c.hit ? 8 : 0, min(16, c.age), min(16, (clock + 1 - c.stamp) / 3),
                   bound(c.reward[c.hit]), c.pressure, 4 * traces, bound(err), shock, hurt, bound(impulse),
                   sensation(), occupancy(), companion, contrast}};
        v.prepare(g);
        return v.apply(g, output);
    }
    int locate(const DNA &g, Intention &r, int loss, int cut) {
        int a = r.position, active = -1, n = 0, preserved = count ? queue[0].i : -1;
        for (int k = 0; k < number; k++) {
            if (cells[k].address != a)
                continue;
            if (preserved == k)
                return -1;
            if (cells[k].sleeping)
                n++;
            else
                active = k;
        }
        int id = active;
        int sleeper = -1, trigger = 0;
        if (cut != 2)
            for (int k = 0; k < number; k++) {
                auto &c = cells[k];
                if (c.sleeping && c.address == a) {
                    int v = control(g, 7, c, loss, c.pressure, active >= 0 ? cells[active].pressure : 16);
                    if (v > trigger)
                        sleeper = k, trigger = v;
                }
            }
        if (sleeper != -1) {
            if (active >= 0) {
                cells[active].sleeping = true;
                cells[active].stamp = clock;
                r.swapped++;
            }
            cells[sleeper].sleeping = false;
            r.woke = 1;
            id = sleeper;
        } else if (active < 0 && (cut != 2 || !n) &&
                   control(g, 9, Channel{}, loss, shock, min(n * 8, 16)) > 0) {
            if (volume() <= 436 && number < 16)
                id = number++;
            else {
                int priority = -2000000;
                for (int k = 0; k < number; k++) {
                    if (k == preserved)
                        continue;
                    auto &e = cells[k];
                    int v = control(g, 8, e, loss, e.pressure, e.address == a ? 8 : 0);
                    if (v > priority)
                        id = k, priority = v;
                }
                if (id >= 0) {
                    release(cells[id]);
                    r.replace = 1;
                }
            }
            if (id >= 0) {
                cells[id] = Channel{};
                auto &e = cells[id];
                e.address = a;
                if (volume() <= 458)
                    e.slot = ++underway;
                r.birth = 1;
                r.parallel = n != 0;
            }
        }
        r.selection = join(active + 1, sleeper + 1, n, id + 1);
        return id;
    }
    void sweep(const DNA &g, int loss, Intention &r) {
        if (count || clock % 8 != 1)
            return;
        int best = 0;
        for (int i = 0; i < number; i++) {
            Channel &c = cells[i];
            if (clock - c.stamp < 8 || c.address == r.position)
                continue;
            bool duplicate = false;
            for (int j = 0; j < number; j++)
                duplicate |= j != i && cells[j].address == c.address;
            int v = control(g, 10, c, loss, c.pressure, duplicate * 8);
            if (v > best) {
                r.prune = i + 1;
                best = v;
            }
        }
        if (r.prune) {
            int i = r.prune - 1;
            r.freed = 28 + (cells[i].slot ? 6 : 0);
            release(cells[i]);
            --number;
            if (i < number)
                cells[i] = cells[number];
            cells[number] = Channel{};
        }
    }
    Intention think(const DNA &g, Sense raw, I toss, int cut) {
        Intention r{};
        int nb = banks();
        int loss = surface(raw, r), a = r.position;
        if (cut != 3)
            sweep(g, loss, r);
        r.idx = locate(g, r, loss, cut);
        r.prior = count;
        r.newParents = banks() - nb;
        r.construction = 32 * (r.newParents + 4 * r.birth);
        energy -= r.construction;
        if (energy <= 0) {
            r.cause = 2;
            return r;
        }
        int ef = sensation(), fill = occupancy();
        Channel empty{};
        Channel &c = r.idx < 0 ? empty : cells[r.idx];
        c.stamp = clock;
        r.older = c.age;
        Option options[6]{};
        int stage[6]{};
        for (int j = 0; j <= 5; j++) {
            auto &opt = options[j];
            opt.motor = j;
            opt.down = 8;
            opt.score = (int(toss % 6) + j) % 6 + 8 * int(perm(toss + I(j * 31)) % 256);
            if (j) {
                int q = c.reward[j], u = area[0].area[a % 8].weight[j], v = area[1].area[a / 8].weight[j];
                int scar = 5 * risk[a][j], known = c.use[j];
                Feature vec{{8, bound(q), known, !known * 8, bound(u), bound(v), c.threat[j], scar, c.pressure,
                             hurt, shock, bound(impulse), ef, fill, min(16, c.age), count * 8}};
                vec.prepare(g);
                int bonus = bound(vec.apply(g, 0) / 12, 0, 48);
                int sensitivity = bound(vec.apply(g, 1) / 12, 0, 32);
                int percent = bound(vec.apply(g, 2) / 24, 0, 6);
                int scale = known > 3 ? 1 : known > 1 ? 2 : known ? 4 : 8;
                int score = average(percent * (u + v), 2) + (8 - percent) * q + scale * bonus;
                score -= sensitivity * max(c.threat[j], scar);
                opt.score += 2048 * score;
                opt.down = bound(8 + vec.apply(g, 3) / 16, 1, 16);
                opt.left = join(u, v, scar, c.threat[j]);
                opt.protection = scar > c.threat[j] && sensitivity != 0;
                opt.record = vec.apply(g, 4);
            }
            r.rollup = 33 * r.rollup + I(opt.score);
            int p = j;
            while (p && options[stage[p - 1]].score < opt.score) {
                stage[p] = stage[p - 1];
                --p;
            }
            stage[p] = j;
        }
        r.selected = r.candidate = stage[0];
        r.runnerup = stage[1];
        r.third = stage[2];
        r.proposal = options[stage[0]].record;
        r.reject = options[stage[1]].record;
        int memo[2]{};
        if (cut != 1) {
            for (int j = 0; j < 2; j++) {
                int m = stage[j];
                if (!m || options[m].record <= 0)
                    break;
                int best = c.forecast(m);
                if (cut != 2)
                    for (int k = 0; k < number; k++) {
                        Channel &e = cells[k];
                        if (e.sleeping && e.address == a && e.cert[m] > best / 64)
                            best = e.forecast(m);
                    }
                if (best < 64)
                    break;
                r.borrowed += best != c.forecast(m);
                memo[j] = best;
                r.lookups++;
            }
        }
        energy -= 6 * r.lookups;
        if (energy <= 0) {
            r.selected = 0;
            r.cause = 3;
            return r;
        }
        if (r.lookups) {
            r.bits = 1;
            int gap = (options[stage[0]].score - options[stage[1]].score) / 16384;
            int damage = 0;
            for (bool f : c.damaged)
                damage += f;
            for (int j = 0; j < r.lookups; j++) {
                int loc = memo[j] % 64, p = memo[j] / 64, food = expected[loc], danger = context[loc];
                int net = food - average(mean, 16);
                Feature alt{{8, 5 * p, danger, bound(food), bound(net), bound(c.reward[stage[j]]),
                             bound(j ? -gap : gap), c.pressure, bound(impulse), hurt, shock, count * 8, ef,
                             fill, min(16, c.age), damage * 4}};
                alt.prepare(g);
                int coefficient = bound(alt.apply(g, 5) / 12, 0, 24);
                I detail = join(memo[j], danger, food, coefficient);
                if (j)
                    r.another = detail;
                else
                    r.predict = detail;
                r.adj[j] = average(coefficient * p * (net - 2 * danger), 3);
                options[stage[j]].score += r.adj[j] * 2048;
            }
            int first = stage[0], second = stage[1];
            r.duel = options[first].score > options[second].score ? first : second;
            if (cut != 4) {
                for (auto &z : options)
                    if (z.score > options[r.selected].score)
                        r.selected = z.motor;
                if (r.selected != first)
                    r.bits |= 2;
            }
        }
        auto &actual = options[r.selected];
        int q = c.reward[r.selected];
        r.auxiliary = actual.left;
        r.transferred = actual.protection;
        r.alpha = join(16, actual.down, q, c.hit);
        queue[count++] = {r.idx, a, r.selected, 16, actual.down, q, r.birth};
        return r;
    }
    Payment collect(const DNA &g, int y, int cut) {
        Payment p{};
        int val = bound(y, -8, 24);
        int lastEstimate = queue[count - 1].q;
        for (int t = 0; t < count; t++) {
            auto memo = queue[t];
            int a = memo.state, m = memo.cmd;
            int dl = 0, dr = 0, dw = 0;
            bool held = false;
            if (m) {
                risk[a][m] = y < 0 ? 3 : max(0, risk[a][m] - 1);
                if (t == count - 1) {
                    context[a] = average(3 * context[a] + (y < 0 ? 16 : 0), 4);
                    expected[a] = average(3 * expected[a] + val, 4);
                    mean -= average(mean - 16 * val, 8);
                }
            }
            if (memo.i != -1) {
                auto &s = cells[memo.i];
                int dev = bound(memo.q - y);
                if (cut != 2)
                    held = control(g, 6, s, m ? 8 : 0, dev, max(0, dev)) > 0;
                s.pressure = average(s.pressure + max(0, dev), 2);
                if (m) {
                    s.damaged[m] = y < 0;
                    s.threat[m] = y < 0 ? 16 : 3 * s.threat[m] / 4;
                }
                if (held)
                    s.sleeping = true, p.asleep++;
                else {
                    if (m) {
                        int q0 = s.reward[m], rate = val >= q0 ? memo.rise : memo.fall;
                        int prior = 16 * q0 + s.rem[m];
                        int next = !s.use[m] ? 16 * val : prior + average(rate * (16 * val - prior), 16);
                        s.reward[m] = average(next, 16);
                        dw = s.reward[m] - q0;
                        if (s.slot)
                            s.rem[m] = next - 16 * s.reward[m];
                        if (y >= 12) {
                            s.hit = m;
                            s.success = min(16, s.success + 1);
                        }
                    }
                    s.use[m] = min(s.use[m] + 1, 15);
                    s.age = min(s.age + 1, 255);
                    if (s.slot && s.age > 3)
                        release(s), ++p.folded;
                }
            }
            if (!held && m) {
                dl = area[0].area[a % 8].learn(m, val);
                dr = area[1].area[a / 8].learn(m, val);
            }
            p.change[t] = join(dl, dr, dw, 4 * m + int(held) + 2 * int(memo.i >= 0));
            ++p.paid;
        }
        shock = min(16, average(shock + max(0, lastEstimate - y), 2));
        hurt = min(16, (hurt * 3 + (y < 0 ? 24 : 0)) / 4);
        impulse = bound(y);
        count = 0;
        return p;
    }
};
} // namespace check3
