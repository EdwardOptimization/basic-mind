#pragma once
#include "format.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// A third path over committed body receipts. No simulator, landscape or random draws.
// Rebuild the GRN and the ordered wiring from birth, independently of the proposed
// image. Old mechanical state (visits, strain, Q, mood) is carried forward from the
// previous checked receipt. Never read a proposed edge, tag or regulator as input.
namespace mg6::graph {
using std::clamp;
using std::max;
using std::min;
struct Trace {
    using X = std::array<int, 16>;
    using R = std::array<int, 6>;
    Tissue prior{};
    int m = 0, n = 1, t = 0, additions = 0, prunings = 0, incident = 0, delivered = 0, cascades = 0;
    int diff = 0, slow = 0, background = 0, oldpulse = 0, held = 0;
    bool terminal = false, started = false, flattened = false;
    Bits present = 1;
    struct Site {
        R r{}, levels{};
        int signal = 0, hops = 0, stamp = 0, origin = 0, pulse = 0, burst = 0, move = 0;
        int in() const { return levels[0]; }
        int dwell() const { return levels[1]; }
        int motor() const { return levels[2]; }
        int admit() const { return levels[3]; }
        int ligand() const { return levels[4]; }
        int receptor() const { return levels[5]; }
        int duration() const { return 1 + dwell() * dwell() / 12; }
        int record() const { return in() + 256 * dwell() + 65536 * motor() + 16777216 * admit(); }
        bool open(int now) const { return stamp && now - stamp <= duration(); }
        void decode(const DNA &d) {
            int x[] = {16, r[0], r[1], r[2], r[3], r[4], r[5], r[0] * r[1] / 32};
            levels.fill(0);
            for (int j = 0; j < 20; ++j) {
                int a = 0;
                for (int k = 0; k < 8; ++k)
                    a += x[k] * d.w[192 + 8 * j + k];
                if (j < 4)
                    levels[j] = clamp(16 + a / 32, 0, 32);
                else if (a > 0)
                    levels[4 + (j >= 12)] |= 1 << ((j - 4) % 8);
            }
        }
    } cell[33]{};
    Edge wiring[33][5]{};
    static void need(bool ok, const char *why) {
        if (!ok)
            throw std::logic_error(why);
    }
    bool live(int i) const { return i >= 1 && i <= 32 && ((present >> (i - 1)) & 1); }
    int next(int i) const {
        do
            i = i % 32 + 1;
        while (!live(i));
        return i;
    }
    int donor(int i, int op) const { return (op & SCRAMBLE) ? next(i) : i; }
    int emission(int i, int op) const { return cell[donor(i, op)].ligand() ^ cell[i].signal; }
    static int same(int a, int b) {
        int q = 0;
        for (int k = 1; k <= 128; k *= 2)
            q += ((a & k) == (b & k));
        return q;
    }
    X inputs(int i, bool novel, const int *f) const {
        const auto &p = prior.pool[i - 1];
        X a{16,
            16 * int(novel),
            p.strain,
            min(32, (t - p.touched) / 8),
            min(32, f[THEN] / 10800),
            n,
            min(32, int(p.visits)),
            p.value / 4,
            cell[i].pulse / 4,
            prior.mood / 4};
        std::copy(cell[i].r.begin(), cell[i].r.end(), a.begin() + 10);
        return a;
    }
    static int eval(const DNA &d, int offset, const X &x) {
        int v = 0;
        for (int i = 0; i < 16; ++i)
            v += x[i] * d.w[offset + i];
        return clamp(v / 16, -96, 96);
    }
    void intervention(const DNA &d, const int *f, int op) {
        if (op & SHORT8) {
            for (auto &c : cell)
                if (c.stamp && c.stamp + 8 < t)
                    c.signal = c.hops = c.pulse = c.burst = c.move = c.origin = c.stamp = 0;
        }
        if (flattened || !(op & (PERMUTE | FLATTEN)))
            return;
        flattened = true;
        R total{}, tmp[33]{};
        for (int i = 1; i <= 32; ++i)
            if (live(i)) {
                tmp[i] = cell[i].r;
                for (int j = 0; j < 6; ++j)
                    total[j] += tmp[i][j];
            }
        int distance = 0, altered = 0;
        for (int i = 1; i <= 32; ++i)
            if (live(i)) {
                R prev = cell[i].levels;
                for (int j = 0; j < 6; ++j) {
                    int v = op & FLATTEN ? total[j] / n : tmp[next(i)][j];
                    distance += std::abs(v - cell[i].r[j]);
                    cell[i].r[j] = v;
                }
                cell[i].decode(d);
                altered += prev != cell[i].levels;
            }
        need(distance == f[MUTED] && altered == f[CLAMPED], "functional collapse");
    }
    void clear(Edge &q) {
        need(q.source && m > 0, "absent bond");
        q = {};
        --m;
    }
    void background_write(int who, int op, const int *f) {
        Site &z = cell[who];
        int slot = 0, best = 0;
        if (!(op & (LONE | NO_EDGE | SILENT | NO_BACKGROUND)) && z.admit() > z.in()) {
            for (int j = 0; j < 5; ++j) {
                auto &wire = wiring[who][j];
                int u = wire.source;
                if (!u || !cell[u].open(t) || cell[u].stamp <= z.stamp)
                    continue;
                int fit = op & FLAT ? 8 : same(wire.lock, emission(u, op));
                int score = fit + z.admit() - z.in() + wire.strength / 4;
                if (fit >= 7 && score > best) {
                    slot = j + 1;
                    best = score;
                }
            }
            if (best < (z.open(t) ? 12 + z.dwell() / 2 : 9))
                slot = 0;
        }
        need(f[RELAY_PIN] == slot && f[BACKGROUND] == (slot ? who : 0), "passive input choice");
        if (!slot)
            return;
        int up = wiring[who][slot - 1].source;
        auto &a = cell[up];
        z.signal = emission(up, op);
        z.origin = a.origin;
        z.stamp = t;
        z.pulse = a.pulse;
        z.hops = min(255, 1 + a.hops);
        z.burst = clamp((a.burst + 2 * z.dwell()) / 2, 1, 127);
        z.move = 0;
        need(f[RELAY_AGE] == t - z.origin && f[RELAY_SRC] == up && f[RELAY_CODE] == z.signal,
             "passive payload");
        ++background;
    }
    int inspect(const DNA &d, const int *f, int op) {
        if (!started) {
            cell[1].decode(d);
            started = true;
        }
        int i = f[HARVEST], lost = 0, snip = 0, fade = 0;
        if (op & LONE) {
            need(!i && !f[RECYCLE] && !f[BABY] && !f[SNIP] && !f[BACKGROUND], "lone maintenance");
            return 0;
        }
        need(i == next(prior.cursor), "wrong maintenance slot");
        auto x = inputs(i, false, f);
        if (f[RECYCLE]) {
            need(i == f[RECYCLE] && !(op & (NO_PRUNE | NO_DEATH)) && n > 1 && i != prior.last &&
                     t > prior.pool[i - 1].touched + 2 && eval(d, 368, x) > 0,
                 "retired cell");
            for (int k = 1; k <= 32; ++k)
                for (auto &e : wiring[k]) {
                    if (e.source && (k == i || e.source == i)) {
                        clear(e);
                        ++lost;
                    }
                }
            present ^= Bits(1) << (i - 1);
            --n;
            cell[i] = {};
        } else {
            Site &z = cell[i];
            if (!(op & (NODIFF | FLATTEN))) {
                need(f[OLD_FATE] == z.record(), "old phenotype");
                int distance = 0, lig = z.ligand(), rec = z.receptor();
                for (int j = 0; j < 6; ++j) {
                    int v = eval(d, 96 + 16 * j, x);
                    int a = clamp(z.r[j] + (v > 6) - (v < -6), -32, 32);
                    distance += std::abs(a - z.r[j]);
                    z.r[j] = a;
                }
                z.decode(d);
                need(f[REGULATED] == distance && z.record() == f[NEW_FATE] &&
                         f[PLASTIC] == (lig != z.ligand() || rec != z.receptor()),
                     "regulated phenotype");
                slow += distance;
            }
            int vote = eval(d, 384, x);
            for (int j = 0; j < 5; ++j) {
                Edge &e = wiring[i][j];
                if (!e.source)
                    continue;
                if (e.idle) {
                    int delta = min(e.strength - 1, 1 + e.idle / 4);
                    fade += delta;
                    e.strength -= delta;
                }
                if (e.idle < 255)
                    ++e.idle;
                if (!(op & (NO_PRUNE | NO_TRIM)) && e.idle > 1 && vote + min(48, 4 * e.idle) > e.strength) {
                    clear(e);
                    snip |= 1 << j;
                }
            }
            background_write(i, op, f);
        }
        need(lost == f[DROPPED] && snip == f[SNIP] && 8 - same(0, snip) == f[TRIMMED],
             "edge removal receipts");
        incident += lost;
        prunings += f[TRIMMED];
        return fade;
    }
    void divide(const DNA &d, const int *f, int op) {
        int q = f[BABY];
        if (!q)
            return;
        int parent = std::abs(f[MOTHER]);
        need(live(parent) && q >= 1 && q <= 32 && !live(q) && q == f[ACTIVE] && !(op & (STOP_SPLIT | LONE)),
             "birth address");
        bool novel = true;
        for (int k = 1; k <= 32; ++k)
            if (live(k)) {
                int skin = prior.ready ? prior.pool[k - 1].skin : f[TOKEN];
                if (skin == f[TOKEN])
                    novel = false;
            }
        auto x = inputs(parent, novel, f);
        need(f[NEWVOTE] == eval(d, 352, x) && f[NEWVOTE] > 0, "split vote");
        auto &a = cell[parent], &z = cell[q];
        int total = 0;
        for (int j = 0; j < 6; ++j) {
            int v = (op & (NODIFF | FLATTEN)) ? 0 : clamp(eval(d, 16 * j, x), -24, 24);
            z.r[j] = clamp(a.r[j] + v, -32, 32);
            a.r[j] = clamp(a.r[j] - v / 2, -32, 32);
            total += std::abs(z.r[j] - a.r[j]);
        }
        ++n;
        present |= Bits(1) << (q - 1);
        z.decode(d);
        a.decode(d);
        need(total == f[LOCAL_DIFF] && (z.levels != a.levels) == bool(f[WOKE]), "birth phenotypes");
        diff += f[WOKE];
    }
    void transmit(int op, const int *f, int &fade) {
        int z = f[ACTIVE], src = 0, best = -100000, fit = 0;
        need(live(z), "focus");
        Site &self = cell[z];
        need(f[AFF_INPUT] == self.in() && f[TAU] == self.duration() && f[EFFERENT] == self.motor() &&
                 f[REWRITE] == self.admit(),
             "operating phenotype");
        need(self.open(t) == bool(f[INGRESS]) && f[STAMP] == self.stamp && f[PULSE] == self.pulse,
             "receiver latch");
        if (!(op & (LONE | NO_EDGE)))
            for (int k = 1; k <= 32; ++k) {
                if (!live(k) || k == z || !cell[k].open(t))
                    continue;
                int a = op & FLAT ? 4 : same(self.receptor(), emission(k, op));
                int gap = t - cell[k].stamp;
                int v = cell[k].burst + 2 * (cell[k].dwell() - gap) + a * (1 + self.admit() / 8) +
                        (gap <= 1 ? self.in() * 3 : 0);
                if (v > best) {
                    src = k;
                    best = v;
                    fit = a;
                }
            }
        need(f[ORIGIN] == src, "competing source");
        int hit = 0, count = 0, top = 6, vacant = 0;
        if (src) {
            int tag = emission(src, op);
            need(f[TRUE_TAG] == emission(src, 0) && f[TAG] == tag && donor(src, op) == f[DONOR] &&
                     f[AFFINITY] == fit && self.receptor() == f[RECEPTOR] && f[PRE] == best,
                 "receptor or ligand addressing");
            need(t - cell[src].stamp == f[SOURCE_GAP] && t - cell[src].origin == f[INPUT_GAP],
                 "signal clocks");
            int any = 0, original = 0;
            for (int j = 0; j < 5; ++j) {
                Edge &e = wiring[z][j];
                count += bool(e.source);
                if (!e.source && !vacant)
                    vacant = j + 1;
                if (e.source != src)
                    continue;
                any = 1;
                int quality = (op & FLAT) ? 8 : same(e.lock, tag);
                if ((op & FLAT) || same(e.lock, f[TRUE_TAG]) >= 7)
                    original = 1;
                if (quality > top) {
                    top = quality;
                    hit = j + 1;
                }
            }
            need(count == f[INBOUND] && any == f[EXISTING] && original == f[UNSHIFTED],
                 "incoming stock or counterfactual fit");
            if (f[HOOK]) {
                need(!hit && vacant && f[HOOK] == vacant && !(op & FREEZE) && f[GROW] > 0, "new synapse");
                Edge &e = wiring[z][vacant - 1];
                e.source = src;
                e.lock = tag;
                e.strength = 8 + fit;
                hit = vacant;
                top = 8;
                ++m;
                ++additions;
            }
            if (hit) {
                Edge &e = wiring[z][hit - 1];
                int grow = min(32 - e.strength, top - 6);
                need(f[POWER] == e.strength && f[POTENT] == grow, "contact strength");
                e.strength += grow;
                e.idle = 0;
            }
        }
        int pin = (op & SILENT) ? 0 : hit;
        need(f[CONTACT] == hit && f[SPINE] == pin, "message slot");
        need(f[BINDCOST] == 60 * int(f[GROW] > 0 && !(op & FREEZE)), "binding bill");
        need(!f[BINDCOST] || f[HOOK] || f[DIED] == 2, "failed construction debit");
        if (pin) {
            ++delivered;
            auto &e = wiring[z][pin - 1];
            int height = min(255, cell[src].hops + 1);
            need(height == f[HEIGHT] && cell[src].pulse == f[MESSAGE], "pulse delivery");
            cascades += height > 1;
            oldpulse += f[INPUT_GAP] > 20;
            held += f[SOURCE_GAP] > 20;
            if (f[TARGET]) {
                int k = f[ACT] - 1;
                need(k >= 0 && k < 6, "no actuator");
                int original = e.q[k], gap = f[TARGET] - original;
                int d = (std::abs(gap) * f[AFTER] + 15) / 16;
                if (gap < 0)
                    d = -d;
                need(f[MEMORY] == original && f[SYNDELTA] == d, "action vector update");
                e.q[k] += d;
                if (f[TARGET] < 0 && original > 0) {
                    int cost = min(5, e.strength - 1);
                    fade += cost;
                    e.strength -= cost;
                }
            } else
                need(!f[SYNDELTA], "weight changed without receipt");
        } else
            need(!f[HEIGHT] && !f[TRACEBACK] && !f[SYNDELTA] && !f[REDIRECT], "missing route");
        if (f[READS]) {
            need(!(op & (SILENT | LONE | NO_PLAN | NO_EDGE)), "internal tick prohibited");
            int available = 0, fan = 0;
            for (int j = 0; j < 5; ++j) {
                const Edge &e = wiring[z][j];
                if (!e.source || !cell[e.source].open(t))
                    continue;
                if ((op & FLAT) || same(e.lock, emission(e.source, op)) >= 7) {
                    available |= 1 << j;
                    ++fan;
                }
            }
            need(f[READS] == 1 && available && available == f[POSSIBLE] &&
                     f[VIRTUAL] == (f[DIED] == 3 ? 0 : fan),
                 "unavailable internal fan");
        }
        if (f[OUT] == SHIFT || ((f[OUT] == MEAL || f[OUT] == EMPTY) && f[NEXT] >= 0)) {
            bool propagate =
                pin && self.admit() + f[CASCADE] >= max(self.in(), self.open(t) ? self.dwell() : 0);
            bool write = propagate || !self.open(t) || self.in() >= self.dwell();
            need(f[WRITTEN] == write && f[REWIRED] == propagate, "sample and hold");
            if (write) {
                int q = f[NEWSCORE] - f[EFFECT];
                self.signal = propagate ? f[TAG] : (self.in() ? f[TOKEN] : 0);
                self.stamp = t;
                self.origin = propagate ? cell[src].origin : t;
                self.hops = propagate ? f[HEIGHT] : 0;
                self.burst = clamp(12 + f[REFRACT] + self.dwell() - self.in() / 2, 1, 127);
                self.move = f[ACT];
                self.pulse = propagate ? (cell[src].pulse + q) / 2 : q;
            }
            need(self.signal == f[EMITTED] && f[RELEASE] == (self.signal ^ self.ligand()) &&
                     t - self.origin == f[AGE_MAX],
                 "output clock");
        } else
            need(!f[WRITTEN], "unjustified rewrite");
    }
    void compare(const Tissue &receipt) const {
        need(receipt.live == present && receipt.size == n && receipt.axons == m && live(receipt.last),
             "topology count");
        need(receipt.folded == flattened && receipt.ready == started, "program stage");
        int links = 0;
        const Cell empty{};
        for (int i = 1; i <= 32; ++i) {
            const Site &p = cell[i];
            const auto &z = receipt.pool[i - 1];
            need(!std::memcmp(wiring[i], z.syn, 50), "directed connectome");
            if (!live(i)) {
                need(!std::memcmp(&empty, &z, sizeof(Cell)), "unreleased tissue");
                continue;
            }
            for (auto &e : wiring[i])
                if (e.source) {
                    need(e.source != i && live(e.source), "dangling synapse");
                    ++links;
                }
            for (int a = 0; a < 6; ++a)
                need(p.r[a] == z.gene[a], "GRN reconstruction");
            need(p.in() == z.input && p.dwell() == z.hold && p.motor() == z.motor && p.admit() == z.gate &&
                     p.ligand() == z.ligand && p.receptor() == z.receptor,
                 "phenotype");
            need(z.signal == p.signal && z.hops == p.hops && z.stamp == p.stamp && z.origin == p.origin &&
                     z.burst == p.burst && z.move == p.move && z.pulse == p.pulse,
                 "cell resident state");
        }
        need(links == m, "directed count");
    }
    void step(const DNA &d, const int *f, const Byte *image, int op = 0) {
        if (!f[TIME]) {
            need(terminal && !std::memcmp(&prior, image, sizeof(prior)), "posthumous change");
            return;
        }
        need(!terminal && f[TIME] == ++t && f[CASH] == (t == 1 ? START : prior.energy) && f[COUNT0] == n &&
                 f[EDGES0] == m,
             "opening stock");
        int fade = 0;
        if (f[DIED] != 1) {
            intervention(d, f, op);
            if (!f[NAP]) {
                fade = inspect(d, f, op);
                divide(d, f, op);
                if (f[ACTIVE])
                    transmit(op, f, fade);
            }
        }
        need(f[WEAK] == fade && f[COUNT1] == n && f[EDGES1] == m && m == additions - prunings - incident,
             "closing stock");
        need(f[END] == f[CASH] - 96 - 4 * f[COUNT0] - f[EDGES0] - f[CHARGE] - f[BINDCOST] - f[BURDEN] -
                           f[DRIVE] + f[NET],
             "energy ledger");
        need(f[BURDEN] == 8 * f[READS] && !(f[READSET] & ~f[POSSIBLE]), "tick debit");
        need(f[OUT] != EMPTY || (!f[INTEGER] && !f[TARGET] && !f[TRACEBACK] && !f[SYNDELTA] && !f[NET]),
             "false error");
        terminal = f[DIED] != 0;
        need(terminal == (f[END] <= 0), "lethal boundary");
        Tissue result{};
        std::memcpy(&result, image, sizeof(result));
        need(result.energy == f[END] && result.age == t && result.yolk == f[Y1], "private metabolic state");
        compare(result);
        prior = result;
    }
};
} // namespace mg6::graph
