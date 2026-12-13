// Passive, isolated observer: no simulator, competition, reward labels,
// truth queries, hidden clock input, actuator binding or parent selection.
#include "body.h"
#include "image.h"
#include <new>
namespace shadow {
struct Reader {
    v3::Gene gene{};
    check3::DNA dna{};
    v3::Brain packed{};
    check3::Individual independent{};
    int stopped = 0, await = -1, step = 0;
    void reset() {
        packed = {};
        independent = {};
        packed.fuel = independent.energy = v3::START;
        stopped = step = 0;
        await = -1;
    }
    bool agrees() const {
        auto data = check3::encode(independent);
        static_assert(sizeof(v3::Brain) == 964 && sizeof(data) == 964);
        return !memcmp(data.data(), &packed, 964);
    }
    int read(const uint32_t *in, int *z) {
        if (stopped)
            return -1;
        if (await >= 0)
            return -2;
        if (step >= 65535)
            return -3;
        if ((in[0] | in[1] | in[2]) >= 16777216u)
            return -4;
        if (!agrees())
            return -10;
        step++;
        z[0] = packed.fuel;
        z[1] = packed.parents();
        z[2] = packed.active();
        z[3] = packed.dormant();
        z[4] = packed.load();
        packed.fuel -= 40 + packed.rent();
        independent.energy -= 40 + independent.charge();
        z[5] = packed.fuel;
        if (packed.fuel <= 0)
            stopped = 1;
        else {
            auto p = packed.act(gene, {in[0], in[1], in[2]}, in[3], 0);
            auto s = independent.think(dna, {in[0], in[1], in[2]}, in[3], 0);
            if (!agrees() || p.before != s.candidate || p.next != s.runnerup || p.motor != s.selected ||
                p.flags != s.bits || p.formed != s.birth || p.evicted != s.replace || p.wake != s.woke ||
                p.slept != s.swapped || p.parallel != s.parallel || p.transfer != s.transferred ||
                p.valid != s.available || p.correct != s.aligned || p.slot != s.idx || p.at != s.position ||
                p.queued != s.prior || p.age != s.older || p.gate != s.proposal || p.refuse != s.reject ||
                uint32_t(p.alpha) != s.alpha || uint32_t(p.signature) != s.rollup ||
                p.price != s.construction || p.ancestors != s.newParents || p.pruned != s.prune ||
                p.released != s.freed || p.queries != s.lookups || p.borrowed != s.borrowed ||
                p.died != s.cause || uint32_t(p.option2) != s.another || p.net != s.adj[0] ||
                p.net2 != s.adj[1] || p.third != s.third || p.final2 != s.duel || p.code != s.code ||
                p.mask != s.mask || p.parents != s.auxiliary || p.options != s.predict ||
                p.signal != s.record || p.route != s.selection)
                return -11;
            z[6] = p.code;
            z[7] = p.mask;
            z[8] = p.at;
            z[9] = p.before;
            z[10] = p.next;
            z[11] = p.motor;
            z[12] = p.flags;
            z[13] = p.gate;
            z[14] = p.refuse;
            z[15] = p.formed;
            z[16] = p.evicted;
            z[17] = p.wake;
            z[18] = p.slept;
            z[19] = p.parallel;
            z[20] = p.pruned;
            z[21] = p.released;
            z[22] = p.ancestors;
            z[23] = p.price;
            z[24] = p.queries;
            z[25] = p.borrowed;
            for (int j = 0; j <= 1; j++) {
                auto v = j ? uint32_t(p.option2) : p.options;
                int k = 26 + 6 * j;
                z[k] = int(v & 63);
                z[k + 1] = (v >> 6) & 3;
                z[k + 2] = (v >> 8) & 255;
                z[k + 3] = v3::sig(v >> 16);
                z[k + 4] = v >> 24;
                z[k + 5] = j ? p.net2 : p.net;
            }
            z[38] = packed.fuel;
            if (p.died)
                stopped = p.died;
            if (!stopped) {
                packed.fuel -= p.motor ? 80 : 24;
                independent.energy -= s.selected ? 80 : 24;
                if (packed.fuel <= 0)
                    stopped = 4;
                else
                    await = p.motor;
            }
        }
        if (stopped == 1)
            z[38] = packed.fuel;
        z[39] = packed.fuel;
        z[40] = stopped;
        z[41] = await;
        return agrees() ? 0 : -12;
    }
    int finish(int observed, int y, int due, int *z) {
        if (stopped || await < 0)
            return -1;
        if (observed != await)
            return -5;
        if ((!due && y != 0) || due != int(packed.depth == 2))
            return -6;
        if (y < -192 || y > 72)
            return -7;
        if (due && y > 0 && (!observed || !packed.pending[0].motor))
            return -8;
        await = -1;
        packed.fuel += y * 64;
        independent.energy += y * 64;
        if (packed.fuel <= 0)
            stopped = 5;
        else if (due) {
            auto p = packed.pay(gene, y, 0);
            auto s = independent.collect(dna, y, 0);
            if (p.sleep != s.asleep || p.paid != s.paid || p.fold != s.folded || p.delta[0] != s.change[0] ||
                p.delta[1] != s.change[1])
                return -13;
            z[0] = p.sleep;
            z[1] = p.paid;
            z[2] = p.fold;
        }
        z[3] = packed.fuel;
        z[4] = packed.load();
        z[5] = packed.active();
        z[6] = packed.dormant();
        z[7] = packed.depth;
        z[8] = stopped;
        return agrees() ? 0 : -14;
    }
};
extern "C" Reader *init(const int8_t *g) {
    if (!g)
        return nullptr;
    for (int j = 0; j < 284; j++)
        if (g[j] < -48 || g[j] > 48)
            return nullptr;
    Reader *r = new (std::nothrow) Reader;
    if (r) {
        memcpy(&r->gene, g, 284);
        memcpy(&r->dna, g, 284);
        r->reset();
    }
    return r;
}
extern "C" void release(Reader *r) {
    delete r;
}
extern "C" void reset(Reader *r) {
    r->reset();
}
extern "C" int sample(Reader *r, const uint32_t *in, int *out) {
    memset(out, 0, 42 * sizeof(int));
    return r->read(in, out);
}
extern "C" int accept_outcome(Reader *r, int m, int y, int d, int *out) {
    memset(out, 0, 9 * sizeof(int));
    return r->finish(m, y, d, out);
}
extern "C" int snapshot(Reader *r, uint8_t *out) {
    if (!r->agrees())
        return -15;
    memcpy(out, &r->packed, 964);
    return 0;
}
} // namespace shadow
