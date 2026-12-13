#pragma once
#include "records.h"
#include "image.h"
#include "history_image.h"
#include "legacy/scalar.h"
#include <cstring>
namespace check3 {
struct SecondWitness : check2::Documented {
    int asleep() const { return number - awake(); }
    Intention think(const check2::DNA &d, Sense x, I coin, int) {
        const int countBefore = banks();
        auto r = check2::Documented::think(d, {{x.v[0], x.v[1], x.v[2]}}, coin, 0);
        Intention y{};
        y.code = r.code;
        y.mask = r.mask;
        y.record = r.record;
        y.predict = r.predict;
        y.selection = r.selection;
        y.auxiliary = r.auxiliary;
        y.alpha = r.alpha;
        y.rollup = r.rollup;
        y.position = r.position;
        y.idx = r.idx;
        y.older = r.older;
        y.prior = r.prior;
        y.candidate = r.candidate;
        y.runnerup = r.runnerup;
        y.selected = r.selected;
        y.bits = r.bits;
        y.proposal = r.proposal;
        y.reject = r.reject;
        y.swapped = r.swapped;
        y.birth = r.birth;
        y.replace = r.replace;
        y.woke = r.woke;
        y.parallel = r.parallel;
        y.transferred = r.transferred;
        y.available = r.available;
        y.aligned = r.aligned;
        y.newParents = banks() - countBefore;
        y.construction = (y.newParents + y.birth * 4) * 32;
        energy -= y.construction;
        if (energy > 0) {
            y.lookups = r.bits & 1;
            energy -= 6 * y.lookups;
            if (energy <= 0)
                y.cause = 3;
        } else
            y.cause = 2;
        if (y.cause)
            y.bits = 0;
        return y;
    }
    Payment collect(const check2::DNA &d, int reward, int) {
        auto z = check2::Documented::collect(d, reward, 0);
        return {{z.change[0], z.change[1]}, z.paid, z.asleep, z.folded};
    }
};
struct OriginalWitness {
    audit::Machine body;
    int energy;
    int banks() const { return body.length[0] + body.length[1]; }
    int asleep() const {
        int rest = 0;
        for (int j = 0; j < body.total; j++)
            rest += body.link[j].sleeping;
        return rest;
    }
    int awake() const { return body.total - asleep(); }
    int volume() const { return body.bytes(); }
    Intention think(const audit::Recipe &rule, Sense feel, I tie, int) {
        int old = banks();
        auto d = body.choose(rule, 0, {{feel.v[0], feel.v[1], feel.v[2]}}, tie);
        Intention r{};
        r.code = d.code;
        r.mask = d.keep;
        r.candidate = d.arm;
        r.selected = d.arm;
        r.runnerup = d.plain;
        r.position = d.left + 8 * d.right;
        r.idx = d.link;
        r.older = body.link[d.link].hits;
        r.prior = body.depth - 1;
        r.birth = d.birth + d.loss;
        r.replace = d.loss;
        r.woke = (d.reason >> 3) & 1;
        r.parallel = (d.note[2] >> 2) & 1;
        r.selection = d.note[2];
        r.auxiliary = d.note[3];
        r.rollup = d.signature;
        r.alpha = join(d.good, d.bad, d.prior, d.reason + d.context);
        r.newParents = banks() - old;
        r.construction = 32 * (r.newParents + 4 * r.birth);
        energy -= r.construction;
        if (energy <= 0)
            r.cause = 2;
        return r;
    }
    Payment collect(const audit::Recipe &rule, int cash, int) {
        int sink[96]{};
        auto receipt = body.pay(cash, rule.cut, sink);
        Payment res{};
        res.paid = receipt.writes;
        res.folded = receipt.shrinks;
        for (int k = 0; k < 2; k++) {
            res.change[k] = receipt.check[k][3];
            res.asleep += int((res.change[k] >> 27) & 1);
        }
        return res;
    }
};
struct Photo {
    I reached;
    State bytes;
};
static_assert(sizeof(Photo) == 968);
inline void capture(Individual &b, Photo &p) {
    assert(!b.count && b.energy > 0);
    p.reached = 1;
    p.bytes = encode(b);
}
inline void capture(SecondWitness &b, Photo &p) {
    check2::Document page{};
    b.target = &page;
    b.save();
    b.target = nullptr;
    p.reached = page.reached;
    std::copy_n(page.value, 964, p.bytes.data());
}
inline void capture(OriginalWitness &historical, Photo &p) {
    const auto &m = historical.body;
    assert(!m.depth && m.age >= 9 && historical.energy > 0);
    p.reached = 1;
    auto &mem = p.bytes;
    auto pack = [&](int ptr, I n, int width = 4) {
        for (int j = 0; j < width; j++) {
            mem.at(ptr + j) = uint8_t(n);
            n >>= 8;
        }
    };
    // Transpose per-bit scalar histories into the two independent circular buffers.
    for (int back = 0; back < 8; back++) {
        I mask = 0, variation = 0;
        for (int bit = 0; bit < 24; bit++) {
            mask += I((m.disagreement[bit] >> back) & 1) << bit;
            variation += I((m.variation[bit] >> back) & 1) << bit;
        }
        int at = m.age - 1 - back;
        if (back < 4)
            pack(4 * (at % 4), mask);
        pack(16 + 4 * (at % 8), variation);
    }
    pack(48, m.previous);
    pack(52, m.age);
    for (int col = 0; col < 2; col++) {
        int begin = 56 + col * 100;
        for (int j = 0; j < m.length[col]; j++) {
            auto &c = m.column[col][j];
            int ix = begin + 12 * j;
            pack(ix, c.center, 2);
            pack(ix + 2, c.recent, 2);
            for (int k = 0; k < 6; k++)
                mem[ix + 4 + k] = uint8_t(c.preference[k]);
            mem[ix + 10] = uint8_t(c.trained);
        }
        pack(begin + 96, m.length[col]);
    }
    for (int i = 0; i < m.total; i++) {
        auto &c = m.link[i];
        int ix = 256 + 16 * i;
        pack(ix, join(c.l, c.r, c.stamp, c.stamp / 256));
        for (int j = 0; j < 6; j++) {
            mem[ix + 4 + j] = uint8_t(c.d[j]);
            mem[ix + 10 + j / 2] += c.frequency[j] << ((j % 2) * 4);
            if (c.index)
                mem[520 - 6 * c.index + j] = uint8_t(c.part[j]);
        }
        mem[ix + 13] = c.pain;
        mem[ix + 14] = c.hits;
        mem[ix + 15] = c.index;
        pack(564 + 2 * i, c.bits(), 2);
    }
    pack(520, m.total);
    pack(524, m.full);
    pack(528, m.most_recent);
    pack(532, m.residual);
    pack(536, m.danger);
    for (int j = 0; j < 2; j++) {
        const auto &e = m.pending[j];
        pack(540 + 8 * j, join(e.link, e.left, e.right, e.arm));
        pack(544 + 8 * j, join(e.good, e.bad, e.prior, e.reason + e.context));
    }
    pack(556, m.depth);
    pack(560, m.age);
    pack(596, m.satiety);
    pack(600, m.surprise);
    pack(604, historical.energy);
}
} // namespace check3
