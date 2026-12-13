#pragma once
#include "surface.h"
namespace v3 {
// No observer data goes into a controller. The body debits construction and
// predicted-surface reads itself. Each stop cause commits the final debit.
struct Step {
    int e0, e1, parents, active, sleeping, bytes, death, order, motion, delivered, want, y, used, stock, rank;
    Contact x;
    U toss;
    Decision d;
    Changes c;
    template <class Actor> V3 void begin(Actor &b) {
        e0 = b.fuel;
        parents = b.parents();
        active = b.active();
        sleeping = b.dormant();
        bytes = b.load();
        b.fuel -= 40 + parents + 4 * active + sleeping;
        e1 = b.fuel;
        if (e1 <= 0)
            death = 1;
    }
    template <class Actor, class Program>
    V3 void choose(Actor &b, const Program &g, Contact surface, U draw, int op) {
        x = surface;
        toss = draw;
        d = b.act(g, x, toss, op);
        if (d.died)
            death = d.died;
        else {
            motion = d.motor ? 80 : 24;
            b.fuel -= motion;
            if (b.fuel <= 0)
                death = 4;
            else
                order = d.motor + 1;
        }
    }
    template <class Actor, class Program> V3 void take(Actor &b, const Program &g, int op, int result) {
        delivered = 1;
        y = result;
        b.fuel += 64 * y;
        if (b.fuel <= 0)
            death = 5;
        else
            c = b.pay(g, y, op);
    }
    template <bool RECORD, class Actor> V3 void post(Actor &b, int t, Stats &st, U &h, Event *events) const {
        int *s = st.v;
        s[TICKS]++;
        s[MOVES] += int(order != 0);
        s[BASE] += 40;
        s[UPKEEP] += e0 - 40 - e1;
        s[ACTIVE] += active;
        s[LOAD] += bytes;
        s[BUILD] += d.price;
        s[PARENT_BIRTH] += d.ancestors;
        s[THINK] += 6 * d.queries;
        s[MOTION] += motion;
        s[FOOD] += 64 * max2(0, y);
        s[INJURY] += 64 * max2(0, -y);
        s[HITS] += y >= 12;
        s[ATTACKS] += y < 0;
        s[PLANS] += d.flags & 1;
        s[VETO] += (d.flags >> 1) & 1;
        s[SLEEPS] += d.slept + c.sleep;
        s[WAKES] += d.wake;
        s[EVICT] += d.evicted;
        s[BIRTH] += d.formed;
        s[UPDATE] += d.signal != 0;
        s[ZERO] += (d.signal >> 27) & 1;
        s[TRANSFER] += d.transfer;
        s[RECEIPTS] += delivered;
        s[HIGH] = max2(s[HIGH], b.load());
        s[LOW] = max2(s[LOW], b.active());
        s[DEATH] = death;
        s[PARALLEL] += d.parallel;
        s[PREDICT] += d.valid;
        s[CORRECT] += d.correct;
        s[RETIRED] += c.fold;
        s[DRIFT] += c.paid;
        s[HEAVY] += y <= -192;
        s[IDLE] += order == 1;
        s[LEAD_ZERO] += order && d.before == 0;
        s[PRUNES] += d.pruned != 0;
        s[CLAIM] += max2(want, 0);
        s[DENIED] += max2(0, want - y);
        s[REST] += sleeping;
        s[QUERIED] += d.queries;
        s[BORROW] += d.borrowed;
        s[PARENT_RENT] += parents;
        s[DEACT_RENT] += sleeping != 0;
        h = foldstep(h, t, order, y, b.fuel, death);
        if (RECORD) {
            U *p = events[t].w;
            p[0] = t + 1;
            p[1] = x.x;
            p[2] = x.y;
            p[3] = x.z;
            p[4] = toss;
            p[5] = e0;
            p[6] = words(parents, active, sleeping, death);
            p[7] = e1;
            p[8] = d.code;
            p[9] = d.mask;
            p[10] = words(d.at, d.slot + 1, d.age, d.queued);
            p[11] = d.signal;
            p[12] = words(d.before, d.next, d.motor, d.flags);
            p[13] = d.options;
            p[14] = pair16(d.gate, d.refuse);
            p[15] = e1 - d.price;
            p[16] = e1 - d.price - 6 * d.queries;
            p[17] = pair16(order + delivered * 256, y);
            p[18] = b.fuel;
            p[19] = pair16(bytes, b.load());
            p[20] = words(d.formed, d.evicted, d.wake, d.slept);
            p[21] = c.delta[0];
            p[22] = c.delta[1];
            p[23] = words(c.paid, c.sleep, c.fold, d.transfer);
            p[24] = d.route;
            p[25] = d.parents;
            p[26] = d.alpha;
            p[27] = d.signature;
            p[28] = words(d.parallel, d.valid, d.correct, b.active());
            p[29] = h;
            p[30] = words(d.pruned, d.released, d.ancestors, b.dormant());
            p[31] = words(d.queries, d.borrowed, d.third, d.final2);
            p[32] = d.option2;
            p[33] = pair16(d.net, d.net2);
            p[34] = e1 - d.price - 6 * d.queries - motion;
            p[35] = pair16(want, used);
            p[36] = pair16(stock, rank);
            p[37] = pair16(motion, d.price);
            p[38] = words(b.parents(), d.died, order, d.queued);
            for (int k = 39; k < 48; k++)
                p[k] = 0;
        }
    }
};
template <class Actor> V3 void finish(Actor &b, int length, Stats &st, U h) {
    int *s = st.v;
    s[ENERGY] = b.fuel;
    s[ALIVE] = b.fuel > 0;
    s[SURPLUS] = max2(0, b.fuel - START);
    s[HASH] = int(h);
    s[INVALID] = int(
        b.fuel != START - s[BASE] - s[UPKEEP] - s[BUILD] - s[THINK] - s[MOTION] + s[FOOD] - s[INJURY] ||
        (s[DEATH] == 0) != (b.fuel > 0) || (!s[DEATH] && s[MOVES] != length) || s[HIGH] > SPACE ||
        s[LOW] > 16 || b.active() < 0 || b.dormant() < 0 || s[BUILD] != 32 * s[PARENT_BIRTH] + 128 * s[BIRTH] ||
        s[UPKEEP] != s[PARENT_RENT] + s[ACTIVE] * 4 + s[REST] || s[CLAIM] - s[DENIED] != s[FOOD] / 64);
}
} // namespace v3
