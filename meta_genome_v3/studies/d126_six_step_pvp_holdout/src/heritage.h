#pragma once
#include "account.h"
#include "mg2.h"
#include "legacy/cell.h"
namespace v3 {
// Historical controllers keep their original proposal. They never see a quota or a future charge.
struct Second : v2::Brain {
    V3 int dormant() const { return pool.quiet; }
    V3 Decision act(const v2::Gene &g, Contact x, U toss, int) {
        int old = parents();
        const auto z = v2::Brain::act(g, {x.x, x.y, x.z}, toss, 0);
        Decision d{};
        d.before = z.before;
        d.next = z.next;
        d.motor = z.motor;
        d.flags = z.flags;
        d.formed = z.formed;
        d.evicted = z.evicted;
        d.wake = z.wake;
        d.slept = z.slept;
        d.parallel = z.parallel;
        d.transfer = z.transfer;
        d.valid = z.valid;
        d.correct = z.correct;
        d.slot = z.slot;
        d.at = z.at;
        d.queued = z.queued;
        d.age = z.age;
        d.gate = z.gate;
        d.refuse = z.refuse;
        d.alpha = z.alpha;
        d.signature = z.signature;
        d.code = z.code;
        d.mask = z.mask;
        d.parents = z.parents;
        d.options = z.options;
        d.signal = z.signal;
        d.route = z.route;
        d.ancestors = parents() - old;
        d.price = 32 * d.ancestors + 128 * d.formed;
        fuel -= d.price;
        if (fuel <= 0) {
            d.died = 2;
            d.flags = 0;
        } else if (d.flags & 1) {
            d.queries = 1;
            fuel -= 6;
            if (fuel <= 0) {
                d.died = 3;
                d.flags = 0;
            }
        }
        return d;
    }
    V3 Changes pay(const v2::Gene &g, int y, int) {
        auto z = v2::Brain::pay(g, y, 0);
        return {{z.delta[0], z.delta[1]}, z.sleep, z.paid, z.fold, z.retired};
    }
};
struct First {
    d118::Brain b;
    int fuel;
    V3 int active() const { return b.heap.used - dormant(); }
    V3 int dormant() const {
        int n = 0;
        for (int j = 0; j < b.heap.used; j++)
            n += int((b.tags[j] & d118::SLEEP) != 0);
        return n;
    }
    V3 int parents() const { return b.left.used + b.right.used; }
    V3 int load() const { return b.heap.load(); }
    V3 Decision act(const d118::Policy &g, Contact s, U toss, int) {
        int n = parents();
        const auto e = b.act(g, {s.x, s.y, s.z}, toss);
        Decision d{};
        auto q = e.ticket;
        d.code = e.key;
        d.mask = e.mask;
        d.before = d.motor = q.motor;
        d.next = e.greedy;
        d.formed = e.formed + e.retired;
        d.evicted = e.retired;
        d.wake = bool(q.h & d118::PROBE);
        d.parallel = bool(e.path & d118::PARALLEL);
        d.slot = q.id;
        d.at = q.first + 8 * q.second;
        d.age = b.heap.get(q.id).visits;
        d.queued = b.pending - 1;
        d.signature = int(e.digest);
        d.route = e.path;
        d.parents = e.parents_read;
        d.alpha = words(q.strong, q.weak, q.estimate, q.h);
        d.ancestors = parents() - n;
        d.price = 32 * d.ancestors + 128 * d.formed;
        fuel -= d.price;
        if (fuel <= 0)
            d.died = 2;
        return d;
    }
    V3 Changes pay(const d118::Policy &, int y, int) {
        Changes r{};
        auto v = b.settle(y, 3);
        r.paid = v.credited;
        r.fold = v.folded;
        for (int i = 0; i < 2; i++) {
            const auto &z = v.log[i];
            r.delta[i] = z.actual.pack(z.flags);
            r.sleep += bool(z.flags & d118::SECOND);
            assert(z.valid);
        }
        return r;
    }
};
static_assert(sizeof(First) == 608 && offsetof(First, fuel) == 604 && sizeof(Second) == 964 &&
              sizeof(Brain) == 964);
struct Capture {
    U present;
    B raw[964];
};
template <typename A> V3 void snapshot(const A &a, Capture *dst) {
    assert(!dst->present && a.fuel > 0);
    dst->present = 1;
    memcpy(dst->raw, &a, sizeof(A));
}
static_assert(sizeof(Capture) == 968);
} // namespace v3
