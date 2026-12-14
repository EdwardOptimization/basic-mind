// Retrospective value readout on frozen, hash-verified personal contact streams.
// Every one-tick re-evaluation starts at the recorded preceding body, never a new world.
#include "scalar.h"
#include <cstring>
// Reconstruct the pre-division vote only. The hypothetical quantity in column
// 23 changes one predicate in the algebra, never any cell or chosen action.
static bool inspect_vote(Pool p, const I *g, const Frame &e, int *r) {
    const int x = e.x - 1;
    if (++p.age != e.t || p.cash != e.pre)
        return false;
    if (p.age > 128)
        p.yolk = 0;
    p.cash -= e.base;
    if (!p.ready) {
        ref::identity(p.c[0], g, true);
        p.c[0].skin = x;
        p.ready = 1;
    }
    Frame bill{};
    ref::revise(p, 0, g, bill);
    if (bill.removed != e.removed || bill.snip != e.snip)
        return false;
    bool motor = false, quiet = false;
    int winner = -1, score = -9999;
    for (int i = 0; i < CAP; i++)
        if (p.alive & (1u << i)) {
            auto &z = p.c[i];
            if (z.skin == x) {
                if (z.motor)
                    motor = true;
                else
                    quiet = true;
            }
            if (!z.motor)
                continue;
            int bid = z.motor + (10 - 3 * __builtin_popcount(x ^ z.skin)) * z.sense - z.stress;
            if (bid > score) {
                winner = i;
                score = bid;
            }
        }
    if (winner < 0)
        return false;
    auto &z = p.c[winner];
    int common =
        g[96] + g[98] * z.stress / 8 + g[99] * p.n / 16 + g[100] * std::min(p.cash / 12000, 16) / 8;
    auto vote = [&](bool novel) {
        return p.n < CAP && (novel || z.stress >= 8) && common + (novel ? g[97] : 0) > 0;
    };
    bool actual = vote(!motor);
    if (e.uncovered != int(!motor && quiet))
        return false;
    if (actual != bool(e.child) || (!actual && winner + 1 != e.work))
        return false;
    r[22] = motor ? (z.skin == x ? 1 : 2) : quiet ? 3 : 4;
    r[23] = actual && !vote(!motor && !quiet);
    if (r[23] && r[22] != 3)
        return false;
    return true;
}
extern "C" int values(const DNA *d, const Frame *events, const Pool *snapshots, int n, int *out) {
    for (int i = 0; i < n; i++) {
        const auto &e = events[i];
        Pool p{};
        if (i)
            p = snapshots[i - 1];
        else
            ref::birth(p);
        int *r = out + 24 * i;
        if (e.a && !inspect_vote(p, d->d, e, r))
            return 4;
        Frame f{};
        ref::begin(p, *d, e.x - 1, U(e.coin), 0, f);
        if (i && events[i - 1].a) {
            const Frame &previous = events[i - 1];
            // The previous active slot cannot be deleted before this decision.
            if (f.removed == previous.work)
                return 1;
            r[20] = ref::effective(p.c[previous.work - 1], previous.ctx, previous.a - 1);
        }
        if (f.a) {
            const auto &s = p.c[f.work - 1];
            r[18] = s.tries_base;
            for (int a = 0; a < 6; ++a) {
                r[a] = ref::effective(s, f.ctx, a);
                r[a + 6] = s.q_base[a];
            }
        }
        f.h = e.h;
        f.y = e.y;
        f.home = e.home;
        ref::learn(p, *d, 0, f);
        if (f.t)
            f.post = p.cash;
        if (std::memcmp(&e, &f, sizeof(f)))
            return 2;
        if (std::memcmp(&p, &snapshots[i], sizeof(p)))
            return 3;
        if (f.a) {
            const auto &s = p.c[f.work - 1];
            for (int a = 0; a < 6; ++a)
                r[a + 12] = ref::effective(s, f.ctx, a);
            r[19] = s.tries_base;
            r[21] = p.pending;
        }
    }
    return 0;
}
