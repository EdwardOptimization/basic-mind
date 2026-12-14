#pragma once
#include "readouts.h"
#include <cstring>
#include <algorithm>
// Scalar witness pairs the nth successes/failures by ordinal in two explicit arrays.
struct Ledger {
    int a[STRIDE];
    bool first4, first5, farWritten, nearWritten, still, available, recent;
    int bt, ct, recorded, span, cnt[2][2], answers[2][2][144];
    void remember(const Pool &p, int site, int t, int mode) {
        if (site != 36 || first5 || t < mode / 256)
            return;
        still = available = recent = false;
        for (int i = 0; i < 24; i++)
            if (ref::live(p, i)) {
                const Cell &u = p.c[i];
                if (bt > 0 && u.wrote == bt) {
                    still = true;
                    available |= ref::firing(u, t + 1, 0);
                }
                if (ct > 0 && u.wrote == ct)
                    recent |= ref::firing(u, t + 1, 0);
            }
    }
    void structure(const Pool &p, bool initial) {
        bool altered = false, tags = false;
        int mute = 0;
        for (int i = 0; i < 24; i++)
            if (ref::live(p, i)) {
                auto &z = p.c[i];
                if (!z.motor)
                    mute++;
                altered |= memcmp(z.r, p.c->r, 6) != 0;
                tags |= z.tag != p.c->tag;
            }
        if (initial) {
            a[SWITCH_E] = p.edges;
            a[SWITCH_N] = p.n;
            a[SWITCH_TAG] = tags;
            a[SWITCH_DIFF] = altered;
            a[SWITCH_MUTE] = mute;
        } else {
            if (p.edges)
                ++a[POST_CONN];
            a[POST_MUTE] += mute;
            if (altered)
                ++a[POST_HETERO];
            if (tags)
                ++a[POST_TAG];
        }
    }
    void append(int flag, bool correct) {
        int epoch = flag / 128 % 8, b = flag / 32 % 2, c = flag / 16 % 2;
        if (epoch != recorded) {
            memset(cnt, 0, sizeof cnt);
            recorded = epoch;
        }
        int i = cnt[c][b]++;
        answers[c][b][i] = correct;
        if (i < cnt[c][1 - b]) {
            a[PAIRS] += 2;
            a[GOOD] += correct + answers[c][1 - b][i];
        }
    }
    void arrival(const Pool &p, const Frame &r, int index) {
        first5 = true;
        a[ARRIVE]++;
        if (!(r.price / 1024 % 2) || !(r.price / 4096 % 2))
            return;
        bool solved = r.lot == 9;
        ++a[ELIG];
        a[HIT] += solved;
        int elapsed = r.t - bt;
        a[TOTAL_DELAY] += elapsed;
        if (a[ELIG] == 1 || a[MIN_DELAY] > elapsed)
            a[MIN_DELAY] = elapsed;
        a[MAX_DELAY] = std::max(a[MAX_DELAY], elapsed);
        a[B_WRITTEN] += farWritten;
        a[C_WRITTEN] += nearWritten;
        a[B_STILL] += still;
        a[B_FIRE] += available;
        a[C_FIRE] += recent;
        a[EMIT_BOTH] += available && recent;
        int read[2]{}, hint[2] = {bt, ct}, muted[2]{}, edge[2]{};
        for (int x = 0; x < 2; x++)
            if (hint[x]) {
                for (int i = 3; i >= 0; --i) {
                    int source = p.c[p.driver].e[i].id;
                    if (source && p.c[source - 1].wrote == hint[x])
                        edge[x] = 1;
                    if (r.origin[i] == hint[x]) {
                        read[x] = 1;
                        if (r.quiet >> i & 1)
                            muted[x] = 1;
                    }
                }
            }
        a[B_LINK] += edge[0];
        a[C_LINK] += edge[1];
        a[B_DIRECT] += read[0];
        a[C_DIRECT] += read[1];
        a[B_SILENT] += muted[0];
        a[C_SILENT] += muted[1];
        int offset = index >> 5;
        U bit = U(1) << (index & 31);
        a[FIFTH0 + offset] |= bit;
        if (solved)
            a[SUCCESS0 + offset] |= bit;
        if (bt != ct && read[0] && read[1]) {
            a[DUAL]++;
            a[DUAL_HIT] += solved;
            a[BOTH0 + offset] |= bit;
        }
        append(r.price, solved);
    }
    void add(const Pool &p, const Frame &r, int t, int, int mode) {
        if (!r.t)
            return;
        int lap = t / 56, cut = mode / 256;
        a[TIME] = r.t;
        a[ACT] += r.a > 0;
        if (r.y < 0)
            a[PAIN] -= r.y;
        else
            a[EAT] += r.y;
        a[BILL] += r.pre + r.y - p.cash;
        a[DEAD] = r.died;
        if (r.bound)
            ++a[EDGE];
        if (r.child)
            ++a[NEW];
        int degree = ref::pop(r.mask);
        a[READS] += degree != 0;
        a[MULTI] += degree >= 2;
        if (r.quiet)
            a[SILENT]++;
        a[MOVE] += r.move;
        a[WIRE] += r.wire;
        a[BUILD] += r.build;
        a[MILK] += r.milk;
        if (r.y < 0)
            a[DAMAGE]++;
        if (r.lot && r.y == 0)
            a[EMPTY_N]++;
        a[PEAK_N] = std::max(a[PEAK_N], int(p.n));
        a[PEAK_E] = std::max(a[PEAK_E], int(p.edges));
        if (r.t == 56)
            stamp(p, a + EARLY0);
        if (lap > 0 && r.child)
            ++a[ANY_MORE];
        if (r.t == cut) {
            stamp(p, a + SWITCH0);
            if (p.cash > 0)
                structure(p, true);
        }
        if ((mode % 256) > 2) {
            if (lap >= 32 && lap <= 47) {
                a[PRE_N] += r.old;
                a[PRE_E] += r.edges;
            } else if (lap > 71) {
                a[END_N] += r.old;
                a[END_E] += r.edges;
                a[TAX_LATE] += r.base;
                if (r.child)
                    ++a[NEW_LATE];
            }
        }
        if (t < cut)
            return;
        if (t == 56 * lap) {
            structure(p, false);
            first4 = first5 = farWritten = nearWritten = false;
            bt = ct = span = 0;
        }
        ++a[POST_LIVE];
        a[POST_RENT_N] += r.old;
        a[POST_RENT_E] += r.edges;
        a[POST_MULTI_CELL] += r.old >= 2;
        a[POST_NEW] += r.child > 0;
        a[POST_WIRE] += r.bound > 0;
        a[POST_CUTCELL] += r.removed > 0;
        a[POST_CUTLINK] += r.snip;
        a[POST_TAX] += r.base + r.move + r.build + r.wire;
        if (!r.a)
            return;
        a[POST_ACT]++;
        a[POST_SEEN] += bool(r.seen & (r.seen - 1));
        a[POST_READ] += degree > 0;
        a[POST_MULTI] += degree >= 2;
        a[POST_QUIET] += r.quiet > 0;
        a[POST_ZERO] += r.goal && r.h > 0 && r.h < FOOD;
        a[POST_CHANGED] += r.changed != 0;
        a[POST_GAIN] += std::max(0, r.y);
        a[POST_PAIN] -= std::min(0, r.y);
        a[POST_EMPTY] += r.h == EMPTY;
        a[POST_FOOD] += r.h == FOOD;
        a[POST_Q_WRITE] += r.quietwrite;
        a[POST_NONROOT] += p.driver != 0;
        int z = r.start - 1;
        if (r.h == STALL)
            ++a[STALLS];
        if (z == 5 || z == 13 || z == 21 || z == 29 || z == 37) {
            ++a[BACK];
            if (r.h == REBOUND)
                ++a[RETURNED];
            if (r.h == STALL) {
                ++a[STALL_BACK];
                span++;
                if (t % 56 == 55 && span >= 20)
                    ++a[BACK20];
            } else
                span = 0;
        } else
            span = 0;
        if (z > 41 && z < 48) {
            ++a[HALL];
            if (r.h == STALL)
                ++a[HALL_STALL];
        }
        if ((z == 40 || z == 41) && r.h == ADVANCE) {
            bt = r.t;
            for (const Cell &x : p.c)
                if (x.wrote == bt)
                    farWritten = true;
        }
        if ((z == 32 || z == 33) && r.finish == 37) {
            ct = r.t;
            nearWritten = false;
            for (const Cell &x : p.c)
                if (x.wrote == ct)
                    nearWritten = true;
        }
        if (z == 28 && !first4) {
            first4 = true;
            a[LOCK4]++;
            if (r.lot == 7)
                ++a[LOCK4_OK];
        }
        if (z == 36 && !first5)
            arrival(p, r, lap);
    }
    void finish(const Pool &p, int *out) {
        a[CASH] = p.cash;
        a[LAST_N] = p.n;
        a[LAST_E] = p.edges;
        a[R] = std::max(0, a[EAT] - a[PAIN] - a[BILL]);
        stamp(p, a + FINAL0);
        std::copy_n(a, STRIDE, out);
    }
};
