#pragma once
#include "readouts.h"
// Instrumentation is outside the private body. These counters are never policy inputs.
struct Study {
    int m[STRIDE];
    int far_t, near_t, written, flags, carrier, streak, latest;
    int balance[2];
    U queue[2];
    FN void before(const Pool &b, int node, int t, int mode) {
        if (!b.cash || t < (mode >> 8) || node != 36 || (t % 56 && (flags & 1)))
            return;
        carrier = 0;
        for (U x = b.alive; x; x &= x - 1) {
            const auto &s = b.c[lowbit(x)];
            bool valid = s.wrote > 0 && b.age + 1 - s.wrote <= 1 + s.hold * s.hold / 12;
            if (s.wrote == far_t && far_t)
                carrier |= valid ? 3 : 1;
            if (s.wrote == near_t && near_t && valid)
                carrier |= 4;
        }
    }
    FN void pair(int s, int b, int c, int done) {
        if (s != latest) {
            balance[0] = balance[1] = 0;
            queue[0] = queue[1] = 0;
            latest = s;
        }
        int add = b ? 1 : -1, n = balance[c] * add;
        if (n < 0) {
            m[PAIRS] += 2;
            m[GOOD] += done + (queue[c] & 1);
            queue[c] >>= 1;
        } else if (n < 32)
            queue[c] |= U(done) << n;
        balance[c] += add;
    }
    FN void count_cluster(const Pool &b, bool fork) {
        int q = 0, tag = 0, hetero = 0;
        for (U x = b.alive; x; x &= x - 1) {
            auto &z = b.c[lowbit(x)];
            q += !z.motor;
            tag |= z.tag != b.c[0].tag;
            for (int i = 0; i < 6; i++)
                hetero |= z.r[i] != b.c[0].r[i];
        }
        if (fork) {
            m[SWITCH_N] = b.n;
            m[SWITCH_E] = b.edges;
            m[SWITCH_MUTE] = q;
            m[SWITCH_DIFF] = hetero;
            m[SWITCH_TAG] = tag;
        } else {
            m[POST_TAG] += tag;
            m[POST_HETERO] += hetero;
            m[POST_MUTE] += q;
            m[POST_CONN] += b.edges > 0;
        }
    }
    FN void trial(const Pool &b, const Frame &f, int trip) {
        m[ARRIVE]++;
        flags |= 1;
        if (((f.price >> 10) & 5) != 5)
            return;
        int good = f.h == FOOD || f.h == EMPTY;
        int gap = f.t - far_t;
        m[ELIG]++;
        m[HIT] += good;
        m[TOTAL_DELAY] += gap;
        if (!m[MIN_DELAY] || gap < m[MIN_DELAY])
            m[MIN_DELAY] = gap;
        if (gap > m[MAX_DELAY])
            m[MAX_DELAY] = gap;
        m[B_WRITTEN] += written & 1;
        m[C_WRITTEN] += written >> 1;
        m[B_STILL] += carrier & 1;
        m[B_FIRE] += (carrier >> 1) & 1;
        m[C_FIRE] += (carrier >> 2) & 1;
        m[EMIT_BOTH] += (carrier & 6) == 6;
        int link = 0, u = 0, v = 0;
        for (int j = 0; j < 4; j++) {
            auto &e = b.c[f.work - 1].e[j];
            if (e.id) {
                int wt = b.c[e.id - 1].wrote;
                if (wt && wt == far_t)
                    link |= 1;
                if (wt && wt == near_t)
                    link |= 2;
            }
            if (f.origin[j] && f.origin[j] == far_t)
                u |= 1 << j;
            if (f.origin[j] && f.origin[j] == near_t)
                v |= 1 << j;
        }
        m[B_LINK] += link & 1;
        m[C_LINK] += link >> 1;
        m[B_DIRECT] += !!u;
        m[C_DIRECT] += !!v;
        m[B_SILENT] += !!(u & f.quiet);
        m[C_SILENT] += !!(v & f.quiet);
        bool dual = u && v && far_t != near_t;
        m[DUAL] += dual;
        m[DUAL_HIT] += dual && good;
        int z = trip / 32;
        U mark = 1u << (trip % 32);
        m[FIFTH0 + z] |= mark;
        if (good)
            m[SUCCESS0 + z] |= mark;
        if (dual)
            m[BOTH0 + z] |= mark;
        pair((f.price >> 7) & 7, (f.price >> 5) & 1, (f.price >> 4) & 1, good);
    }
    FN void tally(const Pool &b, const Frame &f, int t, int, int mode) {
        if (!f.t)
            return;
        int after = mode >> 8, trip = t / 56, step = t % 56;
        m[TIME]++;
        m[ACT] += !!f.a;
        m[EAT] += f.y > 0 ? f.y : 0;
        m[PAIN] += f.y < 0 ? -f.y : 0;
        m[BILL] += f.cost;
        m[DEAD] += f.died;
        m[NEW] += !!f.child;
        m[EDGE] += !!f.bound;
        m[READS] += !!f.mask;
        m[MULTI] += f.dual;
        m[SILENT] += !!f.quiet;
        m[MOVE] += f.move;
        m[MILK] += f.milk;
        m[BUILD] += f.build;
        m[WIRE] += f.wire;
        m[DAMAGE] += f.h == HARM;
        m[EMPTY_N] += f.h == EMPTY;
        if (b.n > m[PEAK_N])
            m[PEAK_N] = b.n;
        if (b.edges > m[PEAK_E])
            m[PEAK_E] = b.edges;
        if (t + 1 == 56)
            stamp(b, m + EARLY0);
        if (t >= 56)
            m[ANY_MORE] += !!f.child;
        if (t + 1 == after) {
            stamp(b, m + SWITCH0);
            if (b.cash > 0)
                count_cluster(b, true);
        }
        if ((mode & 255) >= 3) {
            if (trip >= 32 && trip < 48) {
                m[PRE_N] += f.old;
                m[PRE_E] += f.edges;
            }
            if (trip >= 72) {
                m[END_N] += f.old;
                m[END_E] += f.edges;
                m[TAX_LATE] += f.base;
                m[NEW_LATE] += !!f.child;
            }
        }
        if (t < after)
            return;
        if (!step) {
            far_t = near_t = written = flags = streak = 0;
            count_cluster(b, false);
        }
        m[POST_LIVE]++;
        m[POST_RENT_N] += f.old;
        m[POST_RENT_E] += f.edges;
        m[POST_NEW] += !!f.child;
        m[POST_WIRE] += !!f.bound;
        m[POST_CUTCELL] += !!f.removed;
        m[POST_CUTLINK] += f.snip;
        m[POST_TAX] += f.cost;
        m[POST_MULTI_CELL] += f.old > 1;
        if (!f.a)
            return;
        ++m[POST_ACT];
        m[POST_SEEN] += bits7(f.seen) >= 2;
        m[POST_READ] += !!f.mask;
        m[POST_MULTI] += f.dual;
        m[POST_QUIET] += !!f.quiet;
        m[POST_ZERO] += f.h >= ADVANCE && f.h <= STALL && f.goal != 0;
        m[POST_CHANGED] += !!f.changed;
        m[POST_GAIN] += f.y > 0 ? f.y : 0;
        m[POST_PAIN] += f.y < 0 ? -f.y : 0;
        m[POST_EMPTY] += f.h == EMPTY;
        m[POST_Q_WRITE] += f.quietwrite;
        m[POST_NONROOT] += f.work > 1;
        m[POST_FOOD] += f.h == FOOD;
        const int s = f.start - 1;
        bool stay = f.a == 1, back = s < 40 && s % 8 == 5, hall = s >= 42 && s <= 47;
        m[STALLS] += stay;
        m[STALL_BACK] += back && stay;
        m[BACK] += back;
        m[RETURNED] += f.h == REBOUND;
        m[HALL] += hall;
        m[HALL_STALL] += hall && stay;
        streak = back && stay ? streak + 1 : 0;
        if (step == 55 && streak >= 20)
            ++m[BACK20];
        if ((s == 40 || s == 41) && !stay) {
            far_t = f.t;
            for (U x = b.alive; x; x &= x - 1)
                if (b.c[lowbit(x)].wrote == f.t) {
                    written |= 1;
                    break;
                }
        }
        if ((s == 32 || s == 33) && f.finish == 37) {
            near_t = f.t;
            written &= 1;
            for (U x = b.alive; x; x &= x - 1)
                if (b.c[lowbit(x)].wrote == f.t) {
                    written |= 2;
                    break;
                }
        }
        if (s == 28 && !(flags & 2)) {
            flags |= 2;
            m[LOCK4]++;
            m[LOCK4_OK] += f.h == FOOD || f.h == EMPTY;
        }
        if (s == 36 && !(flags & 1))
            trial(b, f, trip);
    }
    FN void close(const Pool &b, int *out) {
        m[R] = b.cash > START ? b.cash - START : 0;
        m[CASH] = b.cash;
        m[LAST_N] = b.n;
        m[LAST_E] = b.edges;
        stamp(b, m + FINAL0);
        for (int j = 0; j < STRIDE; j++)
            out[j] = m[j];
    }
};
