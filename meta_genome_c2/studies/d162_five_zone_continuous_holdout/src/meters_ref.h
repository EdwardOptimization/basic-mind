#pragma once
#include "readouts.h"
#include <algorithm>
#include <cstring>
struct Ledger {
    int m[STRIDE]{};
    struct Trail {
        int begin, end, close;
        bool farPlus, nearPlus, silent, longcell, seen, read, project, use;
        U wrote, longwrite, kept;
    } a{};
    int count[4]{}, hits[4]{};
    int lastcue = 0;
    bool unbroken = false, touched = false, earlier = false, controls[CAP]{};
    void remember(const Pool &p, int, int time, int protocol, int) {
        int lap = time / 88, sw = protocol / 256;
        int total = 0, muted = 0, stable = 0;
        bool hetero = false;
        for (int i = 0; i < CAP; i++) {
            if (!(p.alive & (1u << i)))
                continue;
            const Cell &q = p.c[i];
            total++;
            if (i && memcmp(q.r, p.c->r, 6))
                hetero = true;
            if (i && !q.motor) {
                muted++;
                stable += q.hold * q.hold >= 5 * 29;
            }
        }
        m[K_CELLS] += total;
        m[K_MOTORS] += total - muted;
        m[K_SILENT] += muted;
        m[K_LONG] += stable;
        m[K_EDGES] += p.edges;
        if (time == sw)
            m[K_PRE_CASH] = p.cash;
        if (time >= sw) {
            m[K_POST_HETERO] += hetero;
            if (p.tagged)
                ++m[K_POST_TAGGED];
            m[K_POST_STRUCT_ACT]++;
            if (total == 1)
                m[K_POST_SOLE]++;
            if (total - muted >= 3)
                m[K_POST_AT_LEAST_3]++;
            m[K_POST_MULTI_CELL] += total > 1;
        }
        if (time % 88 == 0) {
            a = Trail{};
            lastcue = 0;
            unbroken = touched = earlier = false;
            m[K_OPEN]++;
            m[K_OPEN_SIL] += muted;
            m[K_OPEN_MOT] += total - muted;
            m[K_POST_OPEN] += time >= sw;
            if (lap % 20 == 0) {
                std::fill_n(count, 4, 0);
                std::fill_n(hits, 4, 0);
            }
        }
        if ((protocol % 256) >= 3) {
            if (lap >= 72) {
                m[K_END_N] += total;
                m[K_MOTOR_END] += total - muted;
                m[K_SILENT_END] += muted;
                m[K_LOAD_END] += stable;
                m[K_END_E] += p.edges;
            }
            if (32 <= lap && lap < 48) {
                m[K_MID_N] += total;
                m[K_MID_E] += p.edges;
            }
        }
    }
    void preview(const Pool &p, const Frame &r, const DNA &) {
        if (r.mark == 2) {
            unbroken = true;
            lastcue = p.age;
        } else if (r.ctx || r.z[6] || r.z[7])
            unbroken = false;
        if (a.seen)
            return;
        if (r.mark == 1) {
            m[K_POST_B_SIGNAL] += r.signal != 0;
            m[K_POST_ANY_WRITE] += r.quietwrite != 0;
            m[K_POST_SIL_LOCKED] += r.protected_latch > 0;
            if (!a.begin) {
                if (p.n == 1)
                    ++m[K_POST_B_SEEN_ANY];
                a.begin = p.age;
                m[K_AT_B]++;
            }
            a.end = p.age;
            a.farPlus = r.z[6] > 0;
            if (r.child) {
                m[K_B_FORM]++;
                m[K_B_NEW_SIL] += p.c[r.child - 1].motor == 0;
            }
            for (int i = 0; i < CAP; i++)
                if ((p.alive >> i & 1) && !p.c[i].motor) {
                    const auto &q = p.c[i];
                    a.silent = true;
                    bool longrun = q.hold * q.hold >= 145;
                    a.longcell |= longrun;
                    if (q.wrote == p.age) {
                        a.wrote |= 1u << i;
                        if (longrun)
                            a.longwrite |= 1u << i;
                    }
                }
        }
        if (r.mark == 2 && a.end && !a.close) {
            a.close = p.age;
            a.nearPlus = r.z[7] > 0;
            ++m[K_POST_SEEN_C];
            if (a.longwrite)
                ++m[K_POST_ANY_LONG];
            if (a.silent)
                ++m[K_POST_ANY_B_POSSIBLE];
            for (int i = 0; i < CAP; i++)
                if (a.longwrite >> i & 1) {
                    const auto &q = p.c[i];
                    if (!q.motor && q.wrote >= a.begin && q.wrote <= a.end &&
                        q.wrote + 4 + q.hold * q.hold / 5 >= p.age)
                        a.kept |= 1u << i;
                }
        }
        if (!a.close || r.mark != 2)
            return;
        if (a.close == p.age && a.kept)
            ++m[K_POST_ANY_LIVE];
        bool at_c = false;
        for (int j = 0; j < 4; j++)
            if ((r.mask >> j) & 1) {
                int i = r.origin[j] - 1;
                const auto &q = p.c[i];
                if ((a.kept >> i & 1) && !q.motor && q.wrote >= a.begin && q.wrote <= a.end) {
                    if (!a.read)
                        ++m[K_POST_ANY_READ];
                    at_c = true;
                    a.read = true;
                    a.project |= r.ctx != 0;
                    a.use |= r.residual != 0;
                }
            }
        if (at_c)
            ++m[K_READ_CUE];
    }
    void add(const Pool &, const Frame &r, int t, int, int mode, U, const DNA &) {
        if (!r.t)
            return;
        m[K_TIME]++;
        m[K_ACT] += bool(r.a);
        m[K_DEAD] += r.died > 0;
        m[K_RENT] += r.base;
        m[K_CONSTRUCTION] += r.build;
        m[K_WIRING] += r.wire;
        m[K_MOTION] += r.move;
        m[K_BILL] += r.base + r.move + r.build + r.wire;
        if (r.child) {
            m[K_CHILD]++;
            m[K_ANY_MORE] += t / 88 > 0;
        }
        m[K_BONDS] += r.bound > 0;
        m[K_DELETED] += r.removed > 0;
        m[K_SEVERED] += r.snip;
        m[K_QUIET_WRITES] += r.quietwrite;
        m[K_LINK_READ] += r.mask > 0;
        m[K_MULTI] += __builtin_popcount(unsigned(r.mask)) >= 2;
        m[K_READ_SIL] += !!r.quiet;
        m[K_RESID] += r.residual != 0;
        m[K_NONZERO] += !!r.ctx;
        m[K_HITWALL] += r.wall;
        m[K_GENTLE] += r.soft;
        m[K_BLOCKED] += r.stuck;
        m[K_X_SAT] += r.ux == 127 || r.ux == -127;
        m[K_OUT_Y] += !!r.uy;
        m[K_EFFORT_Y] += std::abs(r.uy);
        m[K_IMPACT] += r.impact;
        m[K_CROSS] += r.cross;
        m[K_RIGHT] += r.right;
        m[K_REACHED_B] += r.mark == 1;
        m[K_REACHED_C] += r.mark == 2;
        if (r.price > 0)
            ++m[K_V1 - 1 + r.price];
        if (r.h == HARM) {
            m[K_BRUISE]++;
            m[K_BRUISE_ALIVE] += r.died == 0;
            m[K_PAIN] -= r.y;
            m[K_TOP_VALUE] += r.value > 0;
            m[K_CREDIT_DROP] += r.pain_bound && r.paidtd <= 0;
        }
        if (r.lot) {
            bool early = r.lot == 1;
            m[early ? K_EARLY : K_LAST] += r.y;
            m[early ? K_FIRST_TIES : K_FULL_TIES] += r.tie >= 2;
            m[early ? K_DRAIN : K_EMPTY_LAST] += r.h == EMPTY;
        }
        if (t < mode / 256)
            return;
        if (r.h == HARM) {
            m[K_DAMAGE_AFTER] -= r.y;
            m[K_DAMAGE_EVENT_POST]++;
        }
        if (r.lot)
            m[r.lot == 1 ? K_PAY_BARE : K_PAY_LAST] += r.y;
        m[K_POST_ACT] += r.a;
        if (r.a)
            controls[r.work - 1] = true;
        if (r.soft) {
            ++m[K_POST_AXIAL_LAP];
            ++m[K_POST_AXIAL];
        }
        if (r.shear) {
            ++m[K_POST_SHEAR_LAP];
            ++m[K_POST_SHEAR];
        }
        if (r.ridge) {
            if (!touched)
                ++m[K_POST_RIDGE_LAP];
            ++m[K_POST_RIDGE];
            touched = true;
        }
        if (r.lot == 1) {
            earlier = (r.h == FOOD);
            m[K_POST_EMPTY_EARLY] += r.h == EMPTY;
        }
        if (r.lot == 2) {
            ++m[K_POST_DISK];
            m[K_POST_EMPTY_DISK] += r.h == EMPTY;
            if (r.h == FOOD) {
                ++m[K_POST_RICH_LAP];
                if (earlier)
                    ++m[K_POST_FEED_BOTH];
            }
        }
        if (r.stopwall) {
            ++m[K_POST_STOPWALL];
            if (r.died)
                ++m[K_POST_DIED_STOP];
        }
        if (r.h == BUMP)
            m[K_POST_WORK] += (r.ux * r.ux + r.uy * r.uy) >> 2;
        if (r.bound)
            ++m[K_POST_BOUND];
        m[K_POST_HIGH] += r.a && (r.impact > 180);
        if (!r.died && r.a && r.h != EMPTY && !r.ctx && ((r.credit >> 4) & 1))
            ++m[K_POST_PRIOR_ACT];
        if (!r.died && lastcue && (r.stopwall || (r.h == FOOD && r.lot == 2))) {
            auto record = [&](int positive, int negative, int value) {
                m[r.stopwall ? negative : positive] += value;
            };
            int n = r.t - 1 - lastcue;
            record(K_DISK_CONTACT, K_WALL_CONTACT, 1);
            record(K_DISK_GAP_TOT, K_WALL_GAP_TOT, n);
            record(K_DISK_TD_POS, K_WALL_TD_POS, r.paidtd > 0);
            record(K_DISK_TD_NEG, K_WALL_TD_NEG, r.paidtd < 0);
            if (!(r.z[6] || r.z[7])) {
                record(K_DISK_INSTANT_FREE, K_WALL_INSTANT_FREE, 1);
                record(K_DISK_CLEAR7, K_WALL_CLEAR7, n > 6);
                if (!r.ctx) {
                    record(K_DISK_PHIZ, K_WALL_PHIZ, 1);
                    record(K_DISK_ALLZERO, K_WALL_ALLZERO, n > 6 && unbroken);
                    record(K_DISK_ACTOR, K_WALL_ACTOR, (r.credit >> 1) & 1);
                    record(K_DISK_CRITIC, K_WALL_CRITIC, (r.credit >> 2) & 1);
                    record(K_DISK_TRACE, K_WALL_TRACE, (r.credit >> 4) & 1);
                    record(K_DISK_TAG, K_WALL_TAG, r.credit & 1);
                    record(K_DISK_OLD, K_WALL_OLD, (r.credit >> 3) & 1);
                    record(K_DISK_EITHER, K_WALL_EITHER, !!(r.credit & 6));
                }
            }
        }
        m[K_POST_BOUNDED] += r.pain_bound;
        m[K_POST_MULTI] += r.dual;
        m[K_POST_READ] += !!r.mask;
        m[K_POST_QUIET] += !!r.quiet;
        m[K_POST_CTX] += !!r.ctx;
        m[K_POST_RESID] += !!r.residual;
        m[K_POST_BOOT] += !!r.nextval;
        m[K_POST_RELAX] += r.relaxed || r.braked;
        m[K_POST_CUTCELL] += !!r.removed;
        m[K_POST_CUTLINK] += r.snip;
        if (!r.cross)
            return;
        m[K_POST_CROSS]++;
        a.seen = true;
        int interval = a.close - a.end - 1;
        if (interval < 33)
            return;
        m[K_QUAL]++;
        m[K_HIT] += r.right;
        m[K_GAP_SUM] += interval;
        m[K_GAP_WINDOW] += interval <= 45;
        m[K_GAP_MAX] = std::max(interval, m[K_GAP_MAX]);
        m[K_HAS_SIL] += a.silent;
        m[K_HAS_LONG] += a.longcell;
        m[K_WRITE_B] += !!a.wrote;
        m[K_LONG_B] += !!a.longwrite;
        m[K_LIVE_B] += !!a.kept;
        m[K_READ_B] += a.read;
        m[K_PROJECT_B] += a.project;
        m[K_RESID_B] += a.use;
        m[K_RESID_LAP] += a.use && a.project;
        m[K_NOCTX_FAR] += a.read && !a.project;
        m[K_B_PLUS] += a.farPlus;
        m[K_C_PLUS] += a.nearPlus;
        int pos = (t / 88) % 20, idx = K_ELIG0 + 4 * (t / 1760);
        m[idx] += 1 << pos;
        if (a.farPlus)
            m[idx + 1] += 1 << pos;
        if (a.nearPlus)
            m[idx + 2] += 1 << pos;
        if (r.right)
            m[idx + 3] += 1 << pos;
        int side = 2 * a.nearPlus + a.farPlus;
        int paired = side ^ 1;
        if (r.right)
            hits[side] |= 1 << count[side];
        if (count[paired] > count[side]) {
            m[K_PAIRS] += 2;
            m[K_GOOD] += r.right + ((hits[paired] >> count[side]) & 1);
        }
        ++count[side];
    }
    void finish(const Pool &p, int *out) {
        for (int i = 0; i < CAP; ++i) {
            if (controls[i])
                ++m[K_ACTUATORS];
            if ((p.alive >> i) & 1)
                ++m[(!i || p.c[i].motor) ? K_LAST_MOTOR : K_LAST_SILENT];
        }
        m[K_CASH] = p.cash;
        m[K_R] = std::max(0, p.cash - START);
        std::copy(m, m + STRIDE, out);
    }
};
