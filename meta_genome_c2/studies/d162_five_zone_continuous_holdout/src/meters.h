#pragma once
#include "readouts.h"
// External instrument only. Never inspected by the acting organism.
struct Study {
    int c[STRIDE];
    int bt, ct, bs, cs, passed;
    U wrote, capable, locked;
    int presence, longslot, consumed, projected, effective, entered;
    int lastc, clean, railcontact, enabled;
    U driven;
    FN void before(const Pool &b, int, int t, int mode, int) {
        int phase = mode >> 8;
        if (t >= phase) {
            c[K_POST_TAGGED] += bool(b.tagged);
            c[K_POST_STRUCT_ACT]++;
            c[K_POST_SOLE] += b.n == 1;
        }
        int motor = 1, silent = 0, stable = 0;
        for (U live = b.alive & ~1u; live; live &= live - 1) {
            const Cell &z = b.c[lowbit(live)];
            motor += z.motor > 0;
            silent += !z.motor;
            stable += !z.motor && width(z) >= 33;
        }
        if (t >= phase)
            c[K_POST_AT_LEAST_3] += motor >= 3;
        c[K_MOTORS] += motor;
        c[K_SILENT] += silent;
        c[K_LONG] += stable;
        c[K_CELLS] += b.n;
        c[K_EDGES] += b.edges;
        if (t % 88 == 0) {
            bt = ct = bs = cs = passed = lastc = clean = railcontact = enabled = 0;
            wrote = capable = locked = 0;
            presence = longslot = consumed = projected = effective = entered = 0;
            c[K_OPEN]++;
            c[K_OPEN_SIL] += silent;
            c[K_OPEN_MOT] += motor;
            c[K_POST_OPEN] += t >= phase;
        }
        if (t == phase)
            c[K_PRE_CASH] = b.cash;
        if (t >= phase && b.n > 1) {
            c[K_POST_MULTI_CELL]++;
            int different = 0;
            for (U other = b.alive & ~1u; other && !different; other &= other - 1) {
                const Cell &q = b.c[lowbit(other)];
#pragma unroll
                for (int h = 0; h < 6; h++)
                    different |= q.r[h] != b.c[0].r[h];
            }
            c[K_POST_HETERO] += different;
        }
        if ((mode & 255) >= 3) {
            if (t >= 72 * 88) {
                c[K_END_N] += b.n;
                c[K_MOTOR_END] += motor;
                c[K_SILENT_END] += silent;
                c[K_LOAD_END] += stable;
                c[K_END_E] += b.edges;
            }
            if (t >= 32 * 88 && t < 48 * 88) {
                c[K_MID_N] += b.n;
                c[K_MID_E] += b.edges;
            }
        }
    }
    FN void preview(const Pool &b, const Frame &f, const DNA &) {
        if (f.mark == 2) {
            lastc = f.t;
            clean = 1;
        } else if (lastc && (f.ctx || f.z[6] || f.z[7]))
            clean = 0;
        if (passed)
            return;
        if (f.mark == 1) {
            if (!bt)
                c[K_AT_B]++;
            if (f.signal)
                c[K_POST_B_SIGNAL]++;
            if (f.quietwrite)
                c[K_POST_ANY_WRITE]++;
            if (f.protected_latch)
                c[K_POST_SIL_LOCKED]++;
            if (!bt)
                c[K_POST_B_SEEN_ANY] += b.n == 1;
            bt = f.t;
            bs = f.z[6] > 0;
            wrote |= U(f.source);
            c[K_B_FORM] += bool(f.child);
            c[K_B_NEW_SIL] += f.child && !b.c[f.child - 1].motor;
            for (U q = b.alive; q; q &= q - 1) {
                int i = lowbit(q);
                const auto &z = b.c[i];
                if (!z.motor) {
                    presence = 1;
                    if (width(z) >= 33) {
                        longslot = 1;
                        capable |= (1u << i) & U(f.source);
                    }
                }
            }
        }
        if (f.mark == 2 && !ct && bt) {
            ct = f.t;
            cs = f.z[7] > 0;
            c[K_POST_SEEN_C]++;
            c[K_POST_ANY_LONG] += capable != 0;
            c[K_POST_ANY_B_POSSIBLE] += presence;
            for (U q = capable; q; q &= q - 1) {
                int i = lowbit(q);
                const auto &z = b.c[i];
                if (!z.motor && z.wrote <= bt && z.wrote >= entered && valid(b, z))
                    locked |= 1u << i;
            }
        }
        if (f.mark == 1 && !entered)
            entered = f.t;
        if (f.t == ct)
            c[K_POST_ANY_LIVE] += locked != 0;
        if (f.mark == 2 && ct && locked) {
            bool really = false;
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (f.mask >> j & 1) {
                    int i = f.origin[j] - 1;
                    const Cell &q = b.c[i];
                    if ((locked >> i & 1) && q.wrote <= bt && q.wrote >= entered && !q.motor)
                        really = true;
                }
            if (really) {
                if (!consumed)
                    c[K_POST_ANY_READ]++;
                c[K_READ_CUE]++;
                consumed = 1;
                projected |= f.ctx != 0;
                effective |= f.residual != 0;
            }
        }
    }
    FN void tally(const Pool &b, const Frame &f, int t, int, int mode, U, const DNA &) {
        if (!f.t)
            return;
        const bool post = t >= (mode >> 8);
        c[K_TIME]++;
        c[K_ACT] += f.a;
        c[K_DEAD] += bool(f.died);
        c[K_RENT] += f.base;
        c[K_CONSTRUCTION] += f.build;
        c[K_WIRING] += f.wire;
        c[K_MOTION] += f.move;
        c[K_BILL] += f.cost;
        c[K_CHILD] += f.child != 0;
        c[K_BONDS] += f.bound != 0;
        c[K_DELETED] += f.removed != 0;
        c[K_SEVERED] += f.snip;
        c[K_ANY_MORE] += t >= 88 && f.child;
        c[K_QUIET_WRITES] += f.quietwrite;
        c[K_LINK_READ] += f.mask != 0;
        c[K_MULTI] += f.dual;
        c[K_READ_SIL] += f.quiet > 0;
        c[K_RESID] += f.residual > 0;
        c[K_NONZERO] += f.ctx != 0;
        c[K_BLOCKED] += f.stuck;
        c[K_GENTLE] += f.soft;
        c[K_HITWALL] += f.wall;
        c[K_X_SAT] += mag(f.ux) == 127;
        c[K_OUT_Y] += f.uy != 0;
        c[K_EFFORT_Y] += mag(f.uy);
        c[K_IMPACT] += f.impact;
        c[K_CROSS] += f.cross;
        c[K_RIGHT] += f.right;
        if (f.price)
            c[K_V1 + f.price - 1]++;
        if (f.mark == 1)
            c[K_REACHED_B]++;
        if (f.mark == 2)
            c[K_REACHED_C]++;
        if (f.y < 0) {
            c[K_BRUISE]++;
            c[K_PAIN] -= f.y;
            c[K_BRUISE_ALIVE] += !f.died;
            c[K_TOP_VALUE] += f.value > 0;
            c[K_CREDIT_DROP] += f.pain_bound && f.paidtd <= 0;
            if (post) {
                c[K_DAMAGE_AFTER] -= f.y;
                c[K_DAMAGE_EVENT_POST]++;
            }
        }
        if (f.lot == 1) {
            c[K_EARLY] += f.y;
            c[K_FIRST_TIES] += f.tie > 1;
            c[K_DRAIN] += f.h == EMPTY;
            if (post)
                c[K_PAY_BARE] += f.y;
        }
        if (f.lot == 2) {
            c[K_LAST] += f.y;
            c[K_FULL_TIES] += f.tie > 1;
            c[K_EMPTY_LAST] += f.h == EMPTY;
            if (post)
                c[K_PAY_LAST] += f.y;
        }
        if (!post)
            return;
        if (f.a)
            driven |= 1u << (f.work - 1);
        c[K_POST_ACT] += f.a;
        c[K_POST_AXIAL] += f.soft;
        c[K_POST_SHEAR] += f.shear;
        c[K_POST_RIDGE] += f.ridge;
        c[K_POST_STOPWALL] += f.stopwall;
        c[K_POST_DIED_STOP] += f.stopwall && f.died;
        c[K_POST_DISK] += f.lot == 2;
        c[K_POST_EMPTY_DISK] += f.lot == 2 && f.h == EMPTY;
        c[K_POST_EMPTY_EARLY] += f.lot == 1 && f.h == EMPTY;
        c[K_POST_WORK] += f.h == BUMP ? (f.ux * f.ux + f.uy * f.uy) / 4 : 0;
        c[K_POST_BOUND] += f.bound > 0;
        c[K_POST_PRIOR_ACT] += f.a && f.ctx == 0 && (f.credit & 16) && !f.died && f.h != EMPTY;
        c[K_POST_HIGH] += f.a && f.impact > 180;
        if (f.ridge && !railcontact) {
            c[K_POST_RIDGE_LAP]++;
            railcontact = 1;
        }
        if (f.soft)
            c[K_POST_AXIAL_LAP]++;
        if (f.shear)
            c[K_POST_SHEAR_LAP]++;
        if (f.h == FOOD && f.lot == 1)
            enabled = 1;
        if (f.h == FOOD && f.lot == 2) {
            c[K_POST_RICH_LAP]++;
            c[K_POST_FEED_BOTH] += enabled;
        }
        // Only an actual terminal settlement, never an empty plate or a death before learning.
        if (lastc && !f.died && (f.stopwall || (f.lot == 2 && f.h == FOOD))) {
            const int offset = f.stopwall ? K_WALL_CONTACT - K_DISK_CONTACT : 0;
            int delay = f.t - lastc - 1;
            bool free = f.z[6] == 0 && f.z[7] == 0 && !f.ctx;
            c[K_DISK_CONTACT + offset]++;
            c[K_DISK_CLEAR7 + offset] += delay >= 7 && !f.z[6] && !f.z[7];
            c[K_DISK_GAP_TOT + offset] += delay;
            c[K_DISK_PHIZ + offset] += free;
            c[K_DISK_ALLZERO + offset] += delay >= 7 && clean && free;
            c[K_DISK_INSTANT_FREE + offset] += !f.z[6] && !f.z[7];
            c[K_DISK_ACTOR + offset] += free && (f.credit & 2);
            c[K_DISK_CRITIC + offset] += free && (f.credit & 4);
            c[K_DISK_OLD + offset] += free && (f.credit & 8);
            c[K_DISK_TRACE + offset] += free && (f.credit & 16);
            c[K_DISK_TAG + offset] += free && (f.credit & 1);
            c[K_DISK_EITHER + offset] += free && (f.credit & 6);
            c[K_DISK_TD_POS + offset] += f.paidtd > 0;
            c[K_DISK_TD_NEG + offset] += f.paidtd < 0;
        }
        c[K_POST_BOUNDED] += f.pain_bound;
        c[K_POST_MULTI] += f.dual;
        c[K_POST_READ] += f.mask != 0;
        c[K_POST_QUIET] += f.quiet > 0;
        c[K_POST_CTX] += f.ctx != 0;
        c[K_POST_RESID] += f.residual != 0;
        c[K_POST_BOOT] += f.nextval != 0;
        c[K_POST_RELAX] += bool(f.braked || f.relaxed);
        c[K_POST_CUTCELL] += bool(f.removed);
        c[K_POST_CUTLINK] += f.snip;
        if (!f.cross)
            return;
        passed = 1;
        c[K_POST_CROSS]++;
        int lag = ct - bt - 1;
        if (!bt || lag < 33)
            return;
        c[K_QUAL]++;
        c[K_HIT] += f.right;
        c[K_GAP_SUM] += lag;
        c[K_GAP_WINDOW] += lag <= 45;
        if (lag > c[K_GAP_MAX])
            c[K_GAP_MAX] = lag;
        c[K_HAS_SIL] += presence;
        c[K_HAS_LONG] += longslot;
        c[K_WRITE_B] += wrote != 0;
        c[K_LONG_B] += capable != 0;
        c[K_LIVE_B] += locked != 0;
        c[K_READ_B] += consumed;
        c[K_PROJECT_B] += projected;
        c[K_RESID_B] += effective;
        c[K_RESID_LAP] += projected && effective;
        c[K_NOCTX_FAR] += consumed && !projected;
        c[K_B_PLUS] += bs;
        c[K_C_PLUS] += cs;
        int block = K_ELIG0 + 4 * (t / 1760), bit = 1 << ((t / 88) % 20);
        c[block] |= bit;
        c[block + 1] |= bs * bit;
        c[block + 2] |= cs * bit;
        c[block + 3] |= f.right * bit;
    }
    FN void close(const Pool &b, int *dst) {
        c[K_R] = b.cash > START ? b.cash - START : 0;
        c[K_CASH] = b.cash;
        c[K_ACTUATORS] = bits8(driven);
        c[K_LAST_SILENT] = 0;
        for (U live = b.alive & ~1u; live; live &= live - 1)
            c[K_LAST_SILENT] += !b.c[lowbit(live)].motor;
        c[K_LAST_MOTOR] = int(b.n) - c[K_LAST_SILENT];
        // Each cue queue is FIFO. Keep the first min(n+,n-) arrivals, omitting unmatched tails.
        for (int block = K_ELIG0; block < STRIDE; block += 4) {
            int ok = c[block + 3], arr = c[block];
            for (int j = 0; j < 2; j++) {
                int group = arr & (j ? c[block + 2] : ~c[block + 2]);
                U l = group & ~c[block + 1], r = group & c[block + 1];
                while (l && r) {
                    c[K_PAIRS] += 2;
                    c[K_GOOD] += bool((l & -l) & ok) + bool((r & -r) & ok);
                    l &= l - 1;
                    r &= r - 1;
                }
            }
        }
#pragma unroll 1
        for (int j = 0; j < STRIDE; j++)
            dst[j] = c[j];
    }
};
