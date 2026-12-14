#pragma once
#include "tissue.h"
namespace mg6 {
template <class Map>
M6 void advance(Tissue &b, Map &area, const DNA &g, const World &w, U key, int seat, int t, int op, int *f) {
    if (b.energy <= 0)
        return;
    if (start(b, t, f))
        return;
    flatten(b, g, op, f);
    f[STARTNODE] = area.node + 1;
    f[FLAG0] = area.flag();
    if (area.node < 0)
        f[NAP] = 1;
    else {
        Sensation s{area.skin(key), noise(key, t, 20 + seat)};
        choose(b, g, s, op, f);
        if (f[ACT])
            area.act(w, key, f[ACT] - 1, f);
    }
    f[STOPNODE] = area.node + 1;
    f[FLAG1] = area.flag();
}
template <class Map>
M6 void settle(Tissue &b, Map &area, int empty, int share, int cnt, int t, int op, U key, int *f) {
    if (!f[TIME])
        return;
    f[AVAILABLE] = empty;
    f[SEALED] = empty | share;
    if (f[ACT]) {
        int lot = f[LOT];
        if (lot) {
            f[TIES] = cnt;
            if (empty & (1 << (lot - 1))) {
                f[LATE] = 1;
                f[NATIVE] = EMPTY;
                f[NET] = 0;
            } else {
                f[NATIVE] = MEAL;
                f[STOCK] = f[CLAIM];
                f[NET] = f[CLAIM] / cnt;
            }
        }
        bool mask = (op & MASK) && f[NATIVE] == EMPTY;
        int next = area.node < 0 ? -1 : area.skin(key);
        experience(b, {mask ? REBOUND : f[NATIVE], f[NET], next}, op, f);
    }
    (void)t;
    f[EDGES1] = b.axons;
    f[COUNT1] = b.size;
    f[END] = b.energy;
    f[Y1] = b.yolk;
    f[TRAIL] = code(b.writes, b.folded, b.ache, b.mood);
    f[LASTCODE] = code(b.last, b.cursor, b.ready, b.age & 255);
}
M6 void tally(int *s, const int *f, int t, int sub) {
    if (!f[TIME])
        return;
    ++s[TICKS];
    s[STEPS] += f[ACT] != 0;
    s[SLEEP] += f[NAP];
    s[BASAL] += BASE;
    s[RENT] += 4 * f[COUNT0] + f[EDGES0];
    s[MOTION] += f[DRIVE];
    s[THINK] += f[BURDEN];
    s[BUILD] += f[CHARGE] + f[EMBRYO] + f[BINDCOST];
    s[PAID] += f[CHARGE] + f[BINDCOST];
    s[SUBSIDY] += f[EMBRYO];
    s[FOOD] += high(f[NET], 0);
    s[PAIN] += high(-f[NET], 0);
    s[WOUNDS] += f[NET] < 0;
    s[MEALS] += f[NET] > 0;
    s[PLATES] += f[LOT] != 0;
    s[DEPLETED] += f[LATE];
    s[DEAD] = f[DIED];
    s[MAXCOUNT] = high(s[MAXCOUNT], high(f[COUNT0], f[COUNT1]));
    s[MITOSIS] += f[BABY] != 0;
    s[PRUNED] += f[RECYCLE] != 0;
    s[SISTERS] += f[MOTHER] < 0;
    s[WAKEN] += f[WOKE] != 0;
    s[JOIN] += f[HOOK] != 0;
    s[CALLS] += f[MESSAGE] != 0;
    s[PASS] += f[TRACEBACK] != 0;
    s[PREVIEWS] += f[READS] != 0;
    s[QUERIES] += f[READS];
    s[REVISE] += f[ACT] && f[BEFORE] != f[BET];
    s[HADLINK] += f[EXISTING];
    s[NATURALFIT] += f[UNSHIFTED];
    s[ZERO] += f[ACT] == 1;
    s[ATTACH] += f[INTEGER];
    s[CROWD] += f[TIES] > 1 && !f[LATE];
    s[LAG] += f[CLAIM] - high(0, f[NET]);
    s[BONUS] += f[CLAIM];
    s[UNUSED] += t == TERM ? f[Y0] : 0;
    s[DIGEST] =
        int((U(s[DIGEST]) * 0x9e3779b9u + U(f[END])) ^ (U(f[TRAIL]) + U(f[ACT]) * 2047u + U(f[SEALED])));
    s[MAXEDGES] = high(s[MAXEDGES], high(f[EDGES0], f[EDGES1]));
    s[LEASE] += f[EDGES0];
    s[INSTALL] += f[BINDCOST];
    s[SEVER] += f[TRIMMED];
    s[INCIDENT] += f[DROPPED];
    s[RX] += f[SPINE] != 0;
    s[MOVED] += f[REDIRECT];
    s[HOPS] += f[HEIGHT] >= 2;
    s[DEPTH] = high(s[DEPTH], f[HEIGHT]);
    s[MATCHES] += f[ORIGIN] != 0;
    s[BOUND] += f[CONTACT] != 0;
    s[MULTI] += f[INBOUND] + (f[HOOK] != 0) >= 2;
    s[PUMP] += f[POTENT];
    s[FADE] += f[WEAK];
    s[MODIFIED] += f[SYNDELTA] != 0;
    s[SWAPS] += f[TRUE_TAG] != f[TAG];
    s[INFLUENCE] += f[DENDRITE] != 0;
    s[RETURNED] += f[REWIRED] != 0;
    s[HASGROW] += f[GROW] != 0;
    s[ALTERED] += f[CLAMPED];
    s[RECODE] += f[MUTED];
    s[HELD20] += f[SOURCE_GAP] > 20 && f[SPINE];
    s[DELAY20] += f[INPUT_GAP] > 20 && f[SPINE];
    s[BG_WRITES] += f[BACKGROUND] != 0;
    s[BG_DELAY] += f[RELAY_AGE] > 20;
    s[LATCH] += f[INGRESS] && f[CARRIER_AGE] > 8;
    s[OUTWARD] += f[WRITTEN];
    s[DEVELOPMENT] += f[LOCAL_DIFF];
    s[FACET] += f[OLD_FATE] != f[NEW_FATE];
    s[DRIFT] += f[REGULATED];
    s[NEAR] += f[SPINE] && f[SOURCE_GAP] <= 1;
    s[OLDLINK] += f[CONTACT] && !f[HOOK];
    s[CHEMFAIL] += f[ORIGIN] && !f[CONTACT];
    s[OVERTURN] += f[REDIRECT] && f[ACT];
    s[TOTALCODE] += f[VIRTUAL];
    s[BAD] += f[EDGES0] + (f[HOOK] != 0) - f[TRIMMED] - f[DROPPED] != f[EDGES1] ||
              f[BURDEN] != READ * pop(f[READSET]) || f[EDGES1] > FAN * f[COUNT1] ||
              (f[READSET] & ~f[POSSIBLE]) ||
              f[END] != f[CASH] - BASE - 4 * f[COUNT0] - f[EDGES0] - f[CHARGE] - f[BINDCOST] - f[DRIVE] -
                            f[BURDEN] + f[NET] ||
              (f[OUT] == EMPTY && f[INTEGER]) || (f[LOT] && (!f[TIES] || !f[CLAIM])) ||
              (f[NET] > 0 && (!f[LOT] || f[LATE])) || (f[EMBRYO] && t >= TERM);
    s[LATEWRITE] += f[LATE] && f[INTEGER];
    s[RICH] += (f[LOT] & 1);
    s[WAIT] += f[LOT] ? sub : 0;
}
M6 void finish(const Tissue &b, int *s) {
    s[ENERGY] = b.energy;
    s[SURPLUS] = high(0, b.energy - START);
    s[FINALCOUNT] = b.size;
    s[LASTEDGES] = b.axons;
    s[BAD] += b.axons != s[JOIN] - s[SEVER] - s[INCIDENT] ||
              b.energy != START - s[BASAL] - s[RENT] - s[PAID] - s[MOTION] - s[THINK] + s[FOOD] - s[PAIN] ||
              s[FINALCOUNT] != 1 + s[MITOSIS] - s[PRUNED] || s[PAID] + s[SUBSIDY] != s[BUILD] ||
              s[SUBSIDY] > YOLK || (s[DEAD] != 0) != (b.energy <= 0);
}
} // namespace mg6
