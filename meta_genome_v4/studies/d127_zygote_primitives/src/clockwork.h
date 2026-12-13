#pragma once
#include "tissue.h"
namespace mg4 {
template <class Map>
M4 void advance(Tissue &b, Map &area, const DNA &g, const World &w, U key, int seat, int t, int op,
                int *f) {
    if (b.energy <= 0)
        return;
    if (start(b, t, f))
        return;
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
M4 void settle(Tissue &b, Map &area, int empty, int share, int cnt, int t, int op, U key, int *f) {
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
    if (b.energy > 0 && (t + 1) % Map::WIDTH == 0)
        b.trace = 0;
    f[COUNT1] = b.size;
    f[END] = b.energy;
    f[Y1] = b.yolk;
    f[TRAIL] = code(b.trace, b.move, b.ache, b.mood);
    f[LASTCODE] = code(b.last, b.cursor, b.ready, b.age & 255);
}
M4 void tally(int *s, const int *f, int t, int sub) {
    if (!f[TIME])
        return;
    ++s[TICKS];
    s[STEPS] += f[ACT] != 0;
    s[SLEEP] += f[NAP];
    s[BASAL] += BASE;
    s[RENT] += f[COUNT0];
    s[MOTION] += f[DRIVE];
    s[THINK] += f[BURDEN];
    s[BUILD] += f[CHARGE] + f[EMBRYO];
    s[PAID] += f[CHARGE];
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
    s[FUTURE] += f[FORWARD];
    s[EXACT] += f[HIT];
    s[ZERO] += f[ACT] == 1;
    s[ATTACH] += f[INTEGER];
    s[CROWD] += f[TIES] > 1 && !f[LATE];
    s[LAG] += f[CLAIM] - high(0, f[NET]);
    s[BONUS] += f[CLAIM];
    s[UNUSED] += t == TERM ? f[Y0] : 0;
    s[DIGEST] =
        int((U(s[DIGEST]) * 0x9e3779b9u + U(f[END])) ^ (U(f[TRAIL]) + U(f[ACT]) * 2047u + U(f[SEALED])));
    s[BAD] += (f[READSET] & ~f[POSSIBLE]) ||
              f[END] != f[CASH] - BASE - f[COUNT0] - f[CHARGE] - f[DRIVE] - f[BURDEN] + f[NET] ||
              (f[OUT] == EMPTY && f[INTEGER]) || (f[LOT] && (!f[TIES] || !f[CLAIM])) ||
              (f[NET] > 0 && (!f[LOT] || f[LATE])) || (f[EMBRYO] && t >= TERM);
    s[LATEWRITE] += f[LATE] && f[INTEGER];
    s[RICH] += (f[LOT] & 1);
    s[WAIT] += f[LOT] ? sub : 0;
}
M4 void finish(const Tissue &b, int *s) {
    s[ENERGY] = b.energy;
    s[SURPLUS] = high(0, b.energy - START);
    s[FINALCOUNT] = b.size;
    s[BAD] += b.energy != START - s[BASAL] - s[RENT] - s[PAID] - s[MOTION] - s[THINK] + s[FOOD] - s[PAIN] ||
              s[FINALCOUNT] != 1 + s[MITOSIS] - s[PRUNED] || s[PAID] + s[SUBSIDY] != s[BUILD] ||
              s[SUBSIDY] > YOLK || (s[DEAD] != 0) != (b.energy <= 0);
}
} // namespace mg4
