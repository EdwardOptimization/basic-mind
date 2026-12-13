// Independent accounting from already observable matches. Never used for choice or fertility.
#include "format.h"
#include <algorithm>
#include <cstring>
#include <omp.h>
namespace mg4::cashbook {
enum Column {
    CHARGED,
    MOVED,
    NAPPED,
    QUIET,
    LOSS,
    FATAL,
    HARVEST,
    TREASURE,
    PENALTY,
    STABS,
    METABOLIC,
    MOTOR,
    THOUGHT,
    OWN,
    GRANT,
    OCCUPIED,
    CAPTICKS,
    DIVIDE,
    REMOVE,
    SIB,
    REUSE,
    CONNECTED,
    PULSES,
    CREDIT,
    EDIT,
    LOOK,
    VIEW,
    REVISED,
    SIGNAL,
    KNOWN,
    CORRECT,
    CLAIMS,
    FIRST,
    ALONE,
    SHARED,
    VACANT,
    LOWER,
    WRITES,
    EVEN,
    TIME_SUM,
    RICH_PLATE,
    TOP,
    RICH_TOP,
    CHAIN,
    EDGES,
    CYCLE,
    BRANCH,
    LIVE_END,
    NO_GRANT,
    RESTATED,
    MIN_E,
    R0,
    E1,
    LOW,
    HIGH,
    NCOL
};
struct Bill {
    int a[NCOL];
};
struct Wallet {
    int cash = 43200, cells = 1, reserve = 960, dry = 43200, drydeath = 0;
};
struct Claim {
    int tick = 100000, entrants = 0, count = 0, size = 0, paid = 0;
};
#define VERIFY(p)                                                                                          \
    do {                                                                                                   \
        if (!(p))                                                                                          \
            return __LINE__;                                                                               \
    } while (0)
static int ledger(const Frame *stream, const Tissue *states, const Summary *totals, int stride, int seats,
                  int span, int width, int segments, const int *ends, Change change, Bill *prices) {
    Wallet purse[6];
    int conceal[6]{};
    for (int j = 0; j < seats; j++) {
        int mask = (change.role < 0 || change.role == j) ? change.cut : 0;
        conceal[j] = mask & MASK;
        if (mask & NO_YOLK)
            purse[j].reserve = 0;
    }
    bool privateMeal = (change.individual & 1);
    int lo = 0;
    for (int k = 0; k < segments; k++) {
        int hi = ends[k];
        VERIFY(hi > lo && hi % width == 0 && hi <= span);
        Bill *b = prices + k * seats;
        std::fill_n(b, seats, Bill{});
        for (int j = 0; j < seats; j++) {
            b[j].a[MIN_E] = purse[j].cash;
            b[j].a[R0] = purse[j].cash;
            b[j].a[LOW] = CAP + 1;
        }
        for (int start = lo; start < hi; start += width) {
            Claim pots[10]{};
            int seen[6]{};
            // First recover the sorted arrival clocks without reading the stock masks.
            for (int tick = start; tick < start + width; tick++) {
                auto row = stream + size_t(tick) * stride;
                for (int j = 0; j < seats; j++) {
                    auto f = row[j].a;
                    int lot = f[LOT];
                    if (!lot)
                        continue;
                    VERIFY(lot > 0 && lot < 10 && !(seen[j] & (1 << lot)));
                    seen[j] |= 1 << lot;
                    Claim &c = pots[lot];
                    if (!c.size) {
                        c.size = f[CLAIM];
                        c.tick = tick;
                    }
                    VERIFY(c.size > 0 && c.size == f[CLAIM] && c.size % 60 == 0);
                    c.entrants++;
                    c.count += c.tick == tick;
                    c.paid += f[NET];
                }
            }
            for (auto c : pots)
                if (c.size)
                    VERIFY(c.paid == c.size * (privateMeal ? c.entrants : 1));
            for (int tick = start; tick < start + width; tick++) {
                auto row = stream + size_t(tick) * stride;
                for (int j = 0; j < seats; j++) {
                    const int *f = row[j].a;
                    auto &w = purse[j];
                    auto a = b[j].a;
                    if (w.cash <= 0) {
                        VERIFY(!f[TIME] && !f[ACT] && !f[NET] && !f[DIED]);
                        continue;
                    }
                    VERIFY(f[TIME] == tick + 1 && f[CASH] == w.cash && f[COUNT0] == w.cells &&
                           f[Y0] == w.reserve);
                    VERIFY(f[ACT] >= 0 && f[ACT] <= 6 && (!f[ACT] || f[ACT] == 1 + f[BET]));
                    VERIFY(f[ACT] != 1 || (!f[NET] && !f[CLAIM] && f[OUT] == STALL));
                    VERIFY(!(f[READSET] & ~f[POSSIBLE]) && __builtin_popcount(f[READSET]) == f[READS]);
                    VERIFY(f[BURDEN] == 2 * f[READS] && (!f[ACT] || f[BEFORE] == f[BET] || f[READS]));
                    if (tick >= 128)
                        w.reserve = 0;
                    int build = (f[BABY] || f[DIED] == 2) ? 120 : 0;
                    int grant = std::min(w.reserve, build);
                    w.reserve -= grant;
                    VERIFY(f[Y1] == w.reserve && f[EMBRYO] == grant && f[CHARGE] == build - grant);
                    int move = (f[ACT] || f[DIED] == 4) ? (f[BET] ? 48 : 12) : 0;
                    VERIFY(f[DRIVE] == move);
                    int sum = 24 + w.cells;
                    int remain = w.cash - sum;
                    VERIFY(f[THEN] == remain);
                    int code = remain <= 0                                           ? 1
                               : remain - f[CHARGE] <= 0                             ? 2
                               : remain - f[CHARGE] - f[BURDEN] <= 0                 ? 3
                               : remain - f[CHARGE] - f[BURDEN] - move <= 0          ? 4
                               : remain - f[CHARGE] - f[BURDEN] - move + f[NET] <= 0 ? 5
                                                                                     : 0;
                    VERIFY(code == f[DIED] && (code == 0 || code == 5 || (!f[ACT] && !f[NET])));
                    int fee = sum + f[CHARGE] + move + f[BURDEN];
                    w.cash -= fee;
                    a[MIN_E] = std::min(a[MIN_E], w.cash);
                    if (!w.drydeath) {
                        w.dry -= fee + grant;
                        if (w.dry > 0)
                            w.dry += f[NET];
                        if (w.dry <= 0)
                            w.drydeath = tick + 1;
                    }
                    w.cash += f[NET];
                    a[MIN_E] = std::min(a[MIN_E], w.cash);
                    w.cells += int(f[BABY] != 0) - int(f[RECYCLE] != 0);
                    VERIFY(w.cash == f[END] && w.cells == f[COUNT1] && w.cells > 0 && w.cells <= CAP);
                    a[CHARGED]++;
                    a[MOVED] += f[ACT] != 0;
                    a[QUIET] += f[ACT] == 1;
                    a[NAPPED] += f[NAP];
                    if (code) {
                        a[LOSS] = tick + 1;
                        a[FATAL] = code;
                    }
                    a[HARVEST] += std::max(0, f[NET]);
                    a[PENALTY] += std::max(0, -f[NET]);
                    a[STABS] += f[NET] < 0;
                    a[METABOLIC] += 24;
                    a[MOTOR] += move;
                    a[THOUGHT] += f[BURDEN];
                    a[OWN] += f[CHARGE];
                    a[GRANT] += grant;
                    a[OCCUPIED] += f[COUNT0];
                    a[CAPTICKS] += f[COUNT0] == CAP;
                    a[LOW] = std::min(a[LOW], f[COUNT0]);
                    a[HIGH] = std::max(a[HIGH], f[COUNT0]);
                    a[DIVIDE] += f[BABY] != 0;
                    a[REMOVE] += f[RECYCLE] != 0;
                    a[SIB] += f[MOTHER] < 0;
                    a[REUSE] += f[WOKE] != 0;
                    a[CONNECTED] += f[HOOK] != 0;
                    a[PULSES] += f[MESSAGE] != 0;
                    a[CREDIT] += f[TRACEBACK] != 0;
                    a[EDIT] += f[SPREAD] != 0;
                    a[LOOK] += f[READS] != 0;
                    a[VIEW] += f[READS];
                    a[REVISED] += f[ACT] && f[BEFORE] != f[BET];
                    a[SIGNAL] += f[OUT] == SHIFT;
                    a[KNOWN] += f[FORWARD];
                    a[CORRECT] += f[HIT];
                    int lot = f[LOT];
                    if (!lot) {
                        VERIFY(f[NET] <= 0 && !f[LATE] && !f[CLAIM]);
                        continue;
                    }
                    auto c = pots[lot];
                    int ontime = privateMeal || tick == c.tick;
                    int sharing = privateMeal ? 1 : c.count;
                    int entrants = privateMeal ? 1 : c.entrants;
                    VERIFY(f[ACT] > 1 && f[NET] == ontime * c.size / sharing && f[LATE] == 1 - ontime);
                    VERIFY(f[NATIVE] == (ontime ? MEAL : EMPTY));
                    VERIFY(f[OUT] == (ontime                                ? MEAL
                                      : (conceal[j] && tick >= change.when) ? REBOUND
                                                                            : EMPTY));
                    VERIFY(f[OUT] != EMPTY || (!f[EFFECT] && !f[SPREAD] && !f[INTEGER]));
                    a[CLAIMS]++;
                    a[FIRST] += ontime;
                    a[ALONE] += entrants == 1;
                    a[SHARED] += ontime && sharing > 1;
                    a[VACANT] += 1 - ontime;
                    a[LOWER] += !ontime && (f[EFFECT] < 0 || f[SPREAD] < 0);
                    a[WRITES] += !ontime && f[INTEGER];
                    a[EVEN] += c.size / entrants;
                    a[TIME_SUM] += tick - start;
                    a[RICH_PLATE] += lot % 2;
                    a[TREASURE] += c.size;
                    a[TOP] = std::max(a[TOP], lot);
                    a[RICH_TOP] = std::max(a[RICH_TOP], lot % 2 ? lot : 0);
                }
            }
        }
        for (int j = 0; j < seats; j++) {
            auto a = b[j].a;
            auto &w = purse[j];
            a[NO_GRANT] = w.drydeath;
            a[RESTATED] = std::max(w.dry - 43200, 0);
            a[E1] = w.cash;
            if (!a[CHARGED])
                a[LOW] = 0;
            if (states) {
                auto &s = states[size_t(hi - 1) * stride + j];
                VERIFY(s.size == w.cells && s.energy == w.cash && s.yolk == w.reserve);
                VERIFY(__builtin_popcountll(s.live) == s.size && !(s.live >> CAP));
                if (w.cash > 0) {
                    a[LIVE_END] = s.size;
                    for (int id = 1; id <= CAP; id++)
                        if ((s.live >> (id - 1)) & 1) {
                            auto &v = s.pool[id - 1];
                            a[EDGES] += v.wire != 0;
                            a[BRANCH] += v.peer != 0;
                            Bits seen = 0;
                            int q = id;
                            while (q) {
                                VERIFY(q <= CAP);
                                auto bit = Bits(1) << (q - 1);
                                VERIFY(bit & s.live);
                                if (seen & bit) {
                                    a[CYCLE] = 1;
                                    break;
                                }
                                seen |= bit;
                                q = s.pool[q - 1].wire;
                            }
                            a[CHAIN] = std::max(a[CHAIN], __builtin_popcountll(seen));
                        }
                }
            }
        }
        lo = hi;
    }
    VERIFY(lo == span);
    for (int j = 0; j < seats; j++) {
        auto &w = purse[j];
        auto r = totals[j].a;
        VERIFY(w.cash == r[ENERGY] && std::max(w.cash - 43200, 0) == r[SURPLUS] &&
               r[FINALCOUNT] == w.cells);
    }
    return 0;
}
extern "C" int receipts(int n, int seats, int span, int width, int k, const Frame *stream,
                        const Tissue *states, const Summary *totals, const Change *ch, const int *ends,
                        Bill *price) {
    int err = 0;
#pragma omp parallel for reduction(max : err) schedule(static)
    for (int i = 0; i < n; i++) {
        int value = ledger(stream + i * seats, states ? states + i * seats : nullptr, totals + i * seats,
                           n * seats, seats, span, width, k, ends + i * k, ch[i], price + i * seats * k);
        err = std::max(err, value);
    }
    return err;
}
} // namespace mg4::cashbook
