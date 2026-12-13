// Third-party bookkeeping. No policy, terrain implementation or external query interface.
#include "format.h"
#include <algorithm>
#include <cstring>
#include <omp.h>
namespace mg4::events {
enum Descriptor {
    PASS1,
    PASS2,
    PASS3,
    PASS4,
    MAJOR1,
    MAJOR2,
    MAJOR3,
    MAJOR4,
    PAID1,
    PAID2,
    PAID3,
    PAID4,
    DINNER1,
    DINNER2,
    DINNER3,
    DINNER4,
    SPEND1,
    SPEND2,
    SPEND3,
    SPEND4,
    HURT1,
    HURT2,
    HURT3,
    HURT4,
    SET1,
    SET2,
    SET3,
    DENIED,
    TAKEN,
    FASTEST,
    LOCKED_AT,
    LAST1,
    FIRST1,
    RACE4,
    GUIDE0,
    GUIDE1,
    GUIDE2,
    KNOWN_USE,
    STALE,
    PLANNED,
    DETOUR,
    BUMP,
    COLD,
    BUSY,
    LOCATIONS,
    PARTIAL,
    DN
};
struct Row {
    int v[DN];
};
inline bool active(const Tissue &b, int k) {
    return k > 0 && k <= CAP && ((b.live >> (k - 1)) & 1);
}
#define MUST(expr)                                                                                         \
    do {                                                                                                   \
        if (!(expr))                                                                                       \
            return __LINE__;                                                                               \
    } while (0)
static int scan(const Frame *records, const Tissue *states, int stride, int span, int segments,
                const int *ends, const Change &ch, int seat, const World &w, Row *out) {
    const int operation = (ch.role < 0 || ch.role == seat) ? ch.cut : 0;
    const bool born_alone = (ch.individual >> (seat + 8)) & 1;
    int beg = 0, age = 0, level = 0, history = 0, prior = -1, flags = 0;
    const Tissue *previous = nullptr;
    for (int i = 0; i < segments; ++i) {
        int last = ends[i];
        MUST(last > beg && last <= span && last % 24 == 0);
        out[i] = Row{};
        auto r = out[i].v;
        bool explored[256]{};
        bool awake[CAP + 1]{};
        for (int t = beg; t < last; t++) {
            int sub = t % 24;
            int trip = t / 24;
            if (!sub) {
                level = history = flags = 0;
                prior = -1;
            }
            const int *e = records[size_t(t) * stride].a;
            const Tissue &s = states[size_t(t) * stride];
            int mask = (t >= ch.when ? operation : 0) | (born_alone ? STOP_SPLIT : 0);
            if (!e[TIME]) {
                MUST(previous && previous->energy <= 0 && std::memcmp(&s, previous, sizeof(Tissue)) == 0);
                for (int col = 0; col < FIELDS; col++)
                    MUST(e[col] == 0);
                continue;
            }
            MUST(s.age == ++age && s.age == t + 1 && e[COUNT1] == s.size);
            MUST(s.energy == e[END] && s.yolk == e[Y1] && s.size == __builtin_popcountll(s.live));
            MUST(s.size >= 1 && s.size <= CAP && !(s.live >> CAP) && active(s, s.last));
            MUST(!s.trace || active(s, s.trace));
            MUST(e[CASH] == (previous ? previous->energy : 43200));
            MUST(e[COUNT0] == (previous ? previous->size : 1));
            if (!t)
                MUST(s.size == 1 && s.live == 1);
            if (mask & STOP_SPLIT)
                MUST(!e[BABY] && !e[CHARGE] && !e[EMBRYO]);
            if (mask & NO_PRUNE)
                MUST(!e[RECYCLE]);
            if (mask & (UNWIRE | LONE))
                MUST(!e[TRACEBACK] && !e[SPREAD] && !e[HOOK] && !e[MESSAGE]);
            if (mask & (NO_PLAN | LONE))
                MUST(!e[READS] && !e[READSET] && !e[BURDEN]);
            if (mask & (NO_PLAN | LONE | BILL_ONLY))
                MUST(e[BEFORE] == e[BET]);
            if (mask & LONE) {
                MUST(previous && previous->last == s.last && s.live == previous->live && !e[BABY] &&
                     !e[RECYCLE] && !e[WOKE]);
                MUST(std::memcmp(s.root, previous->root, 256) == 0);
                int index = s.last - 1;
                MUST(!std::memcmp(s.pool, previous->pool, sizeof(Cell) * index));
                MUST(!std::memcmp(s.pool + index + 1, previous->pool + index + 1,
                                  sizeof(Cell) * (CAP - index - 1)));
            }
            previous = &s;
            if (e[DIED] == 1)
                continue;
            bool calm = w.mode == 5 || (w.mode == 4 && trip >= 64);
            MUST((e[FLAG0] >> 7) == int(calm) && (e[FLAG1] >> 7) == int(calm));
            if (sub)
                MUST(prior == e[STARTNODE] && flags == e[FLAG0]);
            prior = e[STOPNODE];
            flags = e[FLAG1];
            if (e[NAP]) {
                MUST(!e[STARTNODE] && !e[STOPNODE] && !e[ACT]);
                continue;
            }
            MUST(e[STARTNODE] > 0 && (e[STARTNODE] - 1) / 8 == level);
            MUST(((e[FLAG0] >> 4) & 7) == history);
            if (!e[ACT])
                continue;
            int key = e[ACTIVE];
            MUST(key > 0 && key == s.last && unsigned(e[TOKEN]) < 256);
            r[BUSY] += !awake[key];
            awake[key] = true;
            r[LOCATIONS] += !explored[e[TOKEN]];
            explored[e[TOKEN]] = true;
            r[COLD] += s.pool[key - 1].skin != e[TOKEN];
            int pick = e[BET], pre = e[BEFORE];
            MUST(0 <= pick && pick < 6 && pre >= 0 && pre < 6);
            int read = e[READSET];
            bool was = (read >> pre) & 1, became = (read >> pick) & 1;
            if (pre != pick) {
                MUST(was || became);
                r[was && became ? GUIDE2 : was ? GUIDE1 : GUIDE0]++;
            }
            if (became) {
                r[KNOWN_USE]++;
                r[STALE] += !(e[HIT] && e[OUT] == SHIFT);
                MUST(e[OUT] != SHIFT || e[FORWARD] == 1);
            }
            r[PLANNED] += read != 0;
            r[SPEND1 + level]++;
            r[HURT1 + level] += e[NET] < 0 ? -e[NET] : 0;
            r[DETOUR] += e[NATIVE] == REBOUND;
            r[BUMP] += e[NATIVE] == STALL;
            if (e[NATIVE] == SETTLE) {
                MUST(!calm && level == 3 && !e[LOT] && !e[NET] && !e[STOPNODE] && history != 7);
                r[DENIED]++;
            }
            int lot = e[LOT];
            if (lot) {
                MUST((lot - 1) / 2 == level && level <= 3 && e[NATIVE] == (e[LATE] ? EMPTY : MEAL));
                int expected = calm                    ? 144
                               : ((e[FLAG0] >> 2) & 3) ? (lot % 2 ? 108 : 30)
                                                       : (lot % 2 ? 156 : 48);
                MUST(e[CLAIM] == 60 * expected);
                r[PASS1 + level]++;
                r[MAJOR1 + level] += lot % 2;
                r[PAID1 + level] += e[NET] > 0;
                r[DINNER1 + level] += e[NET];
                if (!calm) {
                    MUST(sub >= level * 2 + 1);
                    if (lot == 1) {
                        if (!r[FIRST1])
                            r[FIRST1] = t + 1;
                        r[LAST1] = t + 1;
                    }
                    if (level != 3) {
                        if (lot % 2) {
                            history |= 1 << level;
                            r[SET1 + level] += e[LATE];
                        }
                        level++;
                        MUST(e[STOPNODE] > 0 && (e[STOPNODE] - 1) / 8 == level);
                    } else {
                        MUST(!e[STOPNODE]);
                        if (lot == 7) {
                            MUST(history == 7);
                            r[TAKEN] += e[NET] > 0;
                            r[RACE4] += sub + 1;
                            if (!r[LOCKED_AT])
                                r[LOCKED_AT] = t + 1;
                            r[FASTEST] = r[FASTEST] ? std::min(sub + 1, r[FASTEST]) : sub + 1;
                        }
                    }
                } else
                    MUST(!e[STOPNODE] && lot == 1);
            }
            MUST(((e[FLAG1] >> 4) & 7) == history);
            if (sub == 23 && !calm && prior > 0)
                r[PARTIAL]++;
        }
        beg = last;
    }
    MUST(beg == span);
    return 0;
}
extern "C" int trace_check(const Frame *frame, const Tissue *s, int n, int seats, int span, int k,
                           const int *ends, const Change *mods, const World *w, Row *out) {
    int err = 0;
#pragma omp parallel for schedule(static) reduction(max : err)
    for (int j = 0; j < n * seats; ++j) {
        int i = j / seats;
        int rc =
            scan(frame + j, s + j, n * seats, span, k, ends + i * k, mods[i], j % seats, w[i], out + j * k);
        err = std::max(err, rc);
    }
    return err;
}
} // namespace mg4::events
