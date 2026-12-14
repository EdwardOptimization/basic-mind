#include "graph5.h"
#include <cstdio>
#include <omp.h>
namespace mg5::graph {
// No original policy code. Count graph fan-in/out over distinct cells, and
// distinguish bursts on a newly created contact from reuse after learning.
enum Audit {
    TICK,
    ATTEMPT,
    LIVE_CELL,
    LIVE_EDGE,
    LINK,
    PRUNE,
    RIP,
    PEAK_IN,
    PEAK_OUT,
    MAX_PARALLEL,
    BRANCH_BOTH,
    LINK_OTHER,
    FIRED,
    FIRED_OLD,
    FIRED_MULTI,
    LONG_HOP,
    LONG_OLD,
    FORWARDED,
    MOTOR,
    MOTOR_OLD,
    MOTOR_LONG,
    MOTOR_MULTI,
    CORRECTED,
    DUAL_ADJUST,
    TURNED,
    SWAPPED,
    ALTERED,
    BOUNCE,
    PAID_PLAN,
    PROPAGATE,
    PAID_BOND,
    CREDIT,
    EMPTY_SEEN,
    TERMINATED,
    COMPLETE,
    LIFE_IN,
    LIFE_OUT,
    LIFE_PAIN,
    LIFE_EARNED,
    FACTS
};
static_assert(FACTS == 39);
struct Monitor {
    Trace trace;
    int s[FACTS]{}, mother[33]{}, topIn = 0, topOut = 0, current = 288000, yolk = 3840;
    int income = 0, cost = 0, pain = 0;
    void anatomy() {
        int inward[33]{}, outward[33]{};
        int multi = 0;
        for (int target = 1; target <= 32; target++) {
            int unit[33]{};
            for (auto &r : trace.wiring[target]) {
                if (int source = r[0]) {
                    if (!unit[source]) {
                        ++outward[source];
                        ++inward[target];
                    }
                    multi = std::max(multi, ++unit[source]);
                }
            }
        }
        topIn = *std::max_element(inward, inward + 33);
        topOut = *std::max_element(outward, outward + 33);
        s[PEAK_IN] = std::max(s[PEAK_IN], topIn);
        s[PEAK_OUT] = std::max(s[PEAK_OUT], topOut);
        s[MAX_PARALLEL] = std::max(s[MAX_PARALLEL], multi);
    }
    void step(const int *f, const Byte *state, const Byte *prior, int flags, int t) {
        const auto need = Trace::need;
        trace.step(f, state, flags);
        if (!f[TIME]) {
            need(prior && std::memcmp(prior, state, 2528) == 0, "private change after death");
            for (int i = 0; i < FIELDS; i++)
                need(f[i] == 0, "nonzero frame after death");
            return;
        }
        need(t + 1 == f[TIME] && current == f[CASH] && yolk == f[Y0], "chronology");
        int money = current;
        int cause = 0;
        auto debit = [&](int amount, int id) {
            need(amount >= 0 && (!cause || !amount), "debit after death");
            money -= amount;
            if (!cause && money <= 0)
                cause = id;
        };
        if (t >= 128)
            yolk = 0;
        debit(96 + 4 * traceAt(f[COUNT0]) + f[EDGES0], 1);
        need(money == f[THEN], "rent");
        int created = f[BABY];
        bool paid = created || (f[DIED] == 2 && !f[BINDCOST]);
        int subsidy = paid ? std::min(480, yolk) : 0;
        need(subsidy == f[EMBRYO] && f[CHARGE] == (paid ? 480 : 0) - subsidy, "cell charge");
        yolk -= subsidy;
        debit(f[CHARGE], 2);
        debit(f[BINDCOST], 2);
        for (int j = 0; j < f[READS]; j++)
            debit(8, 3);
        if (f[DRIVE])
            need(f[DRIVE] == (f[BET] ? 192 : 48), "locomotion cost");
        debit(f[DRIVE], 4);
        need(f[ACT] == (cause || f[NAP] ? 0 : f[BET] + 1), "actuation after death");
        if (!cause && !f[NAP])
            need(f[DRIVE] && (f[BET] >= 0 && f[BET] <= 5), "unbilled action");
        int bill = current - money;
        if (f[NET]) {
            need(f[ACT] > 1 && !cause, "idle proceeds");
            if (f[NET] > 0)
                money += f[NET];
            else
                debit(-f[NET], 5);
        }
        need(f[DIED] == cause && f[END] == money && f[Y1] == yolk, "death cause");
        int serialized;
        std::memcpy(&serialized, state, 4);
        need(serialized == money, "internal cash");
        cost += bill;
        income += std::max(0, f[NET]);
        pain += std::max(0, -f[NET]);
        current = money;
        ++s[TICK];
        s[ATTEMPT] += bool(f[ACT]);
        s[LIVE_CELL] += f[COUNT0];
        s[LIVE_EDGE] += f[EDGES0];
        if (int i = f[RECYCLE]) {
            mother[i] = 0;
            for (int j = 1; j <= 32; j++)
                if (mother[j] == i)
                    mother[j] = 0;
        }
        if (created)
            mother[created] = std::abs(f[MOTHER]);
        if (f[HOOK] || f[RECYCLE] || f[TRIMMED])
            anatomy();
        s[BRANCH_BOTH] += topIn > 1 && topOut > 1;
        if (f[HOOK]) {
            int a = f[ACTIVE], b = f[ORIGIN];
            s[LINK_OTHER] += mother[a] != b && mother[b] != a;
        }
        s[PAID_BOND] += f[BINDCOST];
        s[SWAPPED] += bool(f[ORIGIN] && f[DONOR] != f[ORIGIN]);
        s[ALTERED] += f[TAG] != f[TRUE_TAG];
        s[BOUNCE] += bool(f[CONTACT] && !f[SPINE]);
        s[PAID_PLAN] += f[READS];
        s[CREDIT] += bool(f[TRACEBACK]);
        s[EMPTY_SEEN] += f[OUT] == EMPTY;
        s[FORWARDED] += f[REWIRED] > 0;
        if (f[ACT]) {
            bool moved = f[REDIRECT], revised = f[BEFORE] != f[BET];
            bool chain = f[HEIGHT] >= 2, old = f[SPINE] && !f[HOOK];
            bool many = f[INBOUND] + bool(f[HOOK]) >= 2;
            s[FIRED_OLD] += old;
            s[FIRED_MULTI] += bool(f[SPINE]) && many;
            s[LONG_OLD] += old && chain;
            s[MOTOR] += moved;
            s[MOTOR_OLD] += old && moved;
            s[MOTOR_LONG] += chain && moved;
            s[MOTOR_MULTI] += many && moved;
            s[CORRECTED] += revised;
            s[DUAL_ADJUST] += revised && moved;
            s[TURNED] += f[SPINE] && f[BEFORE] != f[BET];
            s[PROPAGATE] += bool(f[SPREAD]);
        }
    }
    static int traceAt(int k) {
        Trace::need(k >= 1 && k <= 32, "cell count");
        return k;
    }
    void finish(int *out) {
        Trace::need(current == 288000 + income - cost - pain, "final check");
        s[LINK] = trace.additions;
        s[PRUNE] = trace.prunings;
        s[RIP] = trace.incident;
        s[FIRED] = trace.delivered;
        s[LONG_HOP] = trace.cascades;
        s[TERMINATED] = current <= 0;
        s[COMPLETE] = current > 0;
        s[LIFE_IN] = income;
        s[LIFE_OUT] = cost;
        s[LIFE_PAIN] = pain;
        s[LIFE_EARNED] = std::max(0, current - 288000);
        std::copy(s, s + FACTS, out);
    }
};
extern "C" int audit_lives(const int *frames, const Byte *states, const Change *ops, int groups, int seats,
                           int span, int *result) {
    int bad = 0;
    int n = groups * seats;
#pragma omp parallel for schedule(dynamic, 2) reduction(+ : bad)
    for (int row = 0; row < n; row++) {
        Change change = ops[row / seats];
        int seat = row % seats;
        int mask = (change.role < 0 || seat == change.role) ? change.cut : 0;
        int fixed = 0;
        constexpr int restrictions[] = {1, 256, 8, 2048};
        for (int i = 0; i < 4; i++) {
            if ((U(change.individual) >> (8 + 6 * i + seat)) & 1)
                fixed |= restrictions[i];
        }
        Monitor history;
        if (mask & NO_YOLK)
            history.yolk = 0;
        int t = 0;
        try {
            const Byte *prior = nullptr;
            for (; t < span; t++) {
                size_t p = size_t(t) * n + row;
                auto state = states + p * 2528;
                history.step(frames + p * FIELDS, state, prior, fixed | (t >= change.when ? mask : 0), t);
                prior = state;
            }
            history.finish(result + row * FACTS);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "ledger discrepancy row=%d t=%d %s\n", row, t, e.what());
            ++bad;
        }
    }
    return bad;
}
} // namespace mg5::graph
