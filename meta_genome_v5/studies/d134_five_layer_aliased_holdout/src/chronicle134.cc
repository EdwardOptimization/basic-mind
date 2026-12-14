// Archive reader. From event receipts and adjacent byte images alone derive one row per outing.
// Uses neither a map nor a policy and never advances a world.
#include "format.h"
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
namespace mg5::readback {
enum PerTrip {
    LIVE,
    END_LIVE,
    ACTION,
    IDLE,
    GRAIN,
    WOUND,
    CELL,
    EDGE,
    SPLIT,
    NEW_EDGE,
    RETIRE,
    PRUNE,
    DISAPPEAR,
    ASSEMBLY,
    RESERVE,
    RENTAL,
    MOVE,
    PLAN,
    REVISE,
    INJURED,
    MEALS_TAKEN,
    CONTACTED,
    DRY,
    RUSH,
    SIGNALS,
    HOP,
    CHANGE,
    REALLY,
    CREDIT,
    PRESENT,
    MODE_CHANGE,
    TRY,
    HIT_ONE,
    OLD_RX,
    FIRST_EDGE_USED,
    INVEST,
    MANY,
    SWITCHED,
    TWIN,
    CAN_TRY,
    GOT_LAST,
    EXCLUDED,
    FINAL_RICH,
    RICHES,
    DEPTH5,
    STOPPED,
    NUM
};
void must(bool ok) {
    if (!ok)
        throw std::runtime_error("archive coherence");
}
int unaligned(const Byte *x) {
    int v;
    std::memcpy(&v, x, 4);
    return v;
}
extern "C" int history(const Frame *receipt, const Byte *states, int rows, int length, int *out,
                       int fields) {
    if (rows <= 0 || length % 32 || length <= 0 || fields != NUM)
        return -1;
    int errors = 0;
#pragma omp parallel for schedule(dynamic, 3) reduction(+ : errors)
    for (int i = 0; i < rows; i++) {
        int t = 0;
        try {
            int cells = 1, edges = 0, money = 288000, last = 1;
            for (int trip = 0; trip < length / 32; trip++) {
                int *c = out + (i * (length / 32) + trip) * NUM;
                std::fill_n(c, NUM, 0);
                bool opening = true, atDoor = true, atEnd = true;
                for (int local = 0; local < 32; ++local, t++) {
                    size_t r = size_t(t) * rows + i;
                    auto f = receipt[r].a;
                    auto b = states + 2528 * r;
                    if (money <= 0) {
                        must(!f[TIME] && r >= size_t(rows) && !memcmp(b, b - 2528 * rows, 2528));
                        continue;
                    }
                    must(f[CASH] == money && f[COUNT0] == cells && f[EDGES0] == edges && t + 1 == f[TIME]);
                    int rent = edges + 4 * cells;
                    int build =
                        480 * bool(f[BABY] || (f[DIED] == 2 && !f[BINDCOST])) + 60 * bool(f[GROW] > 0);
                    int motor = f[DRIVE];
                    int queries = __builtin_popcount(unsigned(f[READSET]));
                    int food = std::max(f[NET], 0), harm = std::max(0, -f[NET]);
                    money += food - harm - rent - motor - build + f[EMBRYO] - 96 - queries * 8;
                    cells += bool(f[BABY]) - bool(f[RECYCLE]);
                    edges += bool(f[HOOK]) - __builtin_popcount(unsigned(f[SNIP])) - f[DROPPED];
                    must(money == f[END] && b[16] == cells && unaligned(b + 24) == edges &&
                         unaligned(b) == money);
                    must(bool(f[DIED]) == (money <= 0));
                    if (f[ACT])
                        last = f[ACTIVE];
                    must(last == b[17]);
                    ++c[LIVE];
                    c[ACTION] += bool(f[ACT]);
                    c[IDLE] += f[ACT] == 1;
                    c[GRAIN] += food;
                    c[WOUND] += harm;
                    c[CELL] += f[COUNT0];
                    c[EDGE] += f[EDGES0];
                    c[SPLIT] += bool(f[BABY]);
                    c[NEW_EDGE] += bool(f[HOOK]);
                    c[RETIRE] += bool(f[RECYCLE]);
                    c[PRUNE] += f[TRIMMED];
                    c[DISAPPEAR] += f[DROPPED];
                    c[ASSEMBLY] += build - f[EMBRYO];
                    c[RESERVE] += f[EMBRYO];
                    c[RENTAL] += rent;
                    c[MOVE] += motor;
                    c[PLAN] += 8 * queries;
                    c[REVISE] += f[ACT] && f[BEFORE] != f[ACT] - 1;
                    c[INJURED] += bool(harm);
                    c[MEALS_TAKEN] += bool(food);
                    c[CONTACTED] += bool(f[LOT]);
                    c[DRY] += f[NATIVE] == EMPTY;
                    c[RUSH] += food && f[TIES] > 1;
                    c[SIGNALS] += bool(f[SPINE]);
                    c[HOP] += f[HEIGHT] > 1;
                    c[CHANGE] += f[REDIRECT];
                    c[REALLY] += f[ACT] && f[FIRSTPICK] != f[ACT] - 1;
                    c[CREDIT] += bool(f[TRACEBACK]);
                    c[PRESENT] += bool(f[CONTACT]);
                    c[MODE_CHANGE] += f[TRUE_TAG] != f[TAG];
                    if (atDoor && f[STARTNODE] == 5 && f[ACT]) {
                        c[TRY] = 1;
                        c[HIT_ONE] = f[LOT] == 1;
                        c[OLD_RX] = f[SPINE] && !f[HOOK];
                        c[FIRST_EDGE_USED] = f[SPINE] > 0;
                        atDoor = false;
                    }
                    if (opening && f[ACT]) {
                        c[INVEST] = f[STOPNODE] == 5;
                        opening = false;
                    }
                    c[MANY] += f[HEIGHT] >= 3;
                    c[SWITCHED] += f[ACT] && f[HEIGHT] > 1 && f[REDIRECT];
                    c[TWIN] |= (f[FLAG1] & 640) == 640;
                    if (atEnd && f[STARTNODE] == 29 && f[ACT]) {
                        c[CAN_TRY] = (f[FLAG0] & 640) == 640;
                        c[DEPTH5] = 1;
                        atEnd = false;
                    }
                    c[GOT_LAST] += f[LOT] == 9;
                    c[EXCLUDED] += f[NATIVE] == SETTLE;
                    c[FINAL_RICH] += f[LOT] == 9 ? food : 0;
                    c[RICHES] += f[LOT] % 2;
                    c[STOPPED] = f[DIED];
                }
                c[END_LIVE] = money > 0;
            }
        } catch (...) {
            if (errors < 1)
                std::fprintf(stderr, "readback failure i=%d t=%d\n", i, t);
            ++errors;
        }
    }
    return errors;
}
} // namespace mg5::readback
