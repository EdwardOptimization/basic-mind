// Pure read-only checker of the contact observer's verified frames and private state snapshots.
// Requires wire.h only. It does not call the controller, inspect a map or read any score.
#include "wire.h"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdint>
static int rounded(int x, int base) {
    int mag = std::abs(x);
    int quotient = mag / base;
    if (2 * (mag % base) >= base)
        ++quotient;
    return x < 0 ? -quotient : quotient;
}
static int clamp(int v, int lo, int hi) { return std::min(std::max(v, lo), hi); }
extern "C" int check(const DNA *d, const Frame *events, const Pool *pools, int size, int64_t *count) {
    const auto *g = d->d;
    const int rate = clamp(11 + g[109] / 5, 1, 16);
    int16_t q[20][5][6]{};
    int tries[20][5]{};
    int old = -1, last = 0, act = 0, net = 0;
    auto update = [&](int i, int ctx, int a, int delta, int v) {
        auto &w = q[i][ctx][a];
        int scaled = clamp(rounded(8 * delta + clamp(44 + int(g[107]), 0, 63) * v, 64), -32767, 32767);
        int inc = rounded((scaled - int(w)) * rate, 16);
        if (w != scaled && !inc)
            inc = w < scaled ? 1 : -1;
        w += inc;
        return scaled;
    };
    for (int s = 0; s < size; s++) {
        const auto &f = events[s];
        const auto &b = pools[s];
        if (!f.t)
            continue;
        if (f.pre + f.y - f.post != f.cost || f.pre != (s ? pools[s - 1].cash : START))
            return 1;
        if (f.cost != f.base + f.build + f.wire + f.move)
            return 2;
        if (f.removed) {
            if (old == f.removed - 1)
                return 3;
            std::memset(q[f.removed - 1], 0, sizeof q[0]);
            std::memset(tries[f.removed - 1], 0, sizeof tries[0]);
        }
        if (!f.a) {
            if (f.died) {
                ++count[8];
                break;
            }
            if (old >= 0)
                return 4;
            continue;
        }
        const int work = f.work - 1, ctx = f.ctx, a = f.a - 1;
        ++count[0];
        count[1] += ctx != 0;
        if (!b.c[work].motor || !((b.alive >> work) & 1))
            return 5;
        int value = 0;
        for (int k = 0; k < 4; k++)
            if ((f.mask >> k) & 1) {
                int born = f.origin[k] - 1;
                if (born < 0 || born >= s || !events[born].x)
                    return 6;
                int payload = events[born].x - 1;
                int bit = 0;
                for (int t = 0; t < 8; t++)
                    bit ^= (payload >> t) & ((uint8_t(g[112 + k]) >> t) & 1);
                if (bit + 1 != f.signals[k])
                    return 7;
                value += bit * (1 + (uint8_t(g[116 + k]) & 1));
            }
        if ((f.mask ? 1 + value % 4 : 0) != ctx)
            return 8;
        int paid = 0, goal = 0;
        int v = 0;
        if (old >= 0) {
            v = *std::max_element(q[work][ctx] + 1, q[work][ctx] + 6);
            goal = update(old, last, act, net, v);
            paid = 1;
            ++count[2];
            count[3] += v != 0;
            count[4] += v > 0;
            old = -1;
        }
        if (f.nextval != (clamp(44 + int(g[107]), 0, 63) ? v : 0))
            return 9;
        int best = -2000000, choice = -1;
        for (int a0 = 0; a0 < 6; a0++) {
            int v0 = q[work][ctx][a0];
            if (!(tries[work][ctx] & (1 << a0)))
                v0 += 8 * clamp(int(g[106]), 0, 48);
            v0 = 32 * v0 + int((uint32_t(f.coin) >> (5 * a0)) & 31);
            if (v0 > best) {
                choice = a0;
                best = v0;
            }
        }
        if (choice != a)
            return 10;
        if (f.died) {
            ++count[8];
            break;
        }
        tries[work][ctx] |= 1 << a;
        if (f.h == EMPTY)
            ++count[5];
        else if (f.home) {
            paid |= 2;
            goal = update(work, ctx, a, f.post - f.pre, 0);
            ++count[6];
        } else {
            old = work;
            last = ctx;
            act = a;
            net = f.post - f.pre;
        }
        if (f.paidtd != paid || f.goal != goal || bool(b.pending) != (old >= 0))
            return 11;
        for (int j = 0; j < CAP; j++) {
            if (std::memcmp(q[j], b.c[j].q, sizeof q[0]))
                return 12;
            for (int u = 0; u < 5; u++)
                if (tries[j][u] != b.c[j].tries[u])
                    return 13;
        }
        ++count[7];
    }
    return 0;
}
