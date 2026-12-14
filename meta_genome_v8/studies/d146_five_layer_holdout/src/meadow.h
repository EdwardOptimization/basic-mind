#pragma once
#include "wire.h"
// Only an 8-bit surface enters the policy. The rekeyed physical doors are local permutations.
struct Meadow {
    static constexpr int WIDTH = 40;
    int node, phase, day, cues, left, retry, kind;
    FN void open(const Job &j, U k, int lap) {
        day = lap;
        kind = j.mode;
        phase = kind == 0 ? 0 : lap / (kind == 3 ? 16 : 24);
        cues = rand8(k, lap, 32) & 3;
        node = kind ? 0 : 12;
        left = retry = 0;
    }
    FN int flag() const { return cues + (phase << 2) + (left << 4) + (retry << 10); }
    FN int skin(U k) const { return node < 0 ? -1 : int(B(node * (k | 1u) + (k >> 17))); }
    FN void road(U k, int n) {
        left = n;
        node = left ? 4 + int(rand8(k, day * 64 + left, 20) % 3) : 7 + (cues >> 1);
    }
    FN void act(const Job &, U k, int a, Frame &f) {
        if (a == 0) {
            f.h = STALL;
            return;
        }
        if (!kind) {
            f.lot = 1;
            f.claim = 112 * CAL;
            node = -1;
            return;
        }
        if (node == 10) {
            node = 0;
            f.h = REBOUND;
            return;
        }
        if (node == 0) {
            U p = rand8(k, phase, 7);
            int d = ((a - 1) * (1 + int(p >> 16 & 3)) + int(p % 5)) % 5;
            if (d < 2) {
                f.h = ADVANCE;
                node = 2 + (cues & 1);
            } else if (d == 2) {
                f.h = ADVANCE;
                node = 10;
            } else if (d == 3) {
                f.lot = 2;
                f.claim = 16 * CAL;
                node = -1;
            } else
                f.h = BUMP;
            return;
        }
        if (node < 4) {
            f.h = ADVANCE;
            road(k, kind == 1 ? 2 : 12 + int(rand8(k, day, 81) % 13));
            return;
        }
        if (node <= 6) {
            if (!retry && left == 4 && a == 1 + int(rand8(k, node, 44) % 5)) {
                f.lot = 3;
                f.claim = 24 * CAL;
            } else
                f.h = ADVANCE;
            road(k, left - 1);
            return;
        }
        if (node < 9) {
            f.h = ADVANCE;
            node = 9;
            return;
        }
        int x = cues & 1, y = cues >> 1;
        int answer = kind == 1 ? y : kind == 4 ? (x & y) : x ^ y;
        U h = rand8(k, phase, 29);
        int dir = a - 1;
#pragma unroll
        for (int i = 4; i > 0; --i) {
            int j = h % (i + 1);
            h /= i + 1;
            dir = dir == j ? i : dir == i ? j : dir;
        }
        int want = answer;
        if (dir == want) {
            f.lot = 1;
            f.claim = (kind == 1 ? 216 : (phase == 1 ? 336 : 456)) * CAL;
            node = -1;
            return;
        }
        if (dir == 2) {
            f.h = HARM;
            f.y = -18 * CAL;
        } else
            f.h = REBOUND;
        retry = 1;
        road(k, kind == 1 ? 1 : 6);
    }
};
