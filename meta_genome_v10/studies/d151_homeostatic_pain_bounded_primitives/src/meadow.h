#pragma once
#include "wire.h"
// Three banks of four entry rooms share the same eight-bit sensory channel.
// The route digit at each bank and the wallpaper stream are independent of both clue bits.
struct Meadow {
    static constexpr int WIDTH = 48;
    int node, phase, day, cues, left, retry, kind;
    FN void open(const Job &j, U k, int lap) {
        day = lap;
        kind = j.mode;
        phase = !kind ? 0 : lap / (kind == 3 ? 16 : 24);
        cues = rand8(k, lap, 32) & 3;
        node = rand8(k, lap, 10) & 3;
        left = retry = 0;
    }
    FN int flag() const { return cues + (phase << 2) + (left << 4) + (retry << 10); }
    FN int skin(U k) const { return node < 0 ? -1 : int(B(node * (k | 1u) + (k >> 17))); }
    FN void road(U k, int n) {
        left = n;
        node =
            n ? 17 + int(rand8(k, day * 64 + n, 20) % (8u + rand8(k, 0, 66) % 13u)) : 37 + (cues >> 1);
    }
    FN void act(const Job &, U k, int a, Frame &f) {
        if (!a) {
            f.h = STALL;
            return;
        }
        if (node < 12) {
            int level = node >> 2;
            U p = rand8(k, phase * 16 + node, 7);
            int d = ((a - 1) * (1 + int(p >> 16 & 3)) + int(p % 5)) % 5;
            if (d < 2) {
                if (!d) {
                    f.lot = 3 + level;
                    f.claim = (36 + 12 * level) * CAL;
                } else
                    f.h = ADVANCE;
                node =
                    level < 2 ? (level + 1) * 4 + int(rand8(k, day, 11 + level) & 3) : 15 + (cues & 1);
            } else if (d == 2) {
                f.h = ADVANCE;
                node = 12 + level;
            } else if (d == 3) {
                f.h = BUMP;
            } else if (!level) {
                f.lot = 2;
                f.claim = 16 * CAL;
                node = -1;
            } else {
                f.h = HARM;
                f.y = -10 * CAL;
                node = rand8(k, day, 10) & 3;
            }
            return;
        }
        if (node < 15) {
            f.h = REBOUND;
            int depth = node - 12;
            node = 4 * depth + int(rand8(k, day, 10 + depth) & 3);
            return;
        }
        if (node < 17) {
            f.h = ADVANCE;
            road(k, kind <= 1 ? 2 : 20 + int(rand8(k, day, 81) % 16));
            return;
        }
        if (node < 37) {
            f.h = ADVANCE;
            road(k, left - 1);
            return;
        }
        if (node < 39) {
            f.h = ADVANCE;
            node = 39;
            return;
        }
        int x = cues & 1, y = cues >> 1;
        int answer = !kind ? 0 : kind == 1 ? y : kind == 4 ? (x & y) : x ^ y;
        U h = rand8(k, phase, 29);
        int dir = a - 1;
#pragma unroll
        for (int i = 4; i > 0; --i) {
            int j = h % (i + 1);
            h /= i + 1;
            dir = dir == j ? i : dir == i ? j : dir;
        }
        if (dir == answer) {
            f.lot = 1;
            f.claim = (kind <= 1 ? 216 : phase == 1 ? 336 : 456) * CAL;
            node = -1;
            return;
        }
        if (dir == 2) {
            f.h = HARM;
            f.y = -18 * CAL;
        } else
            f.h = REBOUND;
        retry = 1;
        road(k, kind <= 1 ? 1 : 6);
    }
};
