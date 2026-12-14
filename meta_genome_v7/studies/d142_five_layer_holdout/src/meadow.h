#pragma once
#include "wire.h"
struct Meadow {
    static constexpr int WIDTH = 32;
    int node, bits, phase, left, depth, delay;
    FN void open(const Job &w, U key, int t) {
        depth = w.mode == 0 ? 0 : w.mode == 1 ? 2 : 3;
        if (w.mode == 4 && t >= 6)
            depth = 0;
        bits = rand7(key, t, 9) & 7;
        phase = depth ? ((t + int(key % 2)) / 4) % (w.mode == 3 ? 3 : 2) : 0;
        node = bits & 1;
        delay = depth == 3 ? 1 + int(key & 1) : -1;
        left = 0;
    }
    FN int flag() const { return bits + (phase << 3) + (left << 6); }
    FN int skin(U k) const { return node < 0 ? -1 : int(B((k | 1u) * node + (k >> 17))); }
    FN void act(const Job &w, U k, int a, Frame &f) {
        if (!a) {
            f.h = STALL;
            return;
        }
        if (!depth) {
            f.lot = 1;
            f.claim = 96 * CAL;
            node = -1;
            return;
        }
        int l = node / 10, r = node % 10, c = (bits >> l) & 1;
        if (r == 4) {
            f.h = REBOUND;
            node = 10 * l + c;
            return;
        }
        if (r == 2) {
            node++;
            f.h = ADVANCE;
            return;
        }
        if (r >= 5) {
            if (left == 5 && a == int(rand7(k, r, 45) % 5) + 1) {
                f.lot = 9;
                f.claim = 24 * CAL;
            } else
                f.h = ADVANCE;
            left--;
            node = l * 10 + (left ? 5 + rand7(k, left, 48) % 4 : 3);
            return;
        }
        U h = rand7(k, l, r == 3 ? 8 : 5);
        int direction = ((a - 1) * (1 + int((h >> 8) & 3)) + int(h % 5)) % 5;
        if (direction == 4) {
            f.y = -(24 + 12 * int(k % 3)) * CAL;
            f.h = HARM;
            node = l * 10 + c;
            return;
        }
        int target = (phase + 2 * c) & 3;
        if (r < 2) {
            int path = (direction + 4 - phase) & 3;
            if (path == 3) {
                f.h = BUMP;
                return;
            }
            if (path == 2) {
                f.lot = l * 2 + 2;
                f.claim = (phase ? 9 : 16) * CAL;
                node = -1;
                return;
            }
            f.h = ADVANCE;
            if (path == 1) {
                node = l * 10 + 4;
                return;
            }
            if (l == delay) {
                left = 12 + int((k >> 9) % 13);
                node = 10 * l + 5 + int(rand7(k, left, 48) % 4);
            } else
                node = 10 * l + 2;
        } else if (direction != target)
            f.h = BUMP;
        else {
            f.lot = l * 2 + 1;
            f.claim = (phase == 1 ? 68 : 104) * (l == delay ? 4 : l + 1) * CAL;
            node = l + 1 == depth ? -1 : (l + 1) * 10 + ((bits >> (l + 1)) & 1);
        }
        (void)w;
    }
};
