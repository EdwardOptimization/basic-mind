#pragma once
#include "wire.h"
// D154. A fork and merge in each inner lock, two surface-aliased corridor legs.
// The physical exit permutation changes with each new law and recurs on return.
struct Vault {
    static constexpr int WIDTH = 56;
    int node, outing, cues, phase, segment, opened, left, calm;
    FN void open(const Job &j, U k, int lap) {
        int mode = j.mode & 255;
        outing = lap;
        opened = left = segment = 0;
        calm = mode == 5 || (mode == 3 && lap >= 48);
        int n = mode == 1 ? 6 : 2;
        for (int v = 1; v <= n; v++)
            segment += lap >= 20 * v + int(rand8(k, v, 71) % 3);
        phase = mode == 2 ? segment : (segment & 1);
        cues = int(rand8(k, lap, 84) & 127);
        node = calm ? 48 : cues & 1;
    }
    FN int flag() const { return cues + (segment << 7) + (opened << 10) + (calm << 15) + (left << 16); }
    FN int skin(U k) const {
        return node < 0 ? -1
                        : int(B((k | 1u) * (node >= 45 && node <= 47 ? node - 3 : node) + (k >> 17)));
    }
    FN void hall(U k, int passage, int count) {
        left = count;
        int layer = 2 + (passage ^ (cues >> 6));
        node = left ? 42 + 3 * passage + int(rand8(k, 32 * outing + left, 151 + passage) % 3)
                    : 8 * layer + ((cues >> layer) & 1);
    }
    FN void finish(U k, int layer) {
        if (layer == 1)
            node = 40 + ((cues >> 5) & 1);
        else if (layer == 4)
            node = -1;
        else if (layer == 2 + (cues >> 6))
            hall(k, 1, 10 + int(rand8(k, outing, 161) % 4));
        else {
            int target = layer == 0 ? 1 : 4;
            node = 8 * target + ((cues >> target) & 1);
        }
    }
    FN void act(const Job &, U k, int action, Frame &f) {
        if (!action) {
            f.h = STALL;
            return;
        }
        if (calm) {
            f.lot = 1;
            f.claim = 144 * CAL;
            node = -1;
            return;
        }
        if (node >= 42) {
            int passage = node >= 45;
            if (left == 5 && action == 1 + int(rand8(k, node, 99) % 5)) {
                f.lot = 11 + passage;
                f.claim = (phase == 1 ? 16 : 24) * CAL;
            } else
                f.h = ADVANCE;
            hall(k, passage, left - 1);
            return;
        }
        if (node >= 40) {
            f.h = ADVANCE;
            hall(k, 0, 10 + int(rand8(k, outing, 160) % 4));
            return;
        }
        int l = node >> 3, pos = node & 7, bit = (cues >> l) & 1;
        if (pos == 5) {
            node = l * 8 + bit;
            f.h = REBOUND;
            return;
        }
        if (pos == 2 || pos == 3 || pos == 6) {
            node = 8 * l + (pos == 2 ? (((U(action) ^ rand8(k, l, 170)) & 1u) ? 3 : 6) : 4);
            f.h = ADVANCE;
            return;
        }
        U p = rand8(k, l, pos == 4 ? 167 : 166);
        int code = action - 1;
#pragma unroll
        for (int i = 4; i >= 1; --i) {
            int other = int(p % (i + 1));
            p /= i + 1;
            code = code == other ? i : code == i ? other : code;
        }
        int stride = 1 + int(rand8(k, l, 168 + (pos == 4)) % 4);
        code = (code + phase * stride) % 5;
        if (code == 4) {
            f.y = -12 * (2 + int(rand8(k, 0, 72) % 3)) * CAL;
            f.h = HARM;
            node = 8 * l + bit;
            return;
        }
        if (pos < 2) {
            int offset = (code + 4 - 2 * bit) & 3;
            if (offset == 3) {
                f.h = BUMP;
                return;
            }
            if (offset == 1) {
                node = l * 8 + 5;
                f.h = ADVANCE;
                return;
            }
            if (!offset) {
                node = 8 * l + (l == 0               ? ((rand8(k, outing, 171) & 1) ? 6 : 3)
                                : (l == 1 || l == 4) ? 4
                                                     : 2);
                f.h = ADVANCE;
                return;
            }
            f.lot = 2 * l + 2;
            f.claim = (phase == 1 ? 8 : 12) * CAL;
        } else {
            int gate = bit ^ ((l == 4) ? ((cues >> 5) & 1) : 0);
            if (code != 2 * gate) {
                f.h = BUMP;
                return;
            }
            if (l == 4 && (opened & 5) != 5) {
                f.h = ADVANCE;
                node = -1;
                return;
            }
            opened |= 1 << l;
            f.lot = 1 + l * 2;
            f.claim = (phase == 1 ? 2 : 3) * (l == 4 ? 160 : 36 * (l + 1)) * CAL;
        }
        finish(k, l);
    }
};
