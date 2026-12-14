#pragma once
#include "wire.h"
// Post-freeze D142. The order of the two interior mechanisms varies across outings
// independently of b and c. Observations are low 8 bits of a bijective affine skin.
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
            segment += lap >= 20 * v + int(rand7(k, v, 71) % 3);
        phase = mode == 2 ? segment : (segment & 1);
        cues = int(rand7(k, lap, 84) & 127);
        node = calm ? 48 : cues & 1;
    }
    FN int flag() const { return cues + (segment << 7) + (opened << 10) + (calm << 15) + (left << 16); }
    FN int skin(U k) const { return node < 0 ? -1 : int(B((k | 1u) * node + (k >> 17))); }
    FN void hall(U k, int passage, int count) {
        left = count;
        int layer = 2 + (passage ^ (cues >> 6));
        node = left ? 42 + 3 * passage + int(rand7(k, 32 * outing + left, 51 + passage) % 3)
                    : 8 * layer + ((cues >> layer) & 1);
    }
    FN void finish(U k, int layer) {
        if (layer == 1)
            node = 40 + ((cues >> 5) & 1);
        else if (layer == 4)
            node = -1;
        else if (layer == 2 + (cues >> 6))
            hall(k, 1, 10 + int(rand7(k, outing, 61) % 3));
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
            if (left == 5 && action == 1 + int(rand7(k, node, 99) % 5)) {
                f.lot = 11 + passage;
                f.claim = (phase == 1 ? 16 : 24) * CAL;
            } else
                f.h = ADVANCE;
            hall(k, passage, left - 1);
            return;
        }
        if (node >= 40) {
            f.h = ADVANCE;
            hall(k, 0, 10 + int(rand7(k, outing, 60) % 3));
            return;
        }
        int l = node >> 3, pos = node & 7, bit = (cues >> l) & 1;
        if (pos == 5) {
            node = l * 8 + bit;
            f.h = REBOUND;
            return;
        }
        if (pos == 2 || pos == 3) {
            node++;
            f.h = ADVANCE;
            return;
        }
        U p = rand7(k, l, pos == 4 ? 63 : 62);
        int code = ((action - 1) * (1 + int((p >> 12) & 3)) + int(p % 5)) % 5;
        if (code == 4) {
            f.y = -12 * (2 + int(rand7(k, 0, 72) % 3)) * CAL;
            f.h = HARM;
            node = 8 * l + bit;
            return;
        }
        if (pos < 2) {
            int offset = (code + 8 - phase - 2 * bit) & 3;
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
                node = 8 * l + ((l & 1) ? 2 : (l == 2 ? 3 : 4));
                f.h = ADVANCE;
                return;
            }
            f.lot = 2 * l + 2;
            f.claim = (phase == 1 ? 8 : 12) * CAL;
        } else {
            int gate = bit ^ ((l == 4) ? ((cues >> 5) & 1) : 0);
            if (code != ((phase + gate * 2) & 3)) {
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
