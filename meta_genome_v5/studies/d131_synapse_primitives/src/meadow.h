#pragma once
#include "util.h"
namespace mg5 {
// Entry cue 0/1, a possible neutral corridor (2), then one aliased lock (3).
// A successful poor choice returns directly home. No cross-layer state.
struct Meadow {
    static constexpr int WIDTH = 20;
    int node, depth, phase, bits, bridges;
    M5 void open(const World &w, U key, int bout) {
        depth = (w.mode == 0 || (w.mode == 3 && bout >= 32)) ? 0 : (w.mode == 1 ? 2 : 3);
        phase = depth && w.phases ? int(((bout + w.offset) / w.phases) % w.weather) : 0;
        bits = depth ? int(noise(key, bout, 3) & 7u) : 0;
        bridges =
            depth ? int((w.texture ? noise(key, w.rooms == 1 ? bout + 100 : w.rooms, 4) : 0) & 7u) : 0;
        node = bits & 1;
    }
    M5 int flag() const { return bits + 8 * phase + 32 * depth + 128 * bridges; }
    M5 int skin(U key) const { return Byte((key | 1u) * U(node) + (key >> 17)); }
    M5 void act(const World &w, U key, int a, int *f) {
        if (!a) {
            f[NATIVE] = STALL;
            return;
        }
        if (!depth) {
            f[LOT] = 1;
            f[CLAIM] = 144 * CAL;
            node = -1;
            return;
        }
        int level = node / 4, side = node % 4, cue = (bits >> level) & 1;
        if (side == 2) {
            node++;
            f[NATIVE] = SHIFT;
            return;
        }
        U roll = noise(key, level, side == 3 ? 8 : 5);
        int way = ((a - 1) * (1 + int((roll >> 12) % 4)) + int(roll % 5)) % 5;
        if (way == 4) {
            f[NATIVE] = HARM;
            f[NET] = -CAL * (w.danger == 0 ? 18 : (w.danger == 3 ? 60 : 36));
            node = 4 * level + cue;
            return;
        }
        if (side <= 1) {
            int path = (way + 4 - phase) % 4;
            if (path == 2) {
                f[LOT] = 2 + 2 * level;
                f[CLAIM] = (phase ? 8 : 12) * CAL;
                node = -1;
            } else if (path == 3) {
                f[NATIVE] = STALL;
            } else {
                int corridor = ((bridges >> level) & 1) && (w.rooms != 3 || path);
                node = 4 * level + 3 - corridor;
                f[NATIVE] = SHIFT;
            }
        } else {
            if (way != ((cue * 2 + phase) & 3)) {
                f[NATIVE] = STALL;
                return;
            }
            f[LOT] = 1 + 2 * level;
            f[CLAIM] = CAL * (phase ? 72 : 108) * (level + 1);
            node = level + 1 == depth ? -1 : 4 * (level + 1) + ((bits >> (level + 1)) & 1);
        }
    }
};
} // namespace mg5
