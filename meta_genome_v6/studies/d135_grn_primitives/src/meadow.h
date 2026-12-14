#pragma once
#include "util.h"
namespace mg6 {
// Each occupied stage has its own cue and collecting lock. No latch conjunction,
// dependencies on an earlier stage or information about the future is present.
struct Meadow {
    static constexpr int WIDTH = 40;
    int node, depth, phase, bits, longroom, remaining;
    U episode;
    M6 void open(const World &w, U key, int bout) {
        depth = (w.mode == 0 || (w.mode == 3 && bout >= 24)) ? 0 : (w.mode == 1 ? 2 : 3);
        phase = depth && w.phases ? int(((bout + w.offset) / w.phases) % w.weather) : 0;
        bits = depth ? int(noise(key, bout, 3) & 7u) : 0;
        longroom = depth == 3 ? 1 + int(w.texture & 1u) : -1;
        remaining = 0;
        episode = noise(key, bout, 4);
        node = bits & 1;
    }
    M6 int flag() const { return bits + 8 * phase + 32 * depth + 128 * (longroom + 1) + 1024 * remaining; }
    M6 int skin(U key) const { return Byte((key | 1u) * U(node) + (key >> 17)); }
    M6 void tunnel(int level, int n) {
        remaining = n;
        node = 8 * level + (n ? 4 + int(noise(episode, n, 15) & 3) : 3);
    }
    M6 void act(const World &w, U key, int a, int *f) {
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
        int stage = node / 8, site = node % 8, bit = (bits >> stage) & 1;
        if (site >= 4) {
            // Optional independent food on the way. Every nonzero choice
            // consumes a real step. No branch can shorten the corridor.
            int side = 1 + int(noise(key, site, 13) % 5);
            if ((remaining == 4 || remaining == 10) && a == side) {
                f[LOT] = remaining == 4 ? 7 : 8;
                f[CLAIM] = (phase ? 16 : 24) * CAL;
            } else
                f[NATIVE] = SHIFT;
            tunnel(stage, remaining - 1);
            return;
        }
        if (site == 2) {
            node++;
            f[NATIVE] = SHIFT;
            return;
        }
        U roll = noise(key, stage, site == 3 ? 8 : 5);
        int way = ((a - 1) * (1 + int((roll >> 12) % 4)) + int(roll % 5)) % 5;
        if (way == 4) {
            f[NATIVE] = HARM;
            f[NET] = -CAL * (w.danger == 0 ? 18 : w.danger == 3 ? 60 : 36);
            node = 8 * stage + bit;
        } else if (site < 2) {
            int path = (way + 4 - phase) % 4;
            if (path == 2) {
                f[LOT] = 2 + 2 * stage;
                f[CLAIM] = (phase ? 8 : 12) * CAL;
                node = -1;
            } else if (path == 3)
                f[NATIVE] = STALL;
            else {
                f[NATIVE] = SHIFT;
                if (stage == longroom)
                    tunnel(stage, int(w.rooms));
                else
                    node = 8 * stage + 3 - int((w.texture >= 2) || ((episode >> stage) & 1));
            }
        } else if (way != ((2 * bit + phase) & 3))
            f[NATIVE] = STALL;
        else {
            f[LOT] = 1 + 2 * stage;
            f[CLAIM] = (phase ? 72 : 108) * CAL * (stage + 1) * (stage == longroom ? 3 : 1);
            node = stage + 1 == depth ? -1 : 8 * (stage + 1) + ((bits >> (stage + 1)) & 1);
        }
    }
};
} // namespace mg6
