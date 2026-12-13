#pragma once
#include "util.h"
namespace mg4 {
// Hidden mechanics. The only arguments of choose() remain the current touch, the actor's
// own tie coin, its tissue, its DNA and the fixed intervention mask.
struct Relay {
    static constexpr int WIDTH = 24;
    int node = 0, port = 0, phase = 0, latches = 0, simple = 0;
    M4 void open(const World &w, U key, int bout) {
        simple = (w.mode == 5u || (w.mode == 4u && bout >= 64)) ? 1 : 0;
        latches = 0;
        int crossed = 0;
        for (int j = 1; j <= int(w.phases); j++) {
            int cut = 32 * j + ((w.weather >> (2 * (j - 1))) & 3u);
            crossed += bout >= cut;
        }
        phase = simple ? 0 : (w.mode == 2u ? crossed : (crossed & 1));
        port = node = simple ? 0 : int(noise(key, bout, 3) % 3u);
    }
    M4 int flag() const { return port + 4 * phase + 16 * latches + 128 * simple; }
    M4 int skin(U key) const { return Byte((key | 1u) * U(node) + (key >> 17)); }
    M4 void act(const World &w, U key, int action, int *f) {
        if (!action) {
            f[NATIVE] = STALL;
            return;
        }
        if (simple) {
            f[LOT] = 1;
            f[CLAIM] = 144 * CAL;
            node = -1;
            return;
        }
        int stage = node / 8, place = node % 8;
        if (place < 3) {
            U r = noise(key, node, 5);
            int bias = 0;
            if (stage == 2)
                bias = 3 - (latches & 3);
            if (stage == 3 && latches != 7)
                bias = 1 + ((latches ^ (latches >> 1)) & 3);
            int lane = ((action - 1) * (1 + int((r >> 12) % 4)) + int(r % 5) + bias) % 5;
            node = 8 * stage + 3 + lane;
            f[NATIVE] = SHIFT;
            return;
        }
        int lane = place - 3;
        int class_id = (lane + int(noise(key, stage, 7) % 5u)) % 5;
        int turn = (action - 1 + int(noise(key, node, 8) % 5u)) % 5;
        if (class_id == 4 || (turn == 4 && w.danger >= 2)) {
            f[NATIVE] = HARM;
            f[NET] = -CAL * (w.danger == 0 ? 24 : (w.danger == 3 ? 72 : 48));
            node = 8 * stage + port;
            return;
        }
        if (turn) {
            f[NATIVE] = STALL;
            return;
        }
        if (class_id != phase && class_id != 3) {
            f[NATIVE] = REBOUND;
            port = (port + 1) % 3;
            node = stage * 8 + port;
            return;
        }
        bool rich = class_id == phase;
        if (stage == 3 && rich && latches != 7) {
            f[NATIVE] = SETTLE;
            node = -1;
            return;
        }
        if (rich && stage != 3)
            latches |= 1 << stage;
        f[LOT] = 1 + 2 * stage + int(!rich);
        f[CLAIM] = CAL * (rich ? (phase ? 108 : 156) : (phase ? 30 : 48));
        if (stage == 3)
            node = -1;
        else {
            port = (port + lane + stage + 1) % 3;
            node = 8 * (stage + 1) + port;
        }
    }
};
} // namespace mg4
