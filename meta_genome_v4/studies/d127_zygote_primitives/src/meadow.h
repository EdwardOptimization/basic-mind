#pragma once
#include "util.h"
namespace mg4 {
// Only the training family. No inventory, opponent or abstract room is exposed to DNA.
struct Meadow {
    static constexpr int WIDTH = 16;
    int node, port, phase, depth;
    M4 void open(const World &w, U key, int bout) {
        bool comfort = (w.mode == 0 || (w.mode == 3 && bout >= 32));
        depth = comfort ? 0 : (w.mode == 1 ? 1 : 2);
        phase = depth && w.phases ? int(((bout + w.offset) / w.phases) % w.weather) : 0;
        node = port = depth ? int(noise(key, bout, 3) % w.rooms) : 0;
    }
    M4 int flag() const { return port + 8 * phase + 32 * depth; }
    M4 int skin(U key) const { return Byte((key | 1u) * U(node) + (key >> 17)); }
    M4 void act(const World &w, U key, int a, int *f) {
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
        int stage = node / 8, loc = node % 8;
        if (loc < 3) {
            U route = noise(key, node, 5);
            int lane = ((a - 1) * (1 + int((route >> 12) % 4)) + int(route % 5)) % 5;
            node = 8 * stage + lane + 3;
            f[NATIVE] = SHIFT;
            return;
        }
        int lane = loc - 3;
        U plan = noise(key, stage, 7), pin = noise(key, node, 8);
        int rr = (lane + int(plan % 5)) % 5;
        int type = (rr + 4 - phase) % 4;
        int exit = (a - 1 + int(pin % 5)) % 5;
        if (rr == 4 || (w.danger >= 2 && exit == 4)) {
            f[NATIVE] = HARM;
            f[NET] = -CAL * (w.danger == 0 ? 24 : (w.danger == 3 ? 72 : 48));
            node = 8 * stage + port;
        } else if (exit > int(w.texture & 1)) {
            f[NATIVE] = STALL;
        } else if (type > 1) {
            f[NATIVE] = REBOUND;
            port = (port + 1) % w.rooms;
            node = 8 * stage + port;
        } else {
            f[LOT] = 1 + 2 * stage + type;
            f[CLAIM] = CAL * (type ? (phase ? 30 : 48) : (phase ? 108 : 156));
            port = (lane + port + stage + 1) % w.rooms;
            node = stage + 1 == depth ? -1 : (stage + 1) * 8 + port;
        }
    }
};
} // namespace mg4
