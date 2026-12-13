#pragma once
#include "mirror.h"
namespace mg4::audit {
inline U offsetSeed(const World &blueprint) {
    return 0x46926b71u + blueprint.id * 2654435761u;
}
inline U randomAt(U seed, int pos, int tap) {
    return avalanche(seed + 1519988017u * U(tap) + 2654435769u * U(pos));
}
struct Pasture {
    static constexpr int interval = 16;
    int site = 0, entrance = 0, stages = 0, weather = 0;
    void reset(const World &w, int round) {
        stages = (w.mode > 1) + int(w.mode > 0);
        if (w.mode == 3 && round >= 32)
            stages = 0;
        if (!stages) {
            weather = 0;
            site = entrance = 0;
            return;
        }
        site = entrance = randomAt(offsetSeed(w), round, 3) % w.rooms;
        weather = w.phases ? ((w.offset + round) / w.phases) % w.weather : 0;
    }
    int trace() const { return entrance + 8 * (weather + 4 * stages); }
    int surface(const World &w) const {
        U key = offsetSeed(w);
        return int(((key / 131072u) + U(site) * (key + (key % 2 == 0))) & 255u);
    }
    void walk(const World &w, int direction, int *e) {
        U key = offsetSeed(w);
        if (direction == 0) {
            e[NATIVE] = STALL;
            return;
        }
        if (stages == 0) {
            e[LOT] = 1;
            e[CLAIM] = 8640;
            site = -1;
            return;
        }
        int step = site >> 3, x = site - step * 8;
        if (x <= 2) {
            U turn = randomAt(key, site, 5);
            int increment = (turn / 4096) % 4 + 1;
            int slot = turn % 5;
            for (int j = 1; j < direction; j++)
                slot = (slot + increment) % 5;
            site = step * 8 + 3 + slot;
            e[NATIVE] = SHIFT;
            return;
        }
        int pos = x - 3;
        int station = (pos + randomAt(key, step, 7) % 5) % 5;
        int rotary = int((direction - 1 + randomAt(key, site, 8) % 5) % 5);
        if (station == 4 || (rotary == 4 && w.danger > 1)) {
            constexpr int loss[] = {1440, 2880, 2880, 4320};
            e[NATIVE] = HARM;
            e[NET] = -loss[w.danger];
            site = step * 8 + entrance;
            return;
        }
        if (rotary != 0 && !(rotary == 1 && w.texture % 2)) {
            e[NATIVE] = STALL;
            return;
        }
        if (station == weather || station == (weather + 1) % 4) {
            bool rich = station == weather;
            e[LOT] = step * 2 + (rich ? 1 : 2);
            e[CLAIM] = rich ? (weather ? 6480 : 9360) : (weather ? 1800 : 2880);
            entrance = (step + 1 + pos + entrance) % w.rooms;
            site = step + 1 < stages ? (step + 1) * 8 + entrance : -1;
        } else {
            entrance = (entrance + 1) % w.rooms;
            site = 8 * step + entrance;
            e[NATIVE] = REBOUND;
        }
    }
};
} // namespace mg4::audit
