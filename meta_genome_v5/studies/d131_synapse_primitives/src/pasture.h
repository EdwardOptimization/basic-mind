#pragma once
#include "mirror.h"
namespace mg5::audit {
inline U offsetSeed(const World &blueprint) { return 0x571c49b5u + blueprint.id * 2654435761u; }
inline U randomAt(U seed, int pos, int tap) {
    return avalanche(seed + 1519988017u * U(tap) + 2654435769u * U(pos));
}
struct Pasture {
    static constexpr int interval = 20;
    int site = 0, stages = 0, weather = 0, letters = 0, halls = 0;
    void reset(const World &w, int round) {
        if (!w.mode || (w.mode == 3 && round > 31)) {
            *this = Pasture{};
            return;
        }
        stages = 2 + int(w.mode != 1);
        weather = w.phases ? ((w.offset + round) / w.phases) % w.weather : 0;
        letters = randomAt(offsetSeed(w), round, 3) % 8;
        halls = w.texture ? randomAt(offsetSeed(w), w.rooms == 1 ? 100 + round : w.rooms, 4) % 8 : 0;
        site = letters % 2;
    }
    int trace() const { return ((16 * halls + 4 * stages + weather) * 8) + letters; }
    int surface(const World &w) const {
        U key = offsetSeed(w);
        return int(((key / 131072u) + U(site) * (key + (key % 2 == 0))) & 255u);
    }
    void walk(const World &w, int dir, int *e) {
        if (dir == 0) {
            e[NATIVE] = STALL;
            return;
        }
        if (!stages) {
            e[LOT] = 1;
            e[CLAIM] = 34560;
            site = -1;
            return;
        }
        int floor = site >> 2, x = site & 3;
        if (x == 2) {
            site |= 1;
            e[NATIVE] = SHIFT;
            return;
        }
        U drum = randomAt(offsetSeed(w), floor, x < 2 ? 5 : 8);
        int rotation = drum % 5;
        for (int d = 1; d < dir; d++)
            rotation = (rotation + 1 + int(drum / 4096 % 4)) % 5;
        int bit = (letters >> floor) % 2;
        if (rotation == 4) {
            constexpr int costs[] = {4320, 8640, 8640, 14400};
            e[NATIVE] = HARM;
            e[NET] = -costs[w.danger];
            site = 4 * floor + bit;
        } else if (x == 3) {
            if (((rotation + 4 - weather) % 4) != bit + bit) {
                e[NATIVE] = STALL;
                return;
            }
            ++floor;
            e[LOT] = floor * 2 - 1;
            e[CLAIM] = floor * (weather ? 17280 : 25920);
            site = floor < stages ? 4 * floor + ((letters >> floor) % 2) : -1;
        } else if (rotation == (weather + 2) % 4) {
            e[LOT] = 2 * (floor + 1);
            e[CLAIM] = weather ? 1920 : 2880;
            site = -1;
        } else if (rotation == (weather + 3) % 4) {
            e[NATIVE] = STALL;
        } else {
            e[NATIVE] = SHIFT;
            bool hall = (halls >> floor) % 2;
            if (w.rooms == 3 && rotation == weather)
                hall = false;
            site = 4 * floor + (hall ? 2 : 3);
        }
    }
};
} // namespace mg5::audit
