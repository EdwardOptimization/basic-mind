#pragma once
#include "mirror.h"
namespace mg6::audit {
inline U offsetSeed(const World &w) { return 0x641d72b9u + w.id * 2654435761u; }
inline U randomAt(U seed, int pos, int tap) {
    return avalanche(seed + 1519988017u * U(tap) + 2654435769u * U(pos));
}
struct Pasture {
    static constexpr int interval = 40;
    int site = 0, count = 0, season = 0, letters = 0, labyrinth = 0, steps = 0;
    U palette = 0;
    void reset(const World &w, int lap) {
        *this = Pasture{};
        if (!w.mode || (w.mode == 3 && lap >= 24))
            return;
        count = w.mode == 1 ? 2 : 3;
        if (count == 3)
            labyrinth = 2 + int(w.texture % 2);
        if (w.phases)
            season = ((w.offset + lap) / w.phases) % w.weather;
        letters = randomAt(offsetSeed(w), lap, 3) % 8;
        palette = randomAt(offsetSeed(w), lap, 4);
        site = letters % 2;
    }
    int trace() const { return (((steps * 8 + labyrinth) * 4 + count) * 4 + season) * 8 + letters; }
    int surface(const World &w) const {
        U seed = offsetSeed(w);
        return ((seed / 131072u) + U(site) * (seed + (seed % 2 == 0))) % 256;
    }
    void walk(const World &w, int dir, int *e) {
        if (!dir) {
            e[NATIVE] = STALL;
            return;
        }
        if (count == 0) {
            e[LOT] = 1;
            e[CLAIM] = 34560;
            site = -1;
            return;
        }
        int floor = 1 + (site >> 3), which = site & 7, begin = (floor - 1) * 8;
        U seed = offsetSeed(w);
        if (steps) {
            if ((steps == 10 || steps == 4) && U(dir - 1) == randomAt(seed, which, 13) % 5) {
                e[LOT] = steps == 10 ? 8 : 7;
                e[CLAIM] = season ? 3840 : 5760;
            } else
                e[NATIVE] = SHIFT;
            --steps;
            site = begin + 3;
            if (steps)
                site += 1 + randomAt(palette, steps, 15) % 4;
            return;
        }
        if (which == 2) {
            site = begin + 3;
            e[NATIVE] = SHIFT;
            return;
        }
        U drum = randomAt(seed, floor - 1, which < 2 ? 5 : 8);
        int r = drum % 5;
        for (int u = 1; u < dir; u++)
            r = (r + 1 + drum / 4096 % 4) % 5;
        int cue = letters >> (floor - 1) & 1;
        if (r == 4) {
            int cost[] = {4320, 8640, 8640, 14400};
            e[NATIVE] = HARM;
            e[NET] = -cost[w.danger];
            site = begin + cue;
        } else if (which == 3) {
            if ((r - season + 4) % 4 != cue * 2) {
                e[NATIVE] = STALL;
                return;
            }
            e[LOT] = floor * 2 - 1;
            e[CLAIM] = (season ? 17280 : 25920) * floor;
            if (floor == labyrinth)
                e[CLAIM] *= 3;
            site = floor < count ? floor * 8 + (letters >> floor & 1) : -1;
        } else if (r == (season + 2) % 4) {
            e[LOT] = 2 * floor;
            e[CLAIM] = season ? 1920 : 2880;
            site = -1;
        } else if (r == (season + 3) % 4)
            e[NATIVE] = STALL;
        else {
            e[NATIVE] = SHIFT;
            if (floor == labyrinth) {
                steps = w.rooms;
                site = begin + 4 + randomAt(palette, steps, 15) % 4;
            } else {
                bool bridge = w.texture > 1 || (palette >> (floor - 1) & 1);
                site = begin + (bridge ? 2 : 3);
            }
        }
    }
};
} // namespace mg6::audit
