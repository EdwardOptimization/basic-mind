#pragma once
#include "mirror.h"
namespace mg4::audit {
inline U offsetSeed(const World &w) {
    return 1184000881u + 2654435761u * w.id;
}
inline U randomAt(U seed, int pos, int tap) {
    return avalanche(seed + 1519988017u * U(tap) + 2654435769u * U(pos));
}
// Observer-side implementation. No CUDA code, no movement, switch, or receipt logic from Relay.
struct House {
    static constexpr int interval = 24;
    int site = 0, entrance = 0, season = 0;
    bool one = false, two = false, bridge = false, easy = false;
    void reset(const World &w, int round) {
        one = false;
        two = false;
        bridge = false;
        easy = w.mode == 5 || (w.mode == 4 && round > 63);
        season = 0;
        entrance = 0;
        if (!easy) {
            entrance = randomAt(offsetSeed(w), round, 3) % 3;
            // Use the independent clock addresses, not the supplied jitter word.
            int visits = (w.mode == 1 ? 6 : (w.mode == 0 || w.mode == 2 ? 2 : 4));
            for (int j = 1; j <= visits; ++j) {
                int border = int(randomAt(offsetSeed(w), j, 89) % 4) + 32 * j;
                if (round < border)
                    break;
                season = w.mode == 2 ? j : 1 - season;
            }
        }
        site = entrance;
    }
    int trace() const {
        return entrance + 4 * season + 16 * int(one) + 32 * int(two) + 64 * int(bridge) + 128 * int(easy);
    }
    int surface(const World &w) const {
        U k = offsetSeed(w);
        return int((k / 131072u + U(site) * (k + U(k % 2 == 0))) % 256u);
    }
    int change(int floor) const {
        if (floor == 3)
            return (!one) + (!two) * 2;
        if (floor < 4)
            return 0;
        static constexpr int rotary[2][2][2] = {{{1, 2}, {4, 3}}, {{3, 4}, {2, 0}}};
        return rotary[bridge][two][one];
    }
    void walk(const World &w, int key, int *r) {
        if (key == 0) {
            r[NATIVE] = STALL;
            return;
        }
        if (easy) {
            site = -1;
            r[LOT] = 1;
            r[CLAIM] = 8640;
            return;
        }
        U base = offsetSeed(w);
        int floor = 1 + site / 8, offset = (floor - 1) * 8;
        int branch = site - offset - 3;
        if (branch < 0) {
            U cipher = randomAt(base, site, 5);
            int k = int(cipher % 5) + change(floor);
            while (--key)
                k += int((cipher / 4096) % 4) + 1;
            site = offset + 3 + (k % 5);
            r[NATIVE] = SHIFT;
            return;
        }
        int rotation = randomAt(base, floor - 1, 7) % 5;
        int poison = (9 - rotation) % 5, minor = (8 - rotation) % 5, major = (5 + season - rotation) % 5;
        int latch = 1 + (5 - int(randomAt(base, site, 8) % 5)) % 5;
        bool spike = key == (latch == 1 ? 5 : latch - 1);
        int injury = randomAt(base, 0, 61) % 4;
        if (branch == poison || (injury > 1 && spike)) {
            constexpr int charge[4] = {-1440, -2880, -2880, -4320};
            r[NATIVE] = HARM;
            r[NET] = charge[injury];
            site = offset + entrance;
            return;
        }
        if (key != latch) {
            r[NATIVE] = STALL;
            return;
        }
        if (branch != major && branch != minor) {
            entrance = entrance == 2 ? 0 : entrance + 1;
            site = offset + entrance;
            r[NATIVE] = REBOUND;
            return;
        }
        if (floor == 4) {
            site = -1;
            if (branch == major && !(one && two && bridge)) {
                r[NATIVE] = SETTLE;
                return;
            }
        } else {
            if (floor == 1)
                one = branch == major;
            else if (floor == 2)
                two = branch == major;
            else
                bridge = branch == major;
            entrance = (entrance + branch + floor) % 3;
            site = floor * 8 + entrance;
        }
        if (branch == major) {
            r[LOT] = 2 * floor - 1;
            r[CLAIM] = season == 0 ? 9360 : 6480;
        } else {
            r[LOT] = 2 * floor;
            r[CLAIM] = season == 0 ? 2880 : 1800;
        }
    }
};
} // namespace mg4::audit
