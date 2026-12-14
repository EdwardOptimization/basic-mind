#pragma once
#include "mirror.h"
namespace mg5::audit {
inline U offsetSeed(const World &w) { return 0x571c49b5u + 2654435761u * w.id; }
inline U randomAt(U start, int t, int stream) {
    return avalanche(start + 1519988017u * U(stream) + 2654435769u * U(t));
}

// Independent representation. Referee reconstructs the entire schedule,
// key permutation, stock requests and latches from the world number.
struct Council {
    static constexpr int interval = 32;
    int site = 0, round = 0, era = 0;
    bool idle = false, seal = false;
    std::array<int, 5> cue{}, rich{};
    void reset(const World &w, int journey) {
        round = journey;
        idle = w.mode == 5 || (w.mode == 3 && journey > 63);
        seal = false;
        rich.fill(0);
        cue.fill(0);
        era = 0;
        site = 30;
        if (idle)
            return;
        U source = offsetSeed(w);
        auto jitter = randomAt(source, 0, 18);
        auto pattern = randomAt(source, journey, 17);
        for (int &v : cue) {
            v = pattern % 2;
            pattern /= 2;
        }
        const int cap[] = {2, 6, 2, 4, 4, 0};
        for (int j = 1; j <= cap[w.mode]; j++) {
            if (journey < int(jitter % 4) + 32 * j)
                break;
            era = w.mode == 2 ? era + 1 : 1 - era;
            jitter /= 4;
        }
        site = cue[0];
    }
    int trace() const {
        int code = 0;
        for (int k = 4; k >= 0; --k)
            code = code * 2 + cue[k] + 128 * rich[k];
        return code + 32 * era + 4096 * idle + 8192 * seal;
    }
    int surface(const World &w) const {
        auto z = offsetSeed(w);
        int dx = 2 * ((z / 2) % 128) + 1;
        return (int(z / 131072 % 256) + site * dx) % 256;
    }
    void walk(const World &w, int dir, int *f) {
        if (!dir) {
            f[NATIVE] = STALL;
            return;
        }
        if (idle) {
            f[LOT] = 1;
            f[CLAIM] = 34560;
            site = -1;
            return;
        }
        int i = site / 6, q = site - 6 * i;
        switch (q) {
        case 2:
            site = i == 3 ? 21 : 10;
            f[NATIVE] = SHIFT;
            return;
        case 3:
            site = 22;
            f[NATIVE] = SHIFT;
            return;
        case 5:
            site = i * 6 + cue[i];
            f[NATIVE] = REBOUND;
            return;
        }
        U h = randomAt(offsetSeed(w), i, 30 + (q == 4));
        int k = h % 5;
        for (int j = 1; j < dir; j++)
            k = (k + 1 + int(h / 4096 % 4)) % 5;
        if (k == 4) {
            constexpr int harm[]{4320, 8640, 8640, 14400};
            f[NET] = -harm[randomAt(offsetSeed(w), 0, 19) % 4];
            f[NATIVE] = HARM;
            site = i * 6 + cue[i];
            return;
        }
        int goal = (2 * cue[i] + era) % 4;
        if (q == 4) {
            if ((i == 2 && rich[1]) || (i == 4 && rich[3]))
                goal = (goal + 2) % 4;
            if (k != goal) {
                f[NATIVE] = STALL;
                return;
            }
            if (i == 4 && (!rich[0] || !rich[2])) {
                site = -1;
                seal = true;
                f[NATIVE] = SETTLE;
                return;
            }
            rich[i] = 1;
            constexpr int scale[]{1, 2, 3, 4, 10};
            f[LOT] = 1 + i + i;
            f[CLAIM] = (era == 1 ? 17280 : 25920) * scale[i];
        } else {
            if (k == goal) {
                constexpr int destinations[]{4, 8, 16, 20, 28};
                site = destinations[i];
                f[NATIVE] = SHIFT;
                return;
            }
            if (k == (goal + 1) % 4) {
                site = 6 * i + 5;
                f[NATIVE] = SHIFT;
                return;
            }
            if (k == (goal + 3) % 4) {
                f[NATIVE] = STALL;
                return;
            }
            f[LOT] = 2 * (1 + i);
            f[CLAIM] = era == 1 ? 1920 : 2880;
        }
        ++i;
        site = i < 5 ? 6 * i + cue[i] : -1;
    }
};
} // namespace mg5::audit
