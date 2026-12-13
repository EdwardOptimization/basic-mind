#pragma once
#include "body.h"
namespace v3 {
// The contact source and the energy ledger own no learner-readable state.
struct Result {
    int y, delivered;
};
V3 U sample(U seed, int t, int channel, U code, U broken, int rate) {
    U f = roll(seed, t, channel), err = 0;
    if (rate > 0) {
        err = f & roll(seed, t, channel + 1) & roll(seed, t, channel + 2);
        if (rate >= 4)
            err &= roll(seed, t, channel + 3);
        if (rate >= 5)
            err &= roll(seed, t, channel + 4);
    }
    U mask = (seed % 3 == 0 ? 0u : seed % 3 == 1 ? 0xffffffu : 0x555555u);
    U bad = (mask & roll(seed, 0, 106)) | (~mask & roll(seed, t, channel + 5));
    return (((code ^ err) & ~broken) | (bad & broken)) & 0xffffffu;
}
V3 U broken(U seed, int width, int swap) {
    U x = (1u << width) - 1u;
    int l = (roll(seed, 0, 120) + swap * 6u) % 12;
    int r = (roll(seed, 0, 121) + swap * 6u) % 12;
    return (((x << l) | (x >> (12 - l))) & 4095) | ((((x << r) | (x >> (12 - r))) & 4095) << 12);
}
V3 Contact tactile(const Setting &w, int t, int left, int right, U faults) {
    U code = (roll(w.key, left, 101) & 4095u) | ((roll(w.key, right, 102) & 4095u) << 12);
    return {sample(w.key, t, 16, code, faults, w.noise), sample(w.key, t, 24, code, faults, w.noise),
            sample(w.key, t, 32, code, faults, w.noise)};
}
V3 U foldstep(U h, int t, int motor, int y, int fuel, int stage) {
    return mix(h + pair16(t, motor) + U(y) * 59u + U(fuel) * 101u + U(stage) * 17u);
}
} // namespace v3
