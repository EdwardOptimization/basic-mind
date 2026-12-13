#pragma once
#include "surface.h"
namespace v3 {
// A world is common to the four simultaneous competitors. Its causal
// state is reset at every pair. Only the address of the selected surface
// is carried forward for the second contact.
struct Basin {
    int start, dest, season, stock, first;
    V3 void open(const Setting &w, int cycle) {
        int h = w.kind < 2 ? 0 : ((cycle + int(w.pad)) / 52) % 2;
        if (w.kind >= 6 && cycle >= 160)
            h = 2;
        if (w.stable)
            h = w.stable - 1;
        season = h;
        stock = h == 1 ? 32 : 48;
        start = int(roll(w.key, cycle, 80) % w.count);
        dest = 0;
        first = 0;
    }
    V3 Contact feel(const Setting &w, int t) const {
        int a = start % 4, b = start / 4;
        if (t & 1) {
            a = 2 + dest;
            b = 2 + dest % 3;
        }
        return tactile(w, t, a, b, broken(w.key, w.damage, season == 1));
    }
    V3 void go(const Setting &w, int m) {
        first = m;
        dest = !m ? 5 : (m - 1 + int(roll(w.key, start, 83) % 5)) % 5;
    }
    V3 int desire(const Setting &w, int m) const {
        if (!m || !first)
            return 0;
        if (season == 2)
            return stock;
        int role = (dest + int(roll(w.key, 0, 86) % 5) + 2 * season) % 5;
        int key = (m - 1 + int(roll(w.key, dest, 87) % 5) + int(w.kind >= 4) * season) % 5;
        if (w.kind == 0)
            return (role < 3 && key < 3) ? stock : role == 3 && key < 2 ? 12 : 0;
        if (role == 4) {
            if (key < 2 || (w.kind >= 4 && key < 4))
                return -48;
            return 0;
        }
        if (key == 4 && role == int(w.kind % 4))
            return -48;
        if (role < 2 && key < (w.kind % 2 ? 2 : 1))
            return stock;
        if (role == 2 && key < 2)
            return season ? 8 : 16;
        return 0;
    }
};
V3 int ration(int want, int used, int capacity) {
    return want <= 0 ? want : min2(want, max2(0, capacity - used));
}
V3 int order4(const Setting &w, int t, int seat) {
    return (seat + 4 - int(roll(w.key, t / 2, 89) % 4)) % 4;
}
} // namespace v3
