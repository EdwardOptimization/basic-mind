#pragma once
#include "util.h"

namespace mg5 {
// The body receives only the 8-bit skin, tie coin and the consequence of
// its issued direction. The full register below is for the referee.
struct Atrium {
    static constexpr int WIDTH = 32;
    int node, cues, season, gates, easy, denied;
    M5 void open(const World &w, U key, int visit) {
        easy = w.mode == 5 || (w.mode == 3 && visit >= 64);
        denied = 0;
        gates = 0;
        cues = easy ? 0 : noise(key, visit, 17) & 31;
        int flip = 0;
#pragma unroll
        for (int i = 0; i < 6; i++)
            flip += i < int(w.phases) && visit >= 32 * (i + 1) + int((w.offset >> (2 * i)) & 3u);
        season = easy ? 0 : (w.mode == 2 ? flip : flip & 1);
        node = easy ? 30 : cues & 1;
    }
    M5 int flag() const { return cues | (season << 5) | (gates << 7) | (easy << 12) | (denied << 13); }
    M5 int skin(U key) const { return Byte((key | 1u) * U(node) + (key >> 17)); }
    M5 void act(const World &w, U key, int action, int *e) {
        if (!action) {
            e[NATIVE] = STALL;
            return;
        }
        if (easy) {
            e[LOT] = 1;
            e[CLAIM] = 144 * CAL;
            node = -1;
            return;
        }
        int l = node / 6, place = node % 6, cue = (cues >> l) & 1;
        if (place == 5) {
            node = 6 * l + cue;
            e[NATIVE] = REBOUND;
            return;
        }
        if (place == 2 || place == 3) {
            node += place == 2 && l == 1 ? 2 : 1;
            e[NATIVE] = SHIFT;
            return;
        }
        bool lock = place == 4;
        U perm = noise(key, l, lock ? 31 : 30);
        int color = ((action - 1) * (1 + int((perm >> 12) & 3)) + int(perm % 5)) % 5;
        if (color == 4) {
            node = 6 * l + cue;
            e[NATIVE] = HARM;
            e[NET] = -CAL * (w.danger == 0 ? 18 : w.danger == 3 ? 60 : 36);
            return;
        }
        if (!lock) {
            int slot = (color + 8 - season - 2 * cue) & 3;
            if (!slot || slot == 1) {
                node = 6 * l + (slot ? 5 : (l == 1 || l == 3 ? 2 : 4));
                e[NATIVE] = SHIFT;
                return;
            }
            if (slot == 3) {
                e[NATIVE] = STALL;
                return;
            }
            e[LOT] = 2 * l + 2;
            e[CLAIM] = (season == 1 ? 8 : 12) * CAL;
        } else {
            int lever = (l == 2 || l == 4) ? (gates >> (l - 1)) & 1 : 0;
            if (color != ((season + 2 * (cue ^ lever)) & 3)) {
                e[NATIVE] = STALL;
                return;
            }
            if (l == 4 && (gates & 5) != 5) {
                denied = 1;
                node = -1;
                e[NATIVE] = SETTLE;
                return;
            }
            gates |= 1 << l;
            e[LOT] = 2 * l + 1;
            e[CLAIM] = (season == 1 ? 72 : 108) * CAL * (l + 1) * (1 + (l == 4));
        }
        node = l == 4 ? -1 : 6 * (l + 1) + ((cues >> (l + 1)) & 1);
    }
};
} // namespace mg5
