#pragma once
#include "motion.h"

// Withheld instrument. No body or action can read fields of this object.
// The same local range/force sensors and contact equations are used in development.
struct Vault : Motion<Vault> {
    static constexpr int WIDTH = 88;
    int drag, kick, wind, tilt, bend, period, span, lip, rail, depth, preload;
    int late, onset, band, correct, bv, cv, cosa, sina, early, ration, offset, pan, meal;
    FN void open(const Job &j, U seed, int lap) {
        reset();
        int schedule = j.mode & 255;
        bool rest = schedule == 5 || (schedule == 3 && lap >= 48);
        int law =
            schedule >= 3 ? (rest ? 0 : (lap / 24) & 1) : (schedule == 2 ? lap / 20 : (lap / 20) & 1);
        U s = rand8(seed, law, 87), w = rand8(seed, law, 91), mark = rand8(seed, lap, 93);
        drag = (law == 0 ? 216 : law == 1 ? 181 : 223) + int(s & 3);
        kick = (law == 0 ? 148 : law == 1 ? 190 : 141) + int((s >> 2) & 3);
        wind = ((s & 16) ? 1 : -1) * (3 + int((s >> 5) % 5));
        tilt = int((s >> 9) % 21) - 10;
        bend = (s & 0x8000 ? 1 : -1) * (18 + int((s >> 16) % 15));
        period = (10 + int((s >> 24) % 5)) * 256;
        span = 742 + int(w % 59);
        lip = (15 + int((w >> 8) % 3)) * 256;
        rail = (24 + int((w >> 11) % 4)) * 256;
        depth = (w & 16384) ? 52 : 8;
        preload = ((w & 32768) ? 1 : -1) * (89 + int((w >> 16) % 31));
        onset = 4 * 256;
        band = 1024;
        late = (45 + int((w >> 25) % 3)) * 256;
        bv = (mark & 1 ? 1 : -1) * (102 + int((mark >> 6) % 24));
        cv = (mark & 2 ? 1 : -1) * (102 + int((mark >> 14) % 24));
        // Different signal bases and dynamics. C is physically new; the XOR
        // family has two output signs, so the third law restores A's parity.
        cosa = 119;
        sina = (law == 1 ? -1 : 1) * ((law == 2 ? 31 : 18) + int((s >> 11) % 8));
        correct = sign1(bv * cv) * ((seed & 1) ? 1 : -1) * (law == 1 ? -1 : 1);
        early = 10 * 256;
        ration = 16;
        offset = 462 + int((w >> 21) % 45);
        pan = 352;
        meal = 300;
        if (rest) {
            lip = rail = onset = correct = tilt = wind = bend = 0;
            span = 1344;
            late = 12 * 256;
            pan = 532;
            meal = 96;
        }
    }
    // Alternating parabolic arcs have a shared tangent at the join. No triangle-wave tracks.
    FN int center(int p) const {
        int i = p / period, t = p - i * period;
        int amplitude = (i & 1) ? -bend : bend;
        return (tilt * p + amplitude * t * (period - t) / period) / 256;
    }
    FN int slope(int p) const {
        int i = p / period;
        return tilt + ((i & 1) ? -bend : bend) * (period - 2 * (p - i * period)) / period;
    }
    FN int drift(int p) const { return (p / 2048 & 1) ? -wind : wind; }
    FN int radius(int p) const { return span + (onset && p >= late ? 88 : 0); }
    FN int zone(int p) const {
        if (!onset)
            return 1;
        return 1 + (p >= early + 384) + (p >= lip + 512) + (p >= rail + 512) + (p >= late);
    }
    FN int wallx() const { return fork_x() + 2304; }
    FN int foodx() const { return onset ? fork_x() + 2736 : late + 1280; }
};
