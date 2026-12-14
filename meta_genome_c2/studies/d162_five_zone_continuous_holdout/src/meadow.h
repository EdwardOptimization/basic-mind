#pragma once
#include "motion.h"
struct Meadow : Motion<Meadow> {
    static constexpr int WIDTH = 80;
    int kind, drag, kick, wind, tilt, bend, period, span, lip, rail, depth, preload;
    int late, onset, band, correct, bv, cv, cosa, sina, early, ration, offset, pan, meal;
    FN void open(const Job &j, U k, int lap) {
        reset();
        kind = j.mode & 255;
        int phase = kind ? (lap / (kind == 3 ? 16 : 24)) % 2 : 0;
        U u = rand8(k, phase, 0), v = rand8(k, phase, 1), q = rand8(k, lap, 2);
        drag = 190 + int(u % 25);
        kick = 154 + int((u >> 6) % 34);
        wind = int((u >> 12) % 11) - 5;
        tilt = int((u >> 16) % 23) - 11;
        bend = int((v >> 3) % 31) - 15;
        period = 9 + int(v % 5);
        span = kind ? 760 : 1248;
        lip = kind == 1 || kind == 3 || kind == 4 ? 14 * 256 : 0;
        rail = kind == 1 || kind == 4 ? 23 * 256 : 0;
        depth = (v & 256) ? 52 : 8;
        preload = (v & 512 ? 1 : -1) * (91 + int((v >> 12) % 27));
        late = (kind == 0 ? 11 : kind == 1 ? 24 : 44 + int((u >> 22) % 3)) * 256;
        onset = kind < 2 ? 0 : 3 * 256;
        band = 1024;
        bv = (q & 1 ? 1 : -1) * (104 + int((q >> 4) % 22));
        cv = (q & 2 ? 1 : -1) * (104 + int((q >> 10) % 22));
        correct = kind < 2 ? 0 : sign1(bv * cv) * ((k & 1) ? 1 : -1) * (phase ? -1 : 1);
        cosa = 120;
        sina = int((v >> 18) % 27) - 13;
        early = 9 * 256;
        ration = 14;
        offset = 464;
        pan = kind >= 2 ? 380 : 555;
        meal = kind >= 2 ? 296 : kind ? 148 : 92;
        if (!kind)
            wind = tilt = bend = 0;
    }
    FN int center(int p) const {
        int w = period * 256;
        return (tilt * p + bend * (w - mag(p % (2 * w) - w))) / 256;
    }
    FN int slope(int p) const { return tilt + ((p / (256 * period)) & 1 ? -bend : bend); }
    FN int drift(int) const { return wind; }
    FN int radius(int p) const { return span + (onset && p >= late ? 96 : 0); }
    FN int zone(int) const { return 0; }
    FN int wallx() const { return fork_x() + 2176; }
    FN int foodx() const { return onset ? fork_x() + 2560 : late + 1280; }
};
