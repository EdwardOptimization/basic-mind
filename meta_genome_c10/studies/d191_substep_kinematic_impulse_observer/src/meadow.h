#pragma once
#include "motion.h"
struct Meadow : Motion<Meadow> {
  static constexpr int WIDTH = 88;
  int kind, drag, kick, wind, tilt, bend, period, span, lip, rail, depth,
      preload;
  int late, onset, band, correct, bv, cv, cosa, sina, early, ration, offset,
      pan, meal, permutation;
  FN void open(const Job &j, U k, int lap) {
    reset();
    mechanics(rand8(k, lap, 93));
    kind = j.mode & 255;
    int phase = kind ? (lap / 24) % 2 : 0;
    U u = rand8(k, phase, 0), v = rand8(k, phase, 1), q = rand8(k, lap, 2);
    auto actuator = rand8(k, phase, 73);
    servo = phase ? (j.id % 3 != 0) : int((k >> 9) & 1);
    shiftX = (actuator & 1 ? 1 : -1) * (48 + int((actuator >> 2) % 25));
    shiftY = (actuator & 2 ? 1 : -1) * (38 + int((actuator >> 12) % 29));
    drag = 194 + int(u % 16);
    kick = 160 + int((u >> 6) % 23);
    wind = int((u >> 12) % 11) - 5;
    tilt = int((u >> 16) % 23) - 11;
    bend = int((v >> 3) % 31) - 15;
    period = 9 + int(v % 5);
    span = kind ? 760 : 928;
    lip = kind == 1 || kind == 3 || kind == 4 ? 14 * 256 : 0;
    rail = kind == 1 || kind == 4 ? 23 * 256 : 0;
    depth = (v & 256) ? 52 : 8;
    preload = (v & 512 ? 1 : -1) * (91 + int((v >> 12) % 27));
    late = (kind == 0 ? 11 : kind == 1 ? 24 : 46 + int((u >> 22) % 3)) * 256;
    onset = kind < 2 ? 0 : 3 * 256;
    band = 1024;
    bv = (q & 1 ? 1 : -1) * (104 + int((q >> 4) % 22));
    cv = (q & 2 ? 1 : -1) * (104 + int((q >> 10) % 22));
    int base = rand8(k, 0, 8) % 24;
    permutation = phase ? (base + 1 + int(rand8(k, 1, 8) % 23)) % 24 : base;
    correct = kind < 2 ? 0 : outlet(permutation, (bv > 0) + 2 * (cv > 0));
    cosa = 120;
    sina = int((v >> 18) % 27) - 13;
    early = 9 * 256;
    ration = 12;
    offset = 205;
    pan = kind >= 2 ? 212 : 555;
    meal = kind >= 2 ? 384 : kind ? 148 : 92;
    if (!kind)
      wind = tilt = bend = 0;
  }
  FN int center(int p) const {
    if (onset && p > late)
      p = late;
    int w = period * 256;
    return (tilt * p + bend * (w - mag(p % (2 * w) - w))) / 256;
  }
  FN int slope(int p) const {
    return onset && p >= late
               ? 0
               : tilt + ((p / (256 * period)) & 1 ? -bend : bend);
  }
  FN int drift(int p) const { return onset && p >= late ? 0 : wind; }
  FN int radius(int p) const { return onset && p >= late ? 1920 : span; }
  FN int zone(int) const { return 0; }
  FN int wallx() const { return fork_x() + 768; }
  FN int foodx() const { return onset ? fork_x() + 972 : late + 1280; }
};
