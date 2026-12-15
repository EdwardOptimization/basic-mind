#pragma once
#include "physical_ref.h"
struct Pasture : ReferencePlane<Pasture> {
  static constexpr int WIDTH = 88;
  int region, damping, response, blow, grade, zig, scale, bar, shoe, recess,
      spring, beacon1, beacon2, wide, goal, far, close, cosine, sine;
  int snack, small, lateral, dish, large;
  void open(const Job &job, U base, int lap) {
    restart();
    mechanics(rand8(base, lap, 93));
    region = job.mode % 256;
    int order = region ? (lap % 48 >= 24) : 0;
    auto u = rand8(base, order, 0), v = rand8(base, order, 1),
         a = rand8(base, lap, 2);
    bool deep = region >= 2;
    U origin = rand8(base, order, 73);
    biased = order == 0 ? (base / 512) % 2 : (job.id % 3 != 0);
    bx = (origin / 4) % 25 + 48;
    by = (origin / 4096) % 29 + 38;
    if (!(origin & 1))
      bx = -bx;
    if (!(origin & 2))
      by = -by;
    damping = 194 + u % 16;
    response = 160 + (u / 64) % 23;
    blow = region ? int((u / 4096) % 11) - 5 : 0;
    grade = region ? int((u / 65536) % 23) - 11 : 0;
    zig = region ? int((v / 8) % 31) - 15 : 0;
    scale = 256 * (9 + v % 5);
    bar = (region == 1 || region >= 3) ? 3584 : 0;
    shoe = (region == 1 || region == 4) ? 5888 : 0;
    recess = v & 256 ? 52 : 8;
    spring = 91 + (v / 4096) % 27;
    if (!(v & 512))
      spring = -spring;
    beacon1 = deep ? 768 : 0;
    wide = 1024;
    beacon2 =
        deep ? (46 + int((u / 4194304) % 3)) * 256 : (region ? 6144 : 2816);
    far = 104 + (a / 16) % 22;
    close = 104 + (a / 1024) % 22;
    if (!(a & 1))
      far = -far;
    if (!(a & 2))
      close = -close;
    int rule = rand8(base, 0, 8) % 24;
    if (order)
      rule = (rule + int(rand8(base, 1, 8) % 23) + 1) % 24;
    goal = deep ? label4(rule, (far > 0) | (close > 0 ? 2 : 0)) : 0;
    cosine = 120;
    sine = int((v / 262144) % 27) - 13;
    snack = 2304;
    small = 12;
    lateral = 205;
    dish = deep ? 212 : 555;
    large = !region ? 92 : (deep ? 384 : 148);
  }
  int divide() const { return beacon2 + 3328; }
  int axis(int u) const {
    if (region >= 2)
      u = std::min(u, beacon2);
    int path = u % (2 * scale);
    if (path > scale)
      path = 2 * scale - path;
    return (u * grade + zig * path) / 256;
  }
  int tangent(int u) const {
    return region >= 2 && u >= beacon2 ? 0
                                       : grade + (u / scale % 2 ? -zig : zig);
  }
  int gust(int u) const { return (region < 2 || u < beacon2) ? blow : 0; }
  int section(int) const { return 0; }
  std::pair<int, int> limits(int u) const {
    int half = !region ? 928 : region >= 2 && u >= beacon2 ? 1920 : 760;
    return {axis(u) - half, axis(u) + half};
  }
  int deadend() const { return beacon2 + 4096; }
  int bowl() const { return beacon2 + (region >= 2 ? 4300 : 1280); }
};
