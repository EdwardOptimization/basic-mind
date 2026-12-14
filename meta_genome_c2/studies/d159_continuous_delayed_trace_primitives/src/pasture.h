#pragma once
#include "physical_ref.h"
struct Pasture : ReferencePlane<Pasture> {
    static constexpr int WIDTH = 80;
    int region, damping, response, blow, grade, zig, scale, bar, shoe, recess, spring, beacon1, beacon2,
        wide, goal, far, close, cosine, sine;
    int snack, small, lateral, dish, large;
    void open(const Job &job, U base, int lap) {
        restart();
        region = job.mode % 256;
        int order = region ? (lap % (region == 3 ? 32 : 48) >= (region == 3 ? 16 : 24)) : 0;
        auto u = rand8(base, order, 0), v = rand8(base, order, 1), a = rand8(base, lap, 2);
        bool deep = region >= 2;
        damping = 190 + u % 25;
        response = 154 + (u / 64) % 34;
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
        beacon2 = deep ? (44 + int((u / 4194304) % 3)) * 256 : (region ? 6144 : 2816);
        far = 104 + (a / 16) % 22;
        close = 104 + (a / 1024) % 22;
        if (!(a & 1))
            far = -far;
        if (!(a & 2))
            close = -close;
        bool reverse = !(base & 1);
        if (order)
            reverse = !reverse;
        goal = !deep ? 0 : ((far < 0) ^ (close < 0) ^ reverse ? -1 : 1);
        cosine = 120;
        sine = int((v / 262144) % 27) - 13;
        snack = 2304;
        small = 14;
        lateral = 464;
        dish = deep ? 380 : 555;
        large = !region ? 92 : (deep ? 296 : 148);
    }
    int divide() const { return beacon2 + 1280; }
    int axis(int u) const {
        int path = u % (2 * scale);
        if (path > scale)
            path = 2 * scale - path;
        return (u * grade + zig * path) / 256;
    }
    int tangent(int u) const { return grade + (u / scale % 2 ? -zig : zig); }
    int gust(int) const { return blow; }
    int section(int) const { return 0; }
    std::pair<int, int> limits(int u) const {
        int half = !region ? 1248 : region >= 2 && u >= beacon2 ? 856 : 760;
        return {axis(u) - half, axis(u) + half};
    }
    int deadend() const { return beacon2 + 3456; }
    int bowl() const { return beacon2 + (region >= 2 ? 3840 : 1280); }
};
