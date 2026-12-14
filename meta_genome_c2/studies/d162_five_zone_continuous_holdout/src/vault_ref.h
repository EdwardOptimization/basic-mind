#pragma once
#include "physical_ref.h"
// Independent CPU world generator and piecewise geometry.
struct Interior : ReferencePlane<Interior> {
    static constexpr int WIDTH = 88;
    int damping, response, breeze, grade, amp, span_x, width_y, bar, shoe, recess, spring, beacon1,
        beacon2, wide, goal, far, close, cosine, sine;
    int snack, small, lateral, dish, large;
    void open(const Job &j, U key, int turn) {
        restart();
        auto scenario = j.mode % 256;
        bool easy = scenario == 5 || (scenario == 3 && turn > 47);
        int stage = turn / 20;
        if (scenario >= 3)
            stage = easy ? 0 : (turn % 48 >= 24);
        else if (scenario < 2)
            stage %= 2;
        U flow = rand8(key, stage, 87), shape = rand8(key, stage, 91), sense = rand8(key, turn, 93);
        int k0[] = {216, 181, 223}, k1[] = {148, 190, 141};
        damping = k0[stage] + flow % 4;
        response = k1[stage] + flow / 4 % 4;
        breeze = 3 + flow / 32 % 5;
        if ((flow / 16) % 2 == 0)
            breeze = -breeze;
        grade = int(flow / 512 % 21) - 10;
        amp = 18 + flow / 65536 % 15;
        if ((flow / 32768) % 2 == 0)
            amp *= -1;
        span_x = 2560 + 256 * (flow / 16777216 % 5);
        width_y = 742 + shape % 59;
        bar = 3840 + 256 * (shape / 256 % 3);
        shoe = 6144 + 256 * (shape / 2048 % 4);
        recess = 8 + 44 * ((shape / 16384) % 2);
        spring = 89 + shape / 65536 % 31;
        if (!(shape / 32768 % 2))
            spring = -spring;
        beacon1 = 1024;
        wide = 1024;
        beacon2 = 11520 + 256 * (shape / 33554432 % 3);
        far = 102 + sense / 64 % 24;
        close = 102 + sense / 16384 % 24;
        if (sense % 2 == 0)
            far *= -1;
        if (sense / 2 % 2 == 0)
            close *= -1;
        cosine = 119;
        sine = 18 + flow / 2048 % 8;
        if (stage == 1)
            sine = -sine;
        if (stage == 2)
            sine += 13;
        bool reverse = (key % 2 == 0) ^ (stage == 1);
        goal = ((far < 0) ^ (close < 0) ^ reverse) ? -1 : 1;
        snack = 2560;
        small = 16;
        lateral = 462 + shape / 2097152 % 45;
        dish = 352;
        large = 300;
        if (easy) {
            bar = shoe = goal = beacon1 = breeze = grade = amp = 0;
            width_y = 1344;
            beacon2 = 3072;
            dish = 532;
            large = 96;
        }
    }
    int divide() const { return beacon2 + 1280; }
    int axis(int x0) const {
        int z = x0 % (span_x * 2), i = z % span_x;
        int rounded = amp * (span_x * i - i * i) / span_x;
        return (grade * x0 + (z >= span_x ? -rounded : rounded)) / 256;
    }
    int tangent(int x0) const {
        int i = x0 % span_x;
        int rise = (span_x - i - i) * amp / span_x;
        return grade + (x0 / span_x % 2 ? -rise : rise);
    }
    int gust(int x0) const { return (x0 % 4096 < 2048) ? breeze : -breeze; }
    int section(int x0) const {
        if (!beacon1 || x0 < 2944)
            return 1;
        if (x0 < bar + 512)
            return 2;
        if (x0 < shoe + 512)
            return 3;
        return x0 < beacon2 ? 4 : 5;
    }
    std::pair<int, int> limits(int x0) const {
        int r = width_y;
        if (beacon1 && x0 >= beacon2)
            r += 88;
        return {axis(x0) - r, axis(x0) + r};
    }
    int deadend() const { return beacon2 + 3584; }
    int bowl() const { return beacon2 + (beacon1 ? 4016 : 1280); }
};
