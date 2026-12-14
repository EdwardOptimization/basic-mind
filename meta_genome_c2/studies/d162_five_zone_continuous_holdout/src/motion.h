#pragma once
#include "wire.h"
// Coordinates, velocity and geometry in 1/256. The generic integrator knows
// surfaces and impulses. Only local range/tactile transducers reach the body.
template <class Land> struct Motion {
    int x, y, vx, vy, fx, fy, done, fed, opened, crossed, branch, caught, slid;
    FN int fork_x() const { return static_cast<const Land *>(this)->late + 1280; }
    FN int nose(int p) const { return clip8((p - fork_x()) / 4 + 18, 18, 118); }
    FN void reset() {
        x = y = vx = vy = fx = fy = done = fed = opened = crossed = branch = caught = slid = 0;
    }
    FN int cue() const {
        const auto &e = *static_cast<const Land *>(this);
        if (!e.onset)
            return 0;
        return x >= e.onset && x < e.onset + e.band ? 1 : (x >= e.late && x < fork_x() ? 2 : 0);
    }
    FN bool disk(int cx, int cy, int r) const {
        int a = x - cx, b = y - cy;
        return a * a + b * b <= r * r;
    }
    FN void see(Frame &f) const {
        const Land &e = *static_cast<const Land *>(this);
        f.start = 1 - done;
        if (done)
            return;
        f.mark = cue();
        f.price = e.zone(x);
        int off = y - e.center(x), half = e.radius(x);
        int hi = half, lo = -half;
        int clear = 116;
        if (e.lip && !opened)
            clear = clip8((e.lip - x) / 7, 10, 116);
        else if (e.rail && !slid)
            clear = clip8((e.rail - x) / 7, 10, 116);
        if (branch) {
            if (branch > 0)
                lo = nose(x);
            else
                hi = -nose(x);
            // A stop is observable only locally, long after commitment to a lane.
            if (branch != e.correct && e.wallx() - x < 192)
                clear = clip8((e.wallx() - x) / 2, 8, 116);
        }
        // The axial feeler bottoms out at one of two depths on a sliding socket.
        // The independent transverse feeler measures signed preload while caught.
        f.z[0] = caught ? e.depth : clear;
        f.z[1] = clip8((hi - off) / 8, 0, 127);
        f.z[2] = clip8((off - lo) / 8, 0, 127);
        f.z[3] = sat(vx / 2);
        f.z[4] = sat(vy / 2);
        f.z[5] = caught ? e.preload : sat((fx + fy) / 2);
        int a = f.mark == 1 ? e.bv : f.mark == 2 ? e.cv : 0;
        f.z[6] = (a * (f.mark == 2 ? -e.sina : e.cosa)) / 128;
        f.z[7] = (a * (f.mark == 2 ? e.cosa : e.sina)) / 128;
    }
    FN void act(Frame &f) {
        const Land &e = *static_cast<const Land *>(this);
        int ox = x, oy = y, load = 0;
        vx = clip8((vx * e.drag + f.ux * e.kick) / 256, -256, 256);
        vy = clip8((vy * e.drag + f.uy * e.kick) / 256 + e.drift(x), -248, 248);
        fx = fy = 0;
        x += vx;
        y += vy;
        if (x < 0) {
            load = -vx;
            x = 0;
            fx = -vx - vx / 4;
            vx += fx;
            f.wall = 1;
        }
        if (e.lip && !opened && x >= e.lip) {
            load = vx;
            if (vx <= 180) {
                opened = 1;
                f.soft = 1;
                fx = -vx / 3;
            } else {
                x = e.lip - 1;
                fx = -vx - vx / 3;
                f.wall = 1;
            }
            vx += fx;
        }
        if (e.rail && !slid && (caught || x >= e.rail)) {
            int direction = sign1(e.preload) * sign1(e.depth - 30);
            int slip = vy * direction;
            bool release =
                caught && mag(f.ux) <= 84 && slip >= 6 && slip <= 132 && direction * f.uy > 0;
            if (!caught)
                load = vx;
            x = e.rail;
            fx = -vx;
            vx = 0;
            if (release) {
                slid = 1;
                caught = 0;
                f.shear = 1;
            } else {
                f.wall = 1;
                f.ridge = 1;
                caught = 1;
                fy = vy / 4 - vy;
                vy += fy;
            }
        }
        if (e.onset && x >= fork_x()) {
            if (!branch) {
                branch = sign1(y - e.center(x));
                if (!branch) {
                    // Direct central impact on the splitter tip.
                    x = fork_x() - 1;
                    fx = -vx;
                    vx = 0;
                    f.wall = 1;
                } else if (!crossed) {
                    crossed = 1;
                    f.cross = 1;
                    f.right = branch == e.correct;
                }
            }
            if (branch && branch != e.correct && x >= e.wallx()) {
                x = e.wallx();
                fx = -vx;
                vx = 0;
                fy = -vy;
                vy = 0;
                f.wall = f.stopwall = done = 1;
            }
        } else
            branch = 0;
        int middle = e.center(x), span = e.radius(x), lo = -span, hi = span;
        if (branch > 0)
            lo = nose(x);
        else if (branch < 0)
            hi = -nose(x);
        int off = y - middle;
        if (off > hi || off < lo) {
            int s = off > hi ? 1 : -1;
            int m = e.slope(x);
            if (branch * s < 0 && nose(x) < 118)
                m += 64 * branch;
            int normal = s * (vy - m * vx / 256);
            y = middle + (s > 0 ? hi : lo);
            if (normal > 0) {
                if (normal > load)
                    load = normal;
                int impulse = (normal + normal / 4) * 65536 / (65536 + m * m);
                int df = -s * impulse, along = -df * m / 256;
                fy += df;
                fx += along;
                vx = clip8(vx + along, -256, 256);
                vy = clip8(vy + df, -256, 256);
            }
            f.wall = 1;
        }
        f.dx = x - ox;
        f.dy = y - oy;
        f.impact = load;
        f.stuck = f.stopwall || (f.wall && mag(f.dx) + mag(f.dy) < 40 && mag(f.ux) + mag(f.uy) > 16);
        f.h = f.stuck ? BUMP : (f.wall || f.soft || f.shear) ? TOUCH : (f.dx || f.dy) ? ADVANCE : STALL;
        if (load > 180) {
            f.h = HARM;
            f.y = -(load - 180) * 60;
        }
        if (!done && f.h != HARM) {
            if (!fed && disk(e.early, e.center(e.early), 330)) {
                fed = 1;
                f.lot = 1;
                f.claim = e.ration * CAL;
            }
            int end = e.foodx();
            if ((!e.onset || branch == e.correct) &&
                disk(end, e.center(end) + e.correct * e.offset, e.pan)) {
                f.lot = 2;
                f.claim = e.meal * CAL;
                done = 1;
            }
        }
        if (x > e.foodx() + e.pan)
            done = 1;
        f.px = x;
        f.py = y;
        f.vx = vx;
        f.vy = vy;
        f.fx = fx;
        f.fy = fy;
    }
};
