#pragma once
#include "wire.h"
#include <algorithm>
#include <cstdlib>
// Scalar witness. Independent axis update, contact resolution, sensing and terminal interpretation.
// Provider implements local axis, derivative, half-span, world parameters and event coordinates.
template <class Config> struct ReferencePlane {
    int x, y, dx, dy, hx, hy, done;
    bool fed, unlatched, touched, in_socket, released;
    int lane;
    void restart() {
        x = y = dx = dy = hx = hy = done = lane = 0;
        fed = unlatched = touched = in_socket = released = false;
    }
    void see(Frame &z) const {
        if (done)
            return;
        const Config &map = *static_cast<const Config *>(this);
        z.start = 1;
        z.price = map.section(x);
        std::pair<int, int> bounds = map.limits(x);
        if (lane < 0)
            bounds.second = map.axis(x) - split(x);
        if (lane > 0)
            bounds.first = map.axis(x) + split(x);
        z.z[1] = std::min(127, std::max(0, bounds.second - y) / 8);
        z.z[2] = std::min(127, std::max(0, y - bounds.first) / 8);
        z.z[3] = bounded(dx / 2);
        z.z[4] = bounded(dy / 2);
        z.z[5] = in_socket ? map.spring : bounded((hx + hy) / 2);
        if (in_socket)
            z.z[0] = map.recess;
        else {
            int gap = 116;
            int block = map.bar && !unlatched ? map.bar : (map.shoe && !released ? map.shoe : 0);
            if (block)
                gap = std::clamp((block - x) / 7, 10, 116);
            if (lane && lane != map.goal && x > map.deadend() - 192)
                gap = std::clamp((map.deadend() - x) / 2, 8, 116);
            z.z[0] = gap;
        }
        if (map.beacon1) {
            if (x - map.beacon1 >= 0 && x - map.beacon1 < map.wide) {
                z.z[6] = (map.far * map.cosine) / 128;
                z.z[7] = (map.far * map.sine) / 128;
                z.mark = 1;
            } else if (x >= map.beacon2 && x < map.divide()) {
                z.z[6] = (-map.close * map.sine) / 128;
                z.z[7] = (map.close * map.cosine) / 128;
                z.mark = 2;
            }
        }
    }
    static int bounded(int v) { return std::min(127, std::max(-127, v)); }
    int split(int coordinate) const {
        const Config &config = *static_cast<const Config *>(this);
        return std::min(100, std::max(0, coordinate - config.divide()) / 4) + 18;
    }
    void act(Frame &z) {
        const Config &cfg = *static_cast<const Config *>(this);
        int xx = x, yy = y;
        auto accelerate = [&](int v, int u, int breeze, int limit) {
            return std::clamp((v * cfg.damping + u * cfg.response) / 256 + breeze, -limit, limit);
        };
        dx = accelerate(dx, z.ux, 0, 256);
        dy = accelerate(dy, z.uy, cfg.gust(xx), 248);
        int px = xx + dx, py = yy + dy;
        hx = hy = 0;
        int impulse = 0;
        if (px < 0) {
            impulse = -dx;
            px = 0;
            int rebound = impulse / 4;
            hx = rebound - dx;
            dx = rebound;
            z.wall = 1;
        }
        if (cfg.bar > 0 && !unlatched && px >= cfg.bar) {
            impulse = dx;
            if (impulse > 180) {
                px = cfg.bar - 1;
                dx = -(impulse / 3);
                z.wall = 1;
            } else {
                dx = impulse - impulse / 3;
                z.soft = 1;
                unlatched = true;
            }
            hx = dx - impulse;
        }
        if (!released && cfg.shoe > 0 && (in_socket || px >= cfg.shoe)) {
            int required = ((cfg.recess < 30) == (cfg.spring < 0)) ? 1 : -1;
            if (!in_socket)
                impulse = dx;
            int tangent = required * dy;
            bool compliant = std::abs(z.ux) < 85 && tangent > 5 && tangent < 133 && z.uy * required > 0;
            if (in_socket && compliant) {
                released = true;
                in_socket = false;
                z.shear = 1;
            } else {
                z.ridge = z.wall = 1;
                in_socket = true;
                int next = dy / 4;
                hy = next - dy;
                dy = next;
            }
            px = cfg.shoe;
            hx = -dx;
            dx = 0;
        }
        if (!cfg.beacon1 || px < cfg.divide())
            lane = 0;
        else {
            if (!lane) {
                int d = py - cfg.axis(px);
                if (d == 0) {
                    z.wall = 1;
                    px = cfg.divide() - 1;
                    hx = -dx;
                    dx = 0;
                } else {
                    lane = d < 0 ? -1 : 1;
                    if (!touched) {
                        touched = true;
                        z.cross = 1;
                        z.right = lane == cfg.goal;
                    }
                }
            }
            if (lane && lane != cfg.goal && px >= cfg.deadend()) {
                px = cfg.deadend();
                hx = -dx;
                hy = -dy;
                dx = dy = 0;
                done = z.wall = z.stopwall = 1;
            }
        }
        auto lim = cfg.limits(px);
        if (lane == 1)
            lim.first = cfg.axis(px) + split(px);
        if (lane == -1)
            lim.second = cfg.axis(px) - split(px);
        const int outside = (py > lim.second) - (py < lim.first);
        if (outside) {
            z.wall = 1;
            py = std::clamp(py, lim.first, lim.second);
            int derivative = cfg.tangent(px);
            if (lane && lane != outside && px - cfg.divide() < 400)
                derivative += 64 * lane;
            int outward = outside * (dy - derivative * dx / 256);
            if (outward > 0) {
                impulse = std::max(impulse, outward);
                int correction = (outward + outward / 4) * 65536 / (65536 + derivative * derivative);
                int vertical = -outside * correction, horizontal = -vertical * derivative / 256;
                hy += vertical;
                hx += horizontal;
                dy = std::clamp(dy + vertical, -256, 256);
                dx = std::clamp(dx + horizontal, -256, 256);
            }
        }
        z.dx = px - xx;
        z.dy = py - yy;
        z.impact = impulse;
        bool pushing = (std::abs(z.ux) + std::abs(z.uy) > 16);
        bool slow = (std::abs(px - xx) + std::abs(py - yy) < 40);
        z.stuck = z.stopwall || (z.wall && slow && pushing);
        x = px;
        y = py;
        if (impulse > 180) {
            z.h = HARM;
            z.y = 60 * (180 - impulse);
        } else {
            z.h = (px == xx && py == yy) ? STALL : ADVANCE;
            if (z.wall || z.soft || z.shear)
                z.h = TOUCH;
            if (z.stuck)
                z.h = BUMP;
            auto arrive = [&](int local, int lateral, int radius) {
                int targetY = cfg.axis(local) + lateral;
                long long a = px - local, b = py - targetY;
                return a * a + b * b <= radius * radius;
            };
            if (!done) {
                if (!fed && arrive(cfg.snack, 0, 330)) {
                    fed = true;
                    z.lot = 1;
                    z.claim = 240 * cfg.small;
                }
                if ((!cfg.beacon1 || lane == cfg.goal) &&
                    arrive(cfg.bowl(), cfg.goal * cfg.lateral, cfg.dish)) {
                    done = 1;
                    z.lot = 2;
                    z.claim = 240 * cfg.large;
                }
            }
        }
        if (px - cfg.bowl() > cfg.dish)
            done = 1;
        z.px = px;
        z.py = py;
        z.vx = dx;
        z.vy = dy;
        z.fx = hx;
        z.fy = hy;
    }
};
