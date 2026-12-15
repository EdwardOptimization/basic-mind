#pragma once
#include "wire.h"
#include <algorithm>
#include <cstdlib>
inline int label4(int code, int bits) {
  int left[4] = {-3, -1, 1, 3};
  for (int place = 0; place < 4; ++place) {
    int w = place == 0 ? 6 : place == 1 ? 2 : 1;
    int rank = code / w;
    if (place == bits)
      return left[rank];
    code %= w;
    for (int k = rank; k < 3 - place; ++k)
      left[k] = left[k + 1];
  }
  return 0;
}
// Scalar witness. Independent axis update, contact resolution, sensing and
// terminal interpretation. Provider implements local axis, derivative,
// half-span, world parameters and event coordinates.
template <class Config> struct ReferencePlane {
  int biased, bx, by, pad_down;
  bool linked;
  int x, y, dx, dy, hx, hy, done;
  bool fed, unlatched, touched, in_socket, released;
  int lane;
  void restart() {
    linked = false;
    biased = bx = by = pad_down = 0;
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
    if (lane) {
      int middle = map.axis(x) + lane * map.lateral;
      int room = map.lateral - split(x);
      bounds = {middle - room, middle + room};
    }
    z.z[1] = std::min(127, std::max(0, bounds.second - y) / 8);
    z.z[2] = std::min(127, std::max(0, y - bounds.first) / 8);
    z.z[3] = bounded(dx / 2);
    z.z[4] = bounded(dy / 2);
    z.z[5] = in_socket ? map.spring : bounded((hx + hy) / 2);
    if (in_socket)
      z.z[0] = map.recess;
    else {
      int gap = 116;
      int block = map.bar && !unlatched
                      ? map.bar
                      : (map.shoe && !released ? map.shoe : 0);
      if (linked)
        block += 384 + (map.response % 4) * 32;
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
      } else if (x >= map.beacon2 && x < map.beacon2 + 1280) {
        z.z[6] = (-map.close * map.sine) / 128;
        z.z[7] = (map.close * map.cosine) / 128;
        z.mark = 2;
      }
    }
  }
  static int bounded(int v) { return std::min(127, std::max(-127, v)); }
  int split(int coordinate) const {
    const Config &config = *static_cast<const Config *>(this);
    return std::min(20, std::max(0, coordinate - config.divide()) / 8) + 6;
  }
  void measure(Frame &z) const {
    z.servo = biased;
    z.wrong = z.excess = z.trials = 0;
    int norm = 0;
    for (int i = 1; i >= 0; --i) {
      int origin = biased * (i ? by + y / 256 : bx + x / 1024);
      z.equilibrium[i] = origin;
      int issued = i ? z.uy : z.ux;
      z.force[i] = issued - origin;
      int magnitude = std::abs(origin - issued);
      norm += magnitude;
      if (biased && z.plain[i] != issued) {
        ++z.trials;
        int extra = std::max(0, magnitude - std::abs(origin - z.plain[i]));
        z.wrong += (extra != 0);
        z.excess += extra;
      }
    }
    z.traction = (1 + norm) >> 1;
  }
  void act(Frame &z) {
    measure(z);
    const Config &cfg = *static_cast<const Config *>(this);
    int xx = x, yy = y;
    auto accelerate = [&](int v, int u, int breeze, int limit) {
      return std::clamp((v * cfg.damping + u * cfg.response) / 256 + breeze,
                        -limit, limit);
    };
    int motor = z.force[0] * cfg.response;
    dx = std::clamp((dx * cfg.damping + (linked ? (motor * 2) / 3 : motor)) /
                        256,
                    -256, 256);
    dy = accelerate(dy, z.force[1], cfg.gust(xx), 248);
    int px = xx + dx, py = yy + dy;
    hx = hy = 0;
    int impulse = 0;
    if (px < -384) {
      impulse = -dx;
      px = -384;
      int rebound = impulse / 4;
      hx = rebound - dx;
      dx = rebound;
      z.wall = 1;
    }
    int overload = 0;
    const int stop = cfg.bar + 384 + 32 * (cfg.response % 4);
    const int capacity = 150 + 4 * (cfg.damping % 8);
    int collision = 0;
    if (pad_down) {
      overload = std::max(z.force[0] - 52, 0);
      unlatched = !overload;
      z.soft = int(unlatched);
      linked = pad_down = !unlatched;
      hx = -dx;
      dx = 0;
      px = stop;
      z.wall = 1;
    } else if (linked) {
      z.wall = z.payload = 1;
      int v = dx;
      if (px < cfg.bar) {
        dx = 0;
        px = cfg.bar;
      } else if (px >= stop) {
        z.surface = 2;
        impulse = dx + dx / 2;
        collision = std::max(0, impulse - capacity);
        pad_down = int(collision == 0);
        dx = pad_down ? 0 : -v / 4;
        px = stop - 1 + pad_down;
      }
      if (xx + v >= cfg.bar && xx + v < stop) {
        z.wall = 0;
        hx = -motor / 768;
      } else
        hx = dx - v;
    } else if (cfg.bar && !unlatched && px >= cfg.bar) {
      impulse = dx;
      z.surface = 1;
      linked = dx <= capacity;
      collision = std::max(0, dx - capacity);
      dx = linked ? dx * 2 / 3 : -dx / 3;
      px = cfg.bar + (linked ? (px - cfg.bar) * 2 / 3 : -1);
      z.wall = 1;
      hx = dx - impulse;
    }
    if (cfg.shoe && !released && !in_socket && px >= cfg.shoe &&
        dx > capacity) {
      z.surface = 3;
      z.wall = 1;
      collision = dx - capacity;
      impulse = dx;
      dx = -dx / 3;
      px = cfg.shoe - 1;
      hx = dx - impulse;
    } else if (!released && cfg.shoe > 0 && (in_socket || px >= cfg.shoe)) {
      int required = ((cfg.recess < 30) == (cfg.spring < 0)) ? 1 : -1;
      if (!in_socket) {
        impulse = dx;
        z.surface = 3;
      }
      int tangent = required * dy;
      if (in_socket)
        overload = std::max(0, z.force[0] - 84);
      bool compliant = std::abs(z.force[0]) < 85 && tangent > 5 &&
                       tangent < 133 && z.force[1] * required > 0;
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
        if (!d || std::abs(d) == 2 * cfg.lateral) {
          z.wall = 1;
          px = cfg.divide() - 1;
          impulse = std::abs(dx);
          hx = -dx;
          dx = 0;
        } else {
          lane = (d < 0 ? -1 : 1) * (std::abs(d) > 2 * cfg.lateral ? 3 : 1);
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
    z.lane = lane;
    if (lane) {
      int wall = cfg.lateral - split(px),
          mid = cfg.axis(px) + lane * cfg.lateral;
      lim = {mid - wall, mid + wall};
    }
    const int outside = (py > lim.second) - (py < lim.first);
    if (outside) {
      z.wall = 1;
      py = std::clamp(py, lim.first, lim.second);
      int derivative = cfg.tangent(px);
      if (lane && px - cfg.divide() < 160)
        derivative -= outside * 32;
      int outward = outside * (dy - derivative * dx / 256);
      if (outward > 0) {
        impulse = std::max(impulse, outward);
        int correction =
            (outward + outward / 4) * 65536 / (65536 + derivative * derivative);
        int vertical = -outside * correction,
            horizontal = -vertical * derivative / 256;
        hy += vertical;
        hx += horizontal;
        dy = std::clamp(dy + vertical, -256, 256);
        dx = std::clamp(dx + horizontal, -256, 256);
      }
    }
    z.dx = px - xx;
    z.dy = py - yy;
    z.impact = impulse;
    bool pushing = (std::abs(z.force[0]) + std::abs(z.force[1]) > 16);
    bool slow = (std::abs(px - xx) + std::abs(py - yy) < 40);
    z.stuck = z.stopwall || (z.wall && slow && pushing);
    x = px;
    y = py;
    if (!z.surface && impulse > 180)
      z.surface = 4;
    z.shock = collision ? collision * 144 : std::max(0, impulse - 180) * 60;
    z.press_cost = 32 * overload;
    if (z.stopwall) {
      z.shock = z.press_cost = 0;
      z.h = HARM;
      z.impact = std::abs(hx);
      z.y = -25920 - hx * hx / 12;
    } else if (z.press_cost || z.shock) {
      z.h = HARM;
      z.y = -z.press_cost - z.shock;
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
    if (z.h == BUMP)
      z.friction = (z.force[0] * z.force[0] + z.force[1] * z.force[1]) >> 2;
    z.px = px;
    z.py = py;
    z.vx = dx;
    z.vy = dy;
    z.fx = hx;
    z.fy = hy;
  }
};
