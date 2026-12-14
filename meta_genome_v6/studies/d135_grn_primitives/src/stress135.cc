// Paired host stress test. Compare both implementations after every action
// (including a fatal one) under adversarial signed genomes and mixed controls.
#include "clockwork.h"
#include "meadow.h"
#include "pasture.h"
#include <iostream>
#include <random>
using namespace mg6;
int main() {
    std::mt19937 dice(0x671dcc19);
    int ticks = 0, masked = 0, empty = 0, dead = 0;
    for (int run = 0; run < 2048; ++run) {
        Tissue b{};
        conceive(b, run % 7 == 0);
        audit::Animal a(run % 7 == 0);
        DNA g{};
        for (auto &v : g.w)
            v = (run % 3 == 1 ? int(dice() % 31) - 15 : int(dice() % 256) - 128);
        for (int t = 0; t < 640; ++t) {
            int flags = t < 80 ? 0 : int(dice() & 0x7ffff);
            int x = int(dice() % 19);
            U coin = dice();
            Frame left{}, right{};
            auto *f = left.a, *e = right.a;
            bool alive = !start(b, t, f);
            assert(alive == a.clock(e));
            if (alive) {
                flatten(b, g, flags, f);
                a.fold(g, flags, e);
                choose(b, g, {x, coin}, flags, f);
                a.sense(g, x, coin, flags, e);
            }
            if (f[ACT]) {
                int fb = 1 + int(dice() % 6);
                int next = fb == SHIFT ? (x + 7) % 19 : (fb == MEAL || fb == EMPTY ? -1 : x);
                int amount = fb == HARM ? -60 * 240 : fb == MEAL ? 18 * 240 : 0;
                if (fb == EMPTY) {
                    ++empty;
                    if (flags & MASK) {
                        fb = REBOUND;
                        masked++;
                    }
                }
                experience(b, {fb, amount, next}, flags, f);
                a.hear(fb, amount, next, flags, e);
            }
            assert(!memcmp(f, e, sizeof left));
            a.conclude(t % 40 == 39, e);
            a.check();
            Byte buf[3040];
            a.dump(buf);
            assert(!memcmp(buf, &b, sizeof b));
            ++ticks;
            if (b.energy <= 0) {
                dead++;
                break;
            }
        }
    }
    assert(dead && empty > masked && masked);
    std::cout << "hosts crossed, exact ticks " << ticks << ", deaths " << dead << ", empty " << empty
              << ", masked " << masked << "\n";
}
