// Regression for D135. Force repeated physical arrivals within a lap, on every
// seat, without inspecting the controller's choice to decide rewards.
#include "mirror.h"
#include <array>
namespace mg6::audit {
inline U offsetSeed(const World &w) { return w.id; }
inline U randomAt(U a, int b, int c) { return avalanche(a + b * 65539u + c * 41u); }
struct Loop {
    static constexpr int interval = 5;
    int site, phase;
    void reset(const World &, int j) {
        site = 0;
        phase = j;
    }
    int trace() const { return phase; }
    int surface(const World &) const { return 127; }
    void walk(const World &, int, int *e) {
        ++site;
        e[LOT] = 8;
        e[CLAIM] = 5760;
    }
};
using Landscape = Loop;
} // namespace mg6::audit
#include "judge.h"
#include <iostream>
using namespace mg6;
int main() {
    for (int seats : {1, 4, 6})
        for (int alone : {0, 1}) {
            DNA d{};
            World w{};
            Short row[6]{};
            Summary s[6]{};
            Frame seen[10 * 6]{};
            Change ch{0, 0, -1, alone};
            audit::match<audit::Loop>(&d, row, w, ch, seats, 10, s, seen, nullptr, seats, 1);
            for (int k = 0; k < seats; k++) {
                assert(s[k].a[FOOD] == (alone ? 2 * 5760 : 2 * 5760 / seats));
                assert(s[k].a[DEPLETED] == 8 && s[k].a[LATEWRITE] == 0);
                for (int t = 0; t < 10; ++t) {
                    int *r = seen[t * seats + k].a;
                    assert(r[AVAILABLE] == ((t % 5) ? 128 : 0) && r[SEALED] == 128);
                    assert(r[NATIVE] == (t % 5 ? EMPTY : MEAL));
                    assert(r[NET] == (t % 5 ? 0 : (alone ? 5760 : 5760 / seats)));
                }
            }
            std::cout << "two laps, eight empty revisits per seat, seats " << seats << ", private " << alone
                      << ": OK\n";
        }
}
