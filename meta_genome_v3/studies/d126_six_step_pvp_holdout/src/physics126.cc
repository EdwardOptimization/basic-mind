// Exhaustive physical fixtures only. No program files. No runtime sample identifiers.
#include "latch.h"
#include "heritage.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <set>
namespace {
using namespace v3;
void mechanism() {
    std::set<std::array<int, 6>> orders;
    int scanned = 0, severe = 0, ordinary = 0, altered = 0;
    for (int i = 0; i < 256; i++) {
        U k = mix(987654u + i);
        Contract x{{k, 2, 640, 5, 1, 0, 31, 192 + roll(k, 1, 505) % 32}, 0, 0, 0};
        Field base{};
        base.install(x.w);
        for (int j = 0; j < 200; j++) {
            std::array<int, 6> r{};
            for (int a = 0; a < 6; a++)
                r[a] = priority(k, j, a);
            orders.insert(r);
            std::sort(r.begin(), r.end());
            for (int a = 0; a < 6; a++)
                assert(r[a] == a + 1);
        }
        for (int p = 0; p < 6; p++) {
            auto s = base.device[p];
            assert(s.keys[0] != s.keys[1] && s.keys[1] != s.keys[2] && s.keys[0] != s.keys[2]);
            for (int a : s.keys)
                assert(a > 0 && a <= 5 && a != s.reject);
            int face_seen = 0;
            for (int phase = 0; phase < 4; phase++)
                for (int mem = 0; mem < 4; mem++) {
                    int win = 0, burn = 0;
                    for (int u = 0; u <= 5; u++)
                        for (int v = 0; v <= 5; v++) {
                            int t = 2 * (p / 2);
                            Field f = base;
                            f.room = 0;
                            f.at = p;
                            f.law = phase;
                            f.locks = mem;
                            Event out{};
                            assert(!f.apply(k, t, u, out));
                            face_seen |= 1 << f.face;
                            assert(f.at == p && f.locks == mem);
                            auto view = f.sense(x, t + 1);
                            Field duplicate = f;
                            duplicate.law = (phase + 1) % 3;
                            duplicate.locks ^= 3;
                            duplicate.tag ^= 1;
                            auto other = duplicate.sense(x, t + 1);
                            assert(!memcmp(&view, &other, sizeof(view)));
                            int y = f.apply(k, t + 1, v, out);
                            if (!u || !v)
                                assert(!y);
                            if (phase == 3)
                                assert(y == ((u && v) ? f.stock(p / 2) : 0));
                            if (y > 0) {
                                assert(y == f.stock(p / 2) && u && v);
                                if (phase != 3) {
                                    assert(u != s.reject);
                                    if (p < 2)
                                        assert(u == s.keys[phase] && (f.locks & 1));
                                    else if (p < 4)
                                        assert(f.locks & 2);
                                    else
                                        assert(mem == 3);
                                }
                                ++win;
                            } else if (y < 0) {
                                assert(phase != 3 && u == s.reject);
                                assert(y == -48 || y == -192);
                                severe += y == -192;
                                ordinary += y == -48;
                                burn++;
                            }
                            if (p < 2)
                                assert(f.at == 2 || f.at == 3);
                            if (p >= 2 && p < 4) {
                                assert(f.at >= 4 && f.at <= 5);
                                Event d{};
                                duplicate.apply(k, t + 1, v, d);
                                altered += duplicate.at != f.at;
                                assert(duplicate.at != f.at);
                            }
                            scanned++;
                        }
                    assert(win == (phase == 3 ? 25 : p < 2 ? 3 : p < 4 ? 9 : mem == 3 ? 6 : 0));
                    assert(burn == (phase == 3 ? 0 : 2));
                }
            assert(face_seen == 126);
        }
        // Future task codes must stay out of every sensory read up to the first edge.
        Contract other = x;
        other.w.kind = 6;
        other.easy = 1;
        other.cut = 1;
        Field l{}, r{};
        l.install(x.w);
        r.install(other.w);
        for (int t = 0; t < 6 * int(x.w.pad); t++) {
            auto a = l.sense(x, t), b = r.sense(other, t);
            assert(!memcmp(&a, &b, sizeof(a)));
            int control = int(roll(k, t, 999) % 6);
            Event u{}, v{};
            auto d = l.apply(k, t, control, u);
            auto e = r.apply(k, t, control, v);
            assert(d == e && !memcmp(&u, &v, sizeof(u)));
        }
    }
    assert(orders.size() == 720 && severe && ordinary && altered > 0);
    std::printf("PASS %d submissions, 720 seat permutations, %d hidden-path effects, %d severe and %d ordinary "
                "trap cases, 256 future-blind prefixes\n",
                scanned, altered, severe, ordinary);
}
void older() {
    First f{};
    f.fuel = START;
    d118::Policy p{};
    p.mode = 3;
    const Contact door{0, 0, 0}, touch{4095, 4095, 4095};
    auto a = f.act(p, door, 0, 0);
    auto b = f.act(p, touch, 0, 0);
    assert(a.formed == 1 && a.ancestors == 2 && a.price == 192 && f.b.pending == 2);
    assert(b.price == b.ancestors * 32 + b.formed * 128);
    const auto z = f.pay(p, 0, 0);
    assert(z.paid == 2 && !f.b.pending && f.b.history.last == 0);
    Second ancestor{};
    v2::Gene g{};
    ancestor.fuel = START;
    ancestor.act(g, door, 0, 0);
    ancestor.act(g, touch, 1, 0);
    auto q = ancestor.pay(g, 0, 0);
    assert(q.paid == 2 && !ancestor.depth && !ancestor.last);
    std::puts("PASS D118 and v2 settled true zero. New parent and node payments verified.");
}
} // namespace
int main() {
    mechanism();
    older();
}
