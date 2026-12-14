#include "brain.h"
#include "scalar.h"
#include "vault.h"
#include "vault_ref.h"
#include "meters.h"
#include "meters_ref.h"
#include <cassert>
#include <cstdio>
#include <cstring>
// Synthetic circuits only. Neither deployed DNA nor held-out world IDs may enter this test.
int main() {
    long tried = 0, complete = 0;
    int pairCount[4]{}, pathCount[2]{}, minimum = 999, maximum = 0;
    for (int i = 0; i < 32; i++) {
        Job j{U(1248010000 + i), i % 3, 0, 0, 0, 0};
        U key = key8(j.id);
        for (int lap = 0; lap < 144; ++lap) {
            Vault m{};
            Interior h{};
            m.open(j, key, lap);
            h.open(j, key, lap);
            int early = -1, door = -1, count = 0, bc = ((m.cues >> 4) & 3);
            ++pathCount[m.cues >> 6];
            for (; count < 56 && m.node >= 0; count++) {
                assert(h.node == m.node && h.flag() == m.flag() && h.skin(key) == m.skin(key));
                int choice = -1, goal = -1, exits = 0, dead = 0;
                for (int a = 0; a <= 5; a++) {
                    Vault x = m;
                    Interior u = h;
                    Frame f{}, r{};
                    x.act(j, key, a, f);
                    u.act(j, key, a, r);
                    assert(!memcmp(&f, &r, sizeof r) && u.node == x.node && u.flag() == x.flag() &&
                           u.skin(key) == x.skin(key));
                    ++tried;
                    if (!a) {
                        assert(x.node == m.node && f.h == STALL && f.y == 0);
                        continue;
                    }
                    if (m.node >= 40 || m.node % 8 == 2 || m.node % 8 == 3 || m.node % 8 == 6)
                        choice = a;
                    else if (m.node % 8 < 2) {
                        if (x.node == 8 * (m.node / 8) + 5) {
                            dead++;
                            for (int d = 1; d < 6; d++) {
                                Vault test = x;
                                Frame rr{};
                                test.act(j, key, d, rr);
                                assert(rr.h == REBOUND && !rr.lot && !rr.y && test.node == m.node);
                            }
                        }
#ifdef POOR4
                        else if ((m.node / 8) == 3 ? f.lot == 8 : f.h == ADVANCE)
#else
                        else if (f.h == ADVANCE)
#endif
                            choice = a;
                    } else if (f.lot == 1 + 2 * (m.node / 8)) {
                        choice = a;
                        exits++;
                    }
                    if (m.node == 36 && f.lot == 9)
                        goal = a;
                }
                assert(choice > 0);
                if (m.node == 40 || m.node == 41)
                    early = count;
                if (m.node < 40 && m.node % 8 < 2)
                    assert(dead == 1);
                if (m.node < 40 && m.node % 8 == 4)
                    assert(exits == 1);
                if (m.node == 36) {
                    assert(early > 0 && goal > 0 && (m.opened & 5) == 5);
                    ++pairCount[bc];
                    door = count;
                    minimum = std::min(minimum, count - early - 1);
                    maximum = std::max(maximum, count - early - 1);
                    for (int bit : {1, 4}) {
                        Vault broken = m;
                        broken.opened ^= bit;
                        Frame skip{};
                        broken.act(j, key, goal, skip);
                        assert(skip.h == ADVANCE && !skip.lot && broken.node == -1);
                    }
                    for (int mask : {16, 32, 48}) {
                        int successes = 0;
                        for (int v = 1; v <= 5; v++) {
                            auto alt = m;
                            alt.cues ^= mask;
                            Frame win{};
                            alt.act(j, key, v, win);
                            if (win.lot == 9) {
                                successes++;
                                assert((v == goal) == (mask == 48));
                            }
                        }
                        assert(successes == 1);
                    }
                }
                Frame a{}, b{};
                m.act(j, key, choice, a);
                h.act(j, key, choice, b);
            }
            assert(m.node == -1 && count < 56);
#ifdef POOR4
            constexpr int lower = 27;
#else
            constexpr int lower = 30;
#endif
            assert(door - early == lower + int(rand8(key, lap, 160) % 4) + int(rand8(key, lap, 161) % 4));
            ++complete;
        }
    }
    for (int k = 0; k < 4; k++)
        assert(pairCount[k] > 0);
    assert(pathCount[0] && pathCount[1]);
    Study s{};
    Ledger refm{};
    for (int stage = 1; stage <= 6; stage++)
        for (int z = 0; z < 32; z++) {
            int b = z < 15, c = (z % 3 == 0), good = !(z % 5);
            s.pair(stage, b, c, good);
            refm.append(stage * 128 + b * 32 + c * 16, good);
            assert(s.m[GOOD] == refm.a[GOOD] && s.m[PAIRS] == refm.a[PAIRS]);
        }
    for (int z = 0; z < 32; z++)
        s.pair(7, 1, 1, z % 2);
    printf("oracle_laps=%ld public_transition_equivalences=%ld b_to_c_gap=[%d,%d] "
           "cue_cells=%d,%d,%d,%d pass\n",
           complete, tried, minimum, maximum, pairCount[0], pairCount[1], pairCount[2], pairCount[3]);
}
