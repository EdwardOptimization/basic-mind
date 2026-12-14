#pragma once
#include "readouts.h"
#include <cstring>
#include <algorithm>
// Scalar witness pairs the nth successes/failures by ordinal in two explicit arrays.
struct Ledger {
    int a[STRIDE];
    bool first4, first5, farWritten, nearWritten, still, available, recent, lastReturn;
    int freezeRun, passageRun, prevNeuron, prevBank, prevMove;
    int bt, ct, recorded, span, cnt[2][2], answers[2][2][144];
    int hitRecord[40], beforeVisit, aboveZero;
    int binding[2], priceBefore, lastStart;
    int lastWall, countFar, mutedFar, baseDidChange, response[5];
    bool originallyQuiet[CAP], remainsQuiet, validQuiet;
    // Independent bank scoring for the same observed perturbation, never fed back.
    void preview(const Pool &p, const Frame &r, const DNA &d) {
        const Cell &z = p.c[p.driver];
        beforeVisit = (z.tries_base & (1 << (r.a - 1))) != 0;
        priceBefore = ref::effective(z, r.ctx, r.a - 1);
        aboveZero = priceBefore > 0;
        baseDidChange = 0;
        if (r.start == 37 && !first5) {
            for (int x = 0; x < 2; x++) {
                binding[x] = 0;
                int when = x ? ct : bt;
                if (when)
                    for (const Link &e : z.e)
                        if (e.id && p.c[e.id - 1].wrote == when)
                            binding[x] = 1;
            }
        }
        if (!r.residual && !(r.start == 37 && r.dual && r.ctx && !first5))
            return;
        int n = (r.start == 37 && !first5 && r.dual && r.ctx) ? 4 : 0;
        for (int i = 0; i <= n; i++) {
            int high = -2000000;
            for (int a = 0; a < 6; a++) {
                const int val = int(z.q_base[a]) + (i ? z.dq[i - 1][a] : 0);
                int curiosity = std::clamp(int(d.d[106]), 0, 48);
                int bias = (z.tries_base & (1 << a)) ? 0 : curiosity * 8;
                int score = (val + bias) * 32 + int((U(r.coin) >> (5 * a)) & 31);
                if (score > high) {
                    response[i] = a + 1;
                    high = score;
                }
            }
        }
        baseDidChange = response[0] != r.a;
    }
    void remember(const Pool &p, int site, int t, int mode, int op = 0) {
        if (site != 36 || first5 || t < mode / 256)
            return;
        still = available = recent = false;
        remainsQuiet = validQuiet = false;
        for (int i = 0; i < CAP; i++)
            if (ref::live(p, i)) {
                const Cell &u = p.c[i];
                if (bt > 0 && u.wrote == bt) {
                    still = true;
                    bool active = ref::firing(u, t + 1, 0);
                    available |= active;
                    remainsQuiet |= originallyQuiet[i];
                    validQuiet |= originallyQuiet[i] && active;
                }
                if (ct > 0 && u.wrote == ct)
                    recent |= ref::firing(u, t + 1, 0);
            }
    }
    void structure(const Pool &p, bool initial) {
        bool altered = false, tags = false;
        int mute = 0;
        for (int i = 0; i < CAP; i++)
            if (ref::live(p, i)) {
                auto &z = p.c[i];
                if (!z.motor)
                    mute++;
                altered |= memcmp(z.r, p.c->r, 6) != 0;
                tags |= z.tag != p.c->tag;
            }
        if (initial) {
            a[SWITCH_E] = p.edges;
            a[SWITCH_N] = p.n;
            a[SWITCH_TAG] = tags;
            a[SWITCH_DIFF] = altered;
            a[SWITCH_MUTE] = mute;
        } else {
            if (p.edges)
                ++a[POST_CONN];
            a[POST_MUTE] += mute;
            if (altered)
                ++a[POST_HETERO];
            if (tags)
                ++a[POST_TAG];
        }
    }
    void append(int flag, bool correct, int address = 0, int move = 0) {
        int epoch = flag / 128 % 8, b = flag / 32 % 2, c = flag / 16 % 2;
        if (epoch != recorded) {
            memset(cnt, 0, sizeof cnt);
            recorded = epoch;
        }
        int i = cnt[c][b]++;
        answers[c][b][i] = int(correct) + 2 * move + 16 * address;
        if (i < cnt[c][1 - b]) {
            a[PAIRS] += 2;
            int former = answers[c][1 - b][i];
            a[GOOD] += correct + former % 2;
            a[BOTH_OK] += correct && former % 2;
            a[SAME_BANK] += former / 16 % 5 == address % 5;
            a[SAME_ADDR] += former / 16 == address;
            a[SPLIT_ACT] += former / 2 % 8 != move;
        }
    }
    void arrival(const Pool &p, const Frame &r, int index, U seed, const DNA &dna) {
        first5 = true;
        a[ARRIVE]++;
        if (!(r.price / 1024 % 2) || !(r.price / 4096 % 2))
            return;
        bool solved = r.lot == 9;
        ++a[ELIG];
        a[HIT] += solved;
        int elapsed = r.t - bt;
        a[TOTAL_DELAY] += elapsed;
        if (a[ELIG] == 1 || a[MIN_DELAY] > elapsed)
            a[MIN_DELAY] = elapsed;
        a[MAX_DELAY] = std::max(a[MAX_DELAY], elapsed);
        a[B_WRITTEN] += farWritten;
        a[B_SOURCE_N] += countFar;
        a[B_QUIET_N] += mutedFar;
        a[B_QUIET_WRITE] += mutedFar > 0;
        a[B_QUIET_STILL] += remainsQuiet;
        a[B_QUIET_FIRE] += validQuiet;
        a[ELIG_BASE_DIFF] += baseDidChange;
        bool viaQuiet = false;
        a[C_WRITTEN] += nearWritten;
        a[B_STILL] += still;
        a[B_FIRE] += available;
        a[C_FIRE] += recent;
        a[EMIT_BOTH] += available && recent;
        int high[2]{}, read[2]{}, hint[2] = {bt, ct}, muted[2]{};
        for (int x = 0; x < 2; x++)
            if (hint[x]) {
                for (int i = 3; i >= 0; --i) {
                    int source = p.c[p.driver].e[i].id;
                    if (r.origin[i] == hint[x]) {
                        read[x] = 1;
                        if (x == 0 && source && originallyQuiet[source - 1])
                            viaQuiet = true;
                        high[x] |= r.signals[i] > 1;
                        if (r.quiet >> i & 1)
                            muted[x] = 1;
                    }
                }
            }
        if (bt + 33 <= r.t) {
            ++a[LONG_ELIG];
            if (farWritten)
                ++a[LONG_WRITTEN];
            if (mutedFar > 0)
                ++a[LONG_QUIET];
            a[LONG_STILL] += remainsQuiet;
            a[LONG_FIRE] += validQuiet;
            a[LONG_READ] += viaQuiet;
            a[LONG_DUAL] += read[0] && read[1] && bt != ct;
            a[LONG_B_STILL] += still;
            a[LONG_B_FIRE] += available;
        }
        a[B_FROM_QUIET] += viaQuiet;
        a[B_LINK] += binding[0];
        a[C_LINK] += binding[1];
        a[B_DIRECT] += read[0];
        a[C_DIRECT] += read[1];
        a[B_SILENT] += muted[0];
        a[C_SILENT] += muted[1];
        int offset = index >> 5;
        U bit = U(1) << (index & 31);
        a[FIFTH0 + offset] |= bit;
        if (solved)
            a[SUCCESS0 + offset] |= bit;
        if (bt != ct && read[0] && read[1]) {
            a[DUAL]++;
            a[DUAL_BASE_DIFF] += baseDidChange;
            a[DUAL_HIT] += solved;
            a[DUAL_BASE] += r.ctx == 0;
            a[BC_QUIET] += muted[0];
            a[BOTH_CODE] += high[0] * high[1];
            if (r.ctx) {
                int codes[4]{}, bins = 0;
                for (int opt = 0; opt < 4; opt++) {
                    int sum = 0;
                    for (int j = 0; j < 4; j++)
                        if (r.signals[j]) {
                            int bit = r.signals[j] - 1;
                            int cue = ((opt & 1) && r.origin[j] == bt)   ? 40
                                      : ((opt & 2) && r.origin[j] == ct) ? 32
                                                                         : 0;
                            if (cue) {
                                auto surf = [&](int point) {
                                    return ((seed | 1u) * point + seed / 131072) % 256;
                                };
                                U tag = static_cast<uint8_t>(dna.d[j + 112]);
                                bit ^= __builtin_parity((surf(cue) ^ surf(cue + 1)) & tag);
                            }
                            sum += bit * (1 + (dna.d[116 + j] & 1));
                        }
                    codes[opt] = sum % 4;
                    bins |= 1 << codes[opt];
                }
                a[DUAL_FAR] += codes[0] != codes[1];
                a[DUAL_NEAR] += codes[0] != codes[2];
                a[DUAL_SEPARABLE] += (codes[0] != codes[1]) && (codes[0] != codes[2]);
                int candidate[4]{};
                for (int v = 0; v < 4; v++)
                    candidate[v] = response[1 + codes[v]];
                a[PREVIEW_ERR] += codes[0] + 1 != r.ctx || candidate[0] != r.a;
                bool x = candidate[1] != r.a, y = candidate[2] != r.a;
                a[DUAL_ACT_B] += x;
                a[DUAL_ACT_C] += y;
                if (x && y) {
                    a[DUAL_ACT_BOTH]++;
                    if (candidate[3] == r.a && candidate[1] == candidate[2])
                        a[DUAL_ACT_XOR]++;
                }
                if (bins == 15) {
                    a[DUAL_MAP4]++;
                    a[DUAL_MAP4_HIT] += solved;
                }
            }
            a[BOTH0 + offset] |= bit;
        }
        a[B_POSTCODE] += high[0];
        a[C_POSTCODE] += high[1];
        a[ELIG_CONTEXT] += r.ctx > 0;
        append(r.price, solved, 5 * p.driver + r.ctx, r.a);
    }
    void add(const Pool &p, const Frame &r, int t, int, int mode, U seed, const DNA &dna) {
        if (!r.t)
            return;
        int lap = t / 56, cut = mode / 256;
        a[TIME] = r.t;
        a[ACT] += r.a > 0;
        if (r.y < 0)
            a[PAIN] -= r.y;
        else
            a[EAT] += r.y;
        a[BILL] += r.pre + r.y - p.cash;
        a[DEAD] = r.died;
        if (r.bound)
            ++a[EDGE];
        if (r.child)
            ++a[NEW];
        int degree = ref::pop(r.mask);
        a[READS] += degree != 0;
        a[MULTI] += degree >= 2;
        if (r.quiet)
            a[SILENT]++;
        a[QWRITE] += r.quietwrite;
        a[CTX_USED] += r.ctx > 0 && r.a > 0;
        a[BOOT_USED] += r.nextval != 0;
        a[MOVE] += r.move;
        a[WIRE] += r.wire;
        a[BUILD] += r.build;
        a[MILK] += r.milk;
        if (r.y < 0)
            a[DAMAGE]++;
        if (r.lot && r.y == 0)
            a[EMPTY_N]++;
        a[PEAK_N] = std::max(a[PEAK_N], int(p.n));
        a[PEAK_E] = std::max(a[PEAK_E], int(p.edges));
        if (r.t == 56)
            stamp(p, a + EARLY0);
        if (lap > 0 && r.child)
            ++a[ANY_MORE];
        if (r.t == cut) {
            stamp(p, a + SWITCH0);
            if (p.cash > 0)
                structure(p, true);
        }
        if ((mode % 256) > 2) {
            if (lap >= 32 && lap <= 47) {
                a[PRE_N] += r.old;
                a[PRE_E] += r.edges;
            } else if (lap > 71) {
                a[END_N] += r.old;
                a[END_E] += r.edges;
                a[TAX_LATE] += r.base;
                if (r.child)
                    ++a[NEW_LATE];
            }
        }
        if (t < cut)
            return;
        if (t == 56 * lap) {
            structure(p, false);
            first4 = first5 = farWritten = nearWritten = false;
            bt = ct = span = freezeRun = passageRun = 0;
            lastReturn = false;
            lastWall = countFar = mutedFar = 0;
            memset(originallyQuiet, 0, sizeof originallyQuiet);
        }
        ++a[POST_LIVE];
        a[POST_RENT_N] += r.old;
        a[POST_RENT_E] += r.edges;
        a[POST_MULTI_CELL] += r.old >= 2;
        a[POST_NEW] += r.child > 0;
        a[POST_WIRE] += r.bound > 0;
        a[POST_CUTCELL] += r.removed > 0;
        a[POST_CUTLINK] += r.snip;
        a[POST_TAX] += r.base + r.move + r.build + r.wire;
        if (!r.a)
            return;
        a[POST_ACT]++;
        a[POST_RESID] += r.residual;
        a[POST_BASE_DIFF] += baseDidChange;
        a[POST_BROAD] += r.broad;
        a[POST_PROTECTED] += r.protected_latch;
        if (r.guarded)
            ++a[POST_GUARD];
        if (r.uncovered)
            ++a[POST_UNCOVER];
        if (r.relaxed > 0)
            ++a[POST_RELAX];
        a[POST_BOUNDED] += r.pain_bound;
        if (r.h == BUMP) {
            if (lastWall != r.a)
                lastStart = t;
            a[POST_WALL_MAX] = std::max(a[POST_WALL_MAX], t - lastStart + 1);
            if (t - lastStart == 55)
                ++a[POST_WALL_56];
        }
        if (lastWall) {
            a[POST_WALL_NEXT]++;
            if (lastWall == r.a)
                a[POST_WALL_RETRY]++;
        }
        lastWall = 0;
        if (r.h == BUMP) {
            a[POST_BUMP]++;
            lastWall = r.a;
        }
        a[POST_SEEN] += bool(r.seen & (r.seen - 1));
        a[POST_READ] += degree > 0;
        a[POST_MULTI] += degree >= 2;
        for (int w = 3; w >= 0; --w)
            if (r.seen & (1 << w)) {
                const int sender = p.c[p.driver].e[w].id - 1;
                int next = sender;
                do {
                    next = (next + 1) % CAP;
                } while (!ref::live(p, next));
                if (p.c[next].tag != p.c[sender].tag) {
                    ++a[TAG_MOVED];
                    break;
                }
            }
        a[POST_QUIET] += r.quiet > 0;
        a[POST_CTX] += r.ctx != 0;
        if (r.nextval)
            ++a[POST_BOOT];
        a[POST_CHANGED] += r.changed != 0;
        a[POST_GAIN] += std::max(0, r.y);
        a[POST_PAIN] -= std::min(0, r.y);
        a[POST_EMPTY] += r.h == EMPTY;
        a[POST_FOOD] += r.h == FOOD;
        a[POST_Q_WRITE] += r.quietwrite;
        a[POST_NONROOT] += p.driver != 0;
        int z = r.start - 1;
        if ((z < 40 && z % 8 == 5) || (r.finish <= 40 && r.finish % 8 == 6))
            ++a[POST_DEAD_ACTIONS];
        if (r.y < 0) {
            const int wave = 1 + r.price / 128 % 8;
            int old = hitRecord[z], slot = (old % 1000) / 10;
            ++a[POST_HARM];
            if (!r.died && r.paidtd >= 2) {
                int now = ref::effective(p.c[p.driver], r.ctx, r.a - 1);
                a[POST_HARM_CREDIT]++;
                a[POST_HARM_UP] += priceBefore < now;
                if (aboveZero && now > priceBefore)
                    ++a[POST_HARM_POS_UP];
                if (r.goal > 0)
                    ++a[POST_HARM_GOAL_POS];
                if (now > 0)
                    ++a[POST_HARM_POS];
            }
            if (beforeVisit) {
                a[POST_HARM_TRIED]++;
                if (aboveZero)
                    a[POST_HARM_GREEDY]++;
            }
            a[POST_HARM_RESID] += baseDidChange;
            if (old / 1000 == wave) {
                ++a[POST_HARM_REPEATED];
                a[POST_HARM_RENEW] += !beforeVisit;
                if (slot == r.work) {
                    ++a[POST_HARM_SAME];
                    if (old % 10 != r.ctx) {
                        a[POST_HARM_CROSS]++;
                        a[POST_HARM_CROSS_TRIED] += beforeVisit;
                        a[POST_HARM_CROSS_RESID] += baseDidChange;
                    }
                }
            }
            hitRecord[z] = wave * 1000 + 10 * r.work + r.ctx;
        }
        if (r.removed == prevNeuron)
            prevNeuron = 0;
        bool same = r.work == prevNeuron && prevBank == r.ctx;
        bool positive = same && !r.home && ref::effective(p.c[prevNeuron - 1], prevBank, prevMove) > 0;
        if (lastReturn) {
            ++a[BACK_NEXT];
            if (r.loop) {
                ++a[POST_LOOP];
                a[LOOP_REUSE] += same;
            }
            if (same)
                ++a[BACK_REUSE];
            a[BACK_ENTRY_POS] += positive;
        }
        if (z < 40 && z % 8 < 2 && r.finish == 8 * (z / 8) + 6) {
            prevNeuron = r.work;
            prevBank = r.ctx;
            prevMove = r.a - 1;
            if (lastReturn) {
                ++a[same ? AGAIN_REUSE : AGAIN_SWITCH];
                if (r.loop) {
                    ++a[LOOP_AGAIN];
                    a[LOOP_SAME_AGAIN] += same;
                }
                if (positive)
                    ++a[AGAIN_POS];
            }
            ++a[POST_ENTER];
            if (lastReturn)
                ++a[POST_AGAIN];
        }
        lastReturn = r.h == REBOUND;
        if (r.h != STALL)
            freezeRun = 0;
        else if (++freezeRun == 10)
            ++a[POST_STAY_RUN];
        if (r.h != STALL || z < 42 || z > 47)
            passageRun = 0;
        else if (++passageRun == 10)
            ++a[POST_HALL_RUN];
        if (r.h == STALL)
            ++a[STALLS];
        if (z == 5 || z == 13 || z == 21 || z == 29 || z == 37) {
            ++a[BACK];
            if (r.h == REBOUND)
                ++a[RETURNED];
            if (r.h == STALL) {
                ++a[STALL_BACK];
                span++;
                if (t % 56 == 55 && span >= 20)
                    ++a[BACK20];
            } else
                span = 0;
        } else
            span = 0;
        if (z > 41 && z < 48) {
            ++a[HALL];
            if (r.h == STALL)
                ++a[HALL_STALL];
        }
        if ((z == 40 || z == 41) && r.h == ADVANCE) {
            ++a[POST_B_DEPART];
            if (r.quietwrite)
                ++a[POST_B_SILENT_FRESH];
            if (r.protected_latch)
                ++a[POST_B_SILENT_DENIED];
            bt = r.t;
            for (int i = 0; i < CAP; i++) {
                const auto &x = p.c[i];
                originallyQuiet[i] = x.wrote == bt && !x.motor;
                if (x.wrote == bt)
                    countFar++;
            }
            mutedFar = r.quietwrite;
            farWritten = countFar != 0;
        }
        if ((z == 32 || z == 33) && r.finish == 37) {
            ct = r.t;
            nearWritten = false;
            for (const Cell &x : p.c)
                if (x.wrote == ct)
                    nearWritten = true;
        }
        if (z == 28 && !first4) {
            first4 = true;
            a[LOCK4]++;
            if (r.lot == 7)
                ++a[LOCK4_OK];
        }
        if (z == 36 && !first5)
            arrival(p, r, lap, seed, dna);
    }
    void finish(const Pool &p, int *out) {
        a[CASH] = p.cash;
        a[LAST_N] = p.n;
        a[LAST_E] = p.edges;
        a[R] = std::max(0, a[EAT] - a[PAIN] - a[BILL]);
        stamp(p, a + FINAL0);
        std::copy_n(a, STRIDE, out);
    }
};
