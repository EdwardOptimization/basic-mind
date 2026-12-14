// Contact-only witness: no controller, surface generator, opponent or score imports.
// A wider integer bank rebuilt independently from receipts. Each selected action and
// each shared visit bit is checked before applying that action's feedback.
#include "wire.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
namespace {
int rnd(int x, int n) {
    int y = std::abs(x);
    return (x < 0 ? -1 : 1) * (y / n + (2 * (y % n) >= n));
}
struct Book {
    int v[5][6], used;
    int at(int bank, int move) const { return v[0][move] + (bank ? v[bank][move] : 0); }
    int bid(const DNA &d, int c, int a, U coin) const {
        int q = at(c, a), extra = std::max<int>(0, d.d[106]);
        int appeal = (used & (1 << a)) ? 0 : extra * 8;
        return (q + appeal) * 32 + int(coin / (1u << (5 * a)) % 32);
    }
    int choice(const DNA &d, int c, U coin) const {
        int x = 0;
        for (int j = 1; j < 6; j++)
            if (bid(d, c, j, coin) > bid(d, c, x, coin))
                x = j;
        return x;
    }
    // Independently increase exactly one physical valuation. Solve for the
    // maximal feasible step in wide coordinates, without using the two controllers.
    int homeostasis(const DNA &dna, const Frame &e) {
        int rate = std::clamp(48 + int(dna.d[111]), 0, 96);
        int cand[5]{};
        for (int j = 0, idx = 0; j < 6; j++)
            if (j + 1 != e.a)
                cand[idx++] = j;
        int a = cand[U(e.coin) % 5], c = e.ctx;
        int before = at(c, a);
        if (before >= 0 || !rate)
            return 0;
        int nominal = (-before * rate + 255) / 256;
        if (!c) {
            v[0][a] += nominal;
            return nominal;
        }
        int lo = 0, hi = (nominal + 3) / 4;
        while (lo < hi) {
            int amt = (lo + hi + 1) / 2;
            bool allowed = before + 4 * amt <= 0 && v[0][a] + amt <= 32767;
            for (int r = 1; r <= 4; r++)
                allowed &= std::abs(v[r][a] + amt * (r == c ? 3 : -1)) <= 16383;
            if (allowed)
                lo = amt;
            else
                hi = amt - 1;
        }
        v[0][a] += lo;
        for (int r = 1; r <= 4; ++r)
            v[r][a] += (r == c ? 3 : -1) * lo;
        return at(c, a) - before;
    }
    int change(int c, int a, int by) {
        int start = at(c, a), r = 0;
        if (c && by) {
            const int sign = by < 0 ? -1 : 1;
            int far = sign * start;
            for (int i = 1; i <= 4; i++)
                far = std::max(far, sign * at(i, a));
            int excess = std::max(0, sign * (start + by) - far);
            int wanted = std::abs(by) - std::min(std::abs(by) / 3, excess);
            r = sign * ((wanted + 2) / 4);
            // Binary search over the feasible clipping interval, independent of
            // the analytic clipping logic in either rollout implementation.
            int l = 0, h = std::abs(r);
            while (l < h) {
                int m = (l + h + 1) / 2, mag = 0;
                for (int i = 1; i <= 4; i++)
                    mag = std::max(mag, std::abs(v[i][a] + (i == c ? 3 : -1) * sign * m));
                if (mag <= 16383)
                    l = m;
                else
                    h = m - 1;
            }
            r = sign * l;
            for (int i = 1; i <= 4; i++)
                v[i][a] += (i == c ? 3 : -1) * r;
        }
        v[0][a] = std::clamp(v[0][a] + by - 3 * r, -32767, 32767);
        return at(c, a) - start;
    }
    bool equal(const Cell &z) const {
        if (z.tries_base != used)
            return false;
        for (int a = 0; a < 6; a++) {
            if (v[0][a] != z.q_base[a])
                return false;
            int sum = 0;
            for (int c = 1; c <= 4; c++) {
                if (z.dq[c - 1][a] != v[c][a])
                    return false;
                sum += v[c][a];
            }
            if (sum)
                return false;
        }
        return true;
    }
};
struct Trace {
    int i, c, a, x, prior, net, surface;
};
} // namespace
extern "C" int check(const DNA *d, const Frame *events, const Pool *history, int n, int64_t *cnt,
                     int *steps) {
    Book q[CAP]{};
    Trace debt{}, back{};
    bool pending = false, confirmed = false;
    int rate = std::clamp(11 + d->d[109] / 5, 1, 16), discount = std::clamp(44 + d->d[107], 0, 63);
    for (int t = 0; t < n; t++) {
        const Frame &f = events[t];
        const Pool &p = history[t];
        if (!f.t) {
            if (!t || history[t - 1].cash > 0 || std::memcmp(&p, &history[t - 1], sizeof(Pool)))
                return 1;
            continue;
        }
        if (f.t != t + 1 || p.cash != f.post || f.pre + f.y - f.post != f.cost ||
            f.pre != (t ? history[t - 1].cash : START))
            return 2;
        if (f.base + f.move + f.build + f.wire != f.cost || f.base != 96 + 4 * f.old + f.edges)
            return 3;
        cnt[0]++;
        int booked = 0, goal = 0, paid = 0, v = 0;
        bool loop = confirmed && f.died != 1 && f.x == back.surface;
        confirmed = false;
        if (loop != bool(f.loop))
            return 4;
        int *row = steps + 24 * t;
        if (loop) {
            if (back.net >= 0 || f.h == NIL && !f.died)
                return 5;
            Book &e = q[back.i];
            int target = std::clamp(std::min(back.prior, 0) + rnd(back.net, 8), -32767, 0);
            int interim = e.at(back.c, back.a);
            booked += e.change(back.c, back.a, target - interim);
            cnt[8]++;
            row[0] = 1;
            row[1] = back.i;
            row[2] = back.c;
            row[3] = back.a;
            row[4] = back.prior;
            row[5] = interim;
            row[6] = back.net;
            row[7] = target;
            row[8] = e.at(back.c, back.a);
            row[9] = e.v[0][back.a];
            row[10] = events[t - 1].nextval;
        }
        if (f.removed) {
            if (pending && f.removed == debt.i + 1)
                return 6;
            q[f.removed - 1] = Book{};
        }
        int i = f.work - 1, c = f.ctx, a = f.a - 1;
        auto write = [&](Trace &u, int predictor) {
            goal = std::clamp(rnd(8 * u.net + discount * predictor, 64), -32767, 32767);
            u.prior = q[u.i].at(u.c, u.a);
            int err = goal - u.prior, inc = rnd(err * rate, 16);
            if (!inc && err)
                inc = err < 0 ? -1 : 1;
            if (u.x == HARM)
                inc = err;
            if (u.x == BUMP || u.x == REBOUND)
                inc = std::max(-32767, std::min(0, u.prior) + goal) - u.prior;
            booked += q[u.i].change(u.c, u.a, inc);
        };
        if (pending && (f.a || f.died == 4)) {
            if (f.a) {
                for (int j = 1; j <= 5; j++)
                    v = j == 1 ? q[i].at(c, j) : std::max(v, q[i].at(c, j));
            } else
                v = f.nextval; // fatal motion charge, destination not exported
            write(debt, v);
            cnt[3]++;
            if (discount && v)
                cnt[4]++;
            pending = false;
            paid = 1;
        }
        if (f.nextval != (discount ? v : 0))
            return 7;
        if (f.a) {
            cnt[1]++;
            cnt[2] += bool(c);
            if (!p.c[i].motor || !(p.alive & (1u << i)))
                return 8;
            int code = 0;
            for (int j = 0; j < 4; j++)
                if (f.mask & (1 << j)) {
                    int source = f.origin[j] - 1;
                    if (source < 0 || source >= t || events[source].x <= 0)
                        return 9;
                    int x = events[source].x - 1;
                    int bit = 0;
                    for (int k = 0; k < 8; k++)
                        if (x & (1 << k))
                            bit ^= (B(d->d[j + 112]) >> k) & 1;
                    if (f.signals[j] != bit + 1)
                        return 10;
                    code += bit * (1 + (B(d->d[j + 116]) % 2));
                }
            if (c != (f.mask ? code % 4 + 1 : 0))
                return 11;
            Book &x = q[i];
            int changes = 0;
            for (int j = 0; j < 6; j++)
                changes += x.at(c, j) != x.v[0][j];
            if (bool(changes) != bool(f.residual))
                return 12;
            if (x.choice(*d, c, U(f.coin)) != a)
                return 13;
            cnt[11] += x.choice(*d, 0, U(f.coin)) != a;
            if (loop) {
                row[11] = i;
                row[12] = c;
                row[13] = a;
                row[14] = back.i == i && back.c == c && f.removed != i + 1;
                row[15] = a == back.a;
                row[16] = x.at(c, back.a);
                row[17] = x.used;
                row[18] = x.bid(*d, c, back.a, U(f.coin));
                row[19] = -2000000;
                for (int j = 0; j < 6; j++)
                    if (j != back.a)
                        row[19] = std::max(row[19], x.bid(*d, c, j, U(f.coin)));
                row[20] = x.at(c, a);
                row[21] = x.v[0][a];
                row[22] = f.x - 1;
                row[23] = f.h;
            }
            if (f.died != 5) {
                if ((x.used >> a) & 1)
                    cnt[10]++;
                x.used |= 1 << a;
                if (f.h == REBOUND && paid && debt.x == ADVANCE && !f.home) {
                    confirmed = true;
                    back = debt;
                    back.net += f.post - f.pre;
                }
                if (f.h == EMPTY)
                    cnt[5]++;
                else {
                    Trace now{i, c, a, f.h, 0, f.post - f.pre, f.x};
                    if (x.homeostasis(*d, f) != f.relaxed)
                        return 19;
                    if (f.pain_bound != (f.h == HARM))
                        return 20;
                    if (f.home || f.h == BUMP || f.h == REBOUND || f.h == HARM) {
                        write(now, 0);
                        paid |= 2;
                        cnt[6]++;
                        cnt[7] += f.h == BUMP || f.h == REBOUND;
                    } else {
                        pending = true;
                        debt = now;
                    }
                }
            }
        }
        if (f.paidtd != paid || f.goal != goal || f.changed != booked)
            return 14;
        if (bool(p.pending) != pending)
            return 15;
        if (pending &&
            (p.driver != debt.i || p.delta != debt.net || p.prior_ctx != debt.c || p.prior_a != debt.a))
            return 16;
        if (!f.died && (p.probe == 2) != confirmed)
            return 17;
        for (int j = 0; j < CAP; j++) {
            if (!q[j].equal(p.c[j]))
                return 18;
            cnt[9]++;
        }
    }
    return 0;
}
