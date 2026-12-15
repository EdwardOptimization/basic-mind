#include "scalar.h"
#ifdef DEEP
#include "vault_ref.h"
#include "meters_ref.h"
using Map = Interior;
#else
#include "pasture.h"
using Map = Pasture;
constexpr int STRIDE = NMET;
#endif
extern "C" int play(const DNA *pop, const Job *jobs, const U *ids, int num, int groups, int seats,
                    int length, int *result, Frame *events, Pool *states) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < groups; i++) {
        const Job &j = jobs[i];
        Pool p[6]{};
        Map land[6]{};
#ifdef DEEP
        Ledger meters[6]{};
#endif
        U seed = key8(j.id);
        int stock[6]{};
        for (int s = 0; s < seats; s++)
            ref::birth(p[s]);
        for (int t = 0; t < length; t++) {
            Frame rows[6]{};
            int alive = 0;
            for (int s = 0; s < seats; s++) {
                if (t % Map::WIDTH == 0) {
                    stock[s] = 0;
                    land[s].open(j, seed, t / Map::WIDTH);
                }
                if (p[s].cash <= 0)
                    continue;
                ++alive;
                Frame &r = rows[s];
#ifdef DEEP
                meters[s].remember(p[s], land[s].x, t, j.mode, mode8(j, s, t, ids[i * seats + s]));
#endif
                land[s].see(r);
                U code = ids[i * seats + s];
                int flags = mode8(j, s, t, code);
                ref::begin(p[s], pop[code & 65535], rand8(seed, t, 30 + s), flags, r);
                if(r.a) {
                    land[s].measure(r);
                    r.move=r.traction;
                    r.a=ref::debit(p[s],r,r.move,4);
                }
#ifdef DEEP
                if (r.a && t >= (j.mode >> 8))
                    meters[s].preview(p[s], r, pop[code & 65535]);
#endif
                if (r.a)
                    land[s].act(r);
            }
            if (!events && !alive)
                break;
            for (int s = 0; s < seats; s++) {
                Frame &r = rows[s];
                if (!r.lot)
                    continue;
                int found = 0;
                for (int k = 0; k < seats; k++)
                    if ((!j.priv || s == k) && rows[k].lot == r.lot)
                        found++;
                r.tie = found;
                if (stock[j.priv ? s : 0] & (1 << (r.lot - 1)))
                    r.h = EMPTY;
                else {
                    r.h = FOOD;
                    r.y = r.claim / found;
                }
            }
            for (int s = 0; s < seats; s++)
                if (rows[s].lot)
                    stock[j.priv ? s : 0] |= 1 << (rows[s].lot - 1);
            for (int s = 0; s < seats; s++) {
                int n = i * seats + s;
                auto &r = rows[s];
                U code = ids[n];
                r.home = r.a && (land[s].done || t % Map::WIDTH == Map::WIDTH - 1);
                ref::learn(p[s], pop[code & 65535], mode8(j, s, t, code), r);
                if (r.t) {
                    r.empty = stock[j.priv ? s : 0];
                    r.finish = !land[s].done;
                    r.post = p[s].cash;
                }
#ifdef DEEP
                meters[s].add(p[s], r, t, j.when, j.mode, seed, pop[code & 65535]);
#else
                int *a = result + size_t(n) * STRIDE;
                if (r.t)
                    ++a[TIME];
                if (r.a)
                    ++a[ACT];
                if (r.y > 0)
                    a[EAT] += r.y;
                else
                    a[PAIN] -= r.y;
                a[BILL] += r.cost;
                a[DEAD] += r.died != 0;
                if (r.child)
                    ++a[NEW];
                if (r.bound)
                    ++a[EDGE];
                if (r.mask)
                    ++a[READS];
                a[MULTI] += __builtin_popcount(r.mask) > 1;
                a[SILENT] += bool(r.quiet);
                a[QWRITE] += r.quietwrite;
                a[CTX_USED] += r.a && r.ctx;
                a[BOOT_USED] += r.nextval != 0;
#endif
                if (events) {
                    size_t q = size_t(t) * groups * seats + n;
                    events[q] = r;
                    states[q] = p[s];
                }
            }
        }
        for (int s = 0; s < seats; s++) {
            int *q = result + size_t(i * seats + s) * STRIDE;
#ifdef DEEP
            meters[s].finish(p[s], q);
#else
            if (p[s].cash > START)
                *q = p[s].cash - START;
#endif
        }
    }
    return 0;
}
