#pragma once
#include "mirror.h"
#include <omp.h>
namespace mg6::audit {
inline void statistics(Summary &row, const int *e, int part) {
    auto *s = row.a;
    if (!e[TIME])
        return;
    s[TICKS]++;
    if (e[ACT])
        s[STEPS]++;
    s[SLEEP] += e[NAP] != 0;
    s[BASAL] += 96;
    s[RENT] += 4 * e[COUNT0] + e[EDGES0];
    s[MOTION] += e[DRIVE];
    s[THINK] += 8 * e[READS];
    s[BUILD] += ((e[BABY] || (e[DIED] == 2 && !e[BINDCOST])) ? 480 : 0) + e[BINDCOST];
    s[PAID] += e[CHARGE] + e[BINDCOST];
    s[SUBSIDY] += e[EMBRYO];
    if (e[NET] > 0) {
        s[FOOD] += e[NET];
        s[MEALS]++;
    }
    if (e[NET] < 0) {
        s[PAIN] -= e[NET];
        s[WOUNDS]++;
    }
    if (e[LOT]) {
        ++s[PLATES];
        s[DEPLETED] += e[NATIVE] == EMPTY;
        s[CROWD] += e[TIES] > 1 && e[NET] > 0;
        s[WAIT] += part;
        s[BONUS] += e[CLAIM];
        s[LAG] += e[CLAIM] - e[NET];
        s[RICH] += e[LOT] % 2;
    }
    if (e[DIED])
        s[DEAD] = e[DIED];
    s[MAXCOUNT] = max({s[MAXCOUNT], e[COUNT0], e[COUNT1]});
    s[MITOSIS] += bool(e[BABY]);
    s[PRUNED] += bool(e[RECYCLE]);
    s[SISTERS] += e[MOTHER] < 0;
    s[WAKEN] += bool(e[WOKE]);
    s[JOIN] += bool(e[HOOK]);
    s[CALLS] += bool(e[MESSAGE]);
    s[PASS] += bool(e[TRACEBACK]);
    s[PREVIEWS] += bool(e[READSET]);
    s[QUERIES] += e[READS];
    if (e[ACT]) {
        s[REVISE] += e[BEFORE] + 1 != e[ACT];
        s[ZERO] += e[ACT] == 1;
    }
    s[HADLINK] += e[EXISTING];
    s[NATURALFIT] += e[UNSHIFTED];
    s[ATTACH] += e[INTEGER];
    s[LATEWRITE] += e[INTEGER] * e[LATE];
    if (e[TIME] == 129)
        s[UNUSED] = e[Y0];
    s[MAXEDGES] = max({s[MAXEDGES], e[EDGES0], e[EDGES1]});
    s[LEASE] += e[EDGES0];
    s[INSTALL] += e[BINDCOST];
    int snips = __builtin_popcount(U(e[SNIP]));
    s[SEVER] += snips;
    s[INCIDENT] += e[DROPPED];
    s[RX] += bool(e[SPINE]);
    s[MOVED] += e[BEFORE] != e[FIRSTPICK];
    s[HOPS] += e[HEIGHT] > 1;
    s[DEPTH] = max(s[DEPTH], e[HEIGHT]);
    s[MATCHES] += bool(e[ORIGIN]);
    s[BOUND] += bool(e[CONTACT]);
    s[MULTI] += e[INBOUND] + bool(e[HOOK]) > 1;
    s[PUMP] += e[POTENT];
    s[FADE] += e[WEAK];
    s[MODIFIED] += bool(e[SYNDELTA]);
    s[SWAPS] += e[TAG] != e[TRUE_TAG];
    s[INFLUENCE] += bool(e[DENDRITE]);
    s[RETURNED] += bool(e[REWIRED]);
    s[HASGROW] += bool(e[GROW]);
    s[ALTERED] += e[CLAMPED];
    s[RECODE] += e[MUTED];
    if (e[SPINE]) {
        s[HELD20] += e[SOURCE_GAP] >= 21;
        s[DELAY20] += e[INPUT_GAP] >= 21;
        s[NEAR] += e[SOURCE_GAP] < 2;
    }
    s[BG_WRITES] += bool(e[BACKGROUND]);
    s[BG_DELAY] += e[RELAY_AGE] >= 21;
    if (e[INGRESS])
        s[LATCH] += e[CARRIER_AGE] >= 9;
    s[OUTWARD] += e[WRITTEN];
    s[DEVELOPMENT] += e[LOCAL_DIFF];
    s[FACET] += e[OLD_FATE] != e[NEW_FATE];
    s[DRIFT] += e[REGULATED];
    s[OLDLINK] += bool(e[CONTACT]) - bool(e[HOOK]);
    s[CHEMFAIL] += bool(e[ORIGIN]) - bool(e[CONTACT]);
    if (e[ACT])
        s[OVERTURN] += e[BEFORE] != e[FIRSTPICK];
    s[TOTALCODE] += e[VIRTUAL];
    assert(e[EDGES1] == e[EDGES0] + bool(e[HOOK]) - e[DROPPED] - snips);
    assert(!(e[READSET] & ~e[POSSIBLE]));
    assert(e[OUT] != EMPTY || (!e[NET] && !e[INTEGER]));
    s[DIGEST] = int((2654435769u * U(s[DIGEST]) + U(e[END])) ^ (2047u * e[ACT] + U(e[TRAIL]) + U(e[SEALED])));
}
template <class Field>
void match(const DNA *bank, const Short *group, const World &w, Change ch, int seats, int span,
           Summary *score, Frame *events, Byte *pools, int stride, int every) {
    Animal actors[6];
    Field terrain[6]{};
    int treatment[6]{}, single[6]{};
    bool separate = ch.individual % 2 != 0;
    for (int j = 0; j < seats; j++) {
        for (int k = 0; k < 4; k++) {
            constexpr int switches[] = {1, 256, 8, 4096};
            if ((U(ch.individual) >> (8 + j + k * 6)) % 2)
                single[j] |= switches[k];
        }
        if (U(ch.individual) & (2u << j))
            single[j] |= 2048;
        if (ch.role < 0 || j == ch.role)
            treatment[j] = ch.cut;
        if (treatment[j] & 128)
            actors[j].reserve = 0;
    }
    int stock = 0, personal[6]{};
    for (int t = 0; t < span; t++) {
        int position = t % Field::interval;
        Frame local[6]{};
        int counts[16]{}, offered[16]{}, taken[16]{};
        int after = stock, claims[16]{};
        if (!position)
            std::fill_n(personal, 6, 0);
        if (!position)
            stock = after = 0;
        bool any = false;
        for (int j = 0; j < seats; j++) {
            auto &land = terrain[j];
            auto &a = actors[j];
            if (!position)
                land.reset(w, t / Field::interval);
            if (a.money <= 0)
                continue;
            any = true;
            int *f = local[j].a;
            if (!a.clock(f))
                continue;
            a.fold(bank[group[j]], single[j] | (t < ch.when ? 0 : treatment[j]), f);
            f[STARTNODE] = 1 + land.site;
            f[FLAG0] = land.trace();
            if (land.site < 0)
                f[NAP] = 1;
            else {
                a.sense(bank[group[j]], land.surface(w), randomAt(offsetSeed(w), t, j + 20),
                        single[j] | (t < ch.when ? 0 : treatment[j]), f);
                if (f[ACT])
                    land.walk(w, f[ACT] - 1, f);
            }
            f[STOPNODE] = 1 + land.site;
            f[FLAG1] = land.trace();
            int food = f[LOT];
            if (food) {
                assert(food < 16 && f[CLAIM] > 0 && (!offered[food] || offered[food] == f[CLAIM]));
                offered[food] = f[CLAIM];
                counts[food]++;
                if (!separate)
                    after |= 1 << (food - 1);
            }
        }
        if (!events && !any)
            break;
        for (int j = 0; j < seats; j++) {
            auto &a = actors[j];
            auto &land = terrain[j];
            int *f = local[j].a;
            if (f[TIME]) {
                f[AVAILABLE] = separate ? personal[j] : stock;
                if (separate && f[LOT])
                    personal[j] |= 1 << (f[LOT] - 1);
                f[SEALED] = separate ? personal[j] : after;
                if (f[ACT]) {
                    if (int plate = f[LOT]) {
                        f[TIES] = separate ? 1 : counts[plate];
                        if ((f[AVAILABLE] >> (plate - 1)) % 2) {
                            f[LATE] = 1;
                            f[NATIVE] = EMPTY;
                        } else {
                            f[NATIVE] = MEAL;
                            f[STOCK] = offered[plate];
                            f[NET] = offered[plate] / f[TIES];
                            taken[plate] += f[NET];
                            ++claims[plate];
                        }
                    }
                    int observation = f[NATIVE];
                    if (observation == EMPTY && t >= ch.when && (treatment[j] & 64))
                        observation = REBOUND;
                    a.hear(observation, f[NET], land.site < 0 ? -1 : land.surface(w),
                           single[j] | (t < ch.when ? 0 : treatment[j]), f);
                }
                a.conclude(position == Field::interval - 1, f);
                statistics(score[j], f, position);
            }
            if (events)
                events[size_t(t) * stride + j] = local[j];
            if (pools && (t + 1) % every == 0) {
                Byte *dest = pools + (size_t(t / every) * stride + j) * sizeof(Tissue);
                a.dump(dest);
                if (position == Field::interval - 1 || f[BABY] || f[WOKE] || f[RECYCLE])
                    a.check();
            }
        }
        for (int k = 1; k < 16; k++) {
            if (counts[k])
                assert(taken[k] ==
                       (separate ? claims[k] * offered[k] : ((stock >> (k - 1)) % 2 ? 0 : offered[k])));
        }
        stock = after;
    }
    for (int j = 0; j < seats; j++) {
        auto s = score[j].a;
        actors[j].check();
        s[FINALCOUNT] = actors[j].body;
        s[LASTEDGES] = actors[j].contacts;
        assert(s[LASTEDGES] == s[JOIN] - s[SEVER] - s[INCIDENT]);
        s[ENERGY] = actors[j].money;
        int cost = s[BASAL] + s[RENT] + s[PAID] + s[MOTION] + s[THINK] + s[PAIN];
        s[SURPLUS] = s[ENERGY] > 0 ? max(0, s[FOOD] - cost) : 0;
        assert(s[ENERGY] == 288000 + s[FOOD] - cost && s[BUILD] == s[PAID] + s[SUBSIDY] &&
               s[FINALCOUNT] == 1 + s[MITOSIS] - s[PRUNED]);
    }
}
static int lastThreads = 0;
extern "C" int play(const DNA *bank, const Short *ids, const World *w, const Change *ch, int genes, int n,
                    int seats, int span, Summary *out, Frame *frames, Byte *snap, int every) {
    (void)genes;
    int stride = n * seats;
    std::fill_n(out, stride, Summary{});
    int threads = 1;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
#pragma omp for schedule(dynamic, 2)
        for (int i = 0; i < n; i++) {
            int start = i * seats;
            match<Landscape>(bank, ids + start, w[i], ch[i], seats, span, out + start,
                             frames ? frames + start : nullptr,
                             snap ? snap + size_t(start) * sizeof(Tissue) : nullptr, stride, every);
        }
    }
    lastThreads = threads;
    return 0;
}
extern "C" int team() { return lastThreads; }
} // namespace mg6::audit
