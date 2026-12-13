#include "records.h"
namespace check3 {
struct TwoTouches {
    int origin, face, weather, quota;
    void draw(const Scene &s, int u) {
        origin = random(s.seed, u, 80) % s.total;
        weather = (s.mode >= 2) ? ((u + s.offset) / 52) & 1 : 0;
        if (u >= 160 && s.mode >= 6)
            weather = 2;
        if (s.fixed)
            weather = int(s.fixed) - 1;
        quota = weather == 1 ? 32 : 48;
    }
    Sense read(const Scene &s, int t) const {
        int feature = (t % 2) ? 2 + face : origin % 4;
        int region = (t % 2) ? 2 + face % 3 : origin / 4;
        return read_surface(s, t, feature, region, damaged(s, weather == 1));
    }
    void advance(const Scene &s, int first) {
        face = 5;
        if (first)
            face = (random(s.seed, origin, 83) % 5 + first - 1) % 5;
    }
    int bid(const Scene &s, int m) const {
        if (face == 5 || m == 0)
            return 0;
        if (weather == 2)
            return 48;
        int terrain = (random(s.seed, 0, 86) % 5 + 2 * weather + face) % 5;
        int choice = (random(s.seed, face, 87) % 5 + (s.mode > 3 ? weather : 0) + m - 1) % 5;
        if (!s.mode) {
            if (choice <= 2 && terrain <= 2)
                return quota;
            if (terrain == 3 && choice < 2)
                return 12;
            return 0;
        }
        if (terrain == 4)
            return choice < (s.mode > 3 ? 4 : 2) ? -48 : 0;
        if ((s.mode & 3) == I(terrain) && choice == 4)
            return -48;
        if (terrain == 2 && choice < 2)
            return weather == 1 ? 8 : 16;
        return (terrain < 2 && choice <= int(s.mode & 1)) ? quota : 0;
    }
};
extern "C" int play(const DNA *pop, const uint16_t *index, const Scene *s, int size, int w, int p, int time,
                    int solo, int cut, int branch, Book *stats, Frame *trace) {
#pragma omp parallel for schedule(dynamic, 12)
    for (int row = 0; row < w * p; row += 4) {
        Individual body[4]{};
        I hash[4]{123, 123, 123, 123};
        TwoTouches stage[4]{};
        const Scene &env = s[row / p];
        for (int j = 0; j < 4; j++) {
            assert(index[row + j] < size);
            body[j].energy = 32768;
            stats[row + j] = Book{};
        }
        for (int t = 0; t < time; t++) {
            int mode = t < branch ? 0 : cut;
            Entry items[4]{};
            bool any = false;
            for (int j = 0; j < 4; j++) {
                auto &a = body[j];
                auto &e = items[j];
                if (a.energy <= 0)
                    continue;
                any = true;
                e.rent(a);
                if (e.stop)
                    continue;
                if (t % 2 == 0)
                    stage[j].draw(env, t / 2);
                e.execute(a, pop[index[row + j]], stage[j].read(env, t), random(env.rng, t, j + 130), mode);
                if (!e.action)
                    continue;
                if (t % 2 == 0)
                    stage[j].advance(env, e.action - 1);
                else
                    e.demand = stage[j].bid(env, e.action - 1);
            }
            if (!any)
                break;
            if (t % 2) {
                int sold = 0;
                int first = random(env.seed, t / 2, 89) % 4;
                for (int r = 0; r < 4; r++) {
                    int j = (first + r) % 4;
                    Entry &e = items[j];
                    if (!e.action)
                        continue;
                    e.position = r;
                    e.cap = stage[j].quota;
                    e.already = solo ? 0 : sold;
                    int grant = min(e.cap - e.already, e.demand);
                    if (grant > 0 && !solo)
                        sold += grant;
                    assert(sold <= e.cap);
                    e.outcome(body[j], pop[index[row + j]], grant, mode);
                }
            }
            for (int j = 0; j < 4; j++)
                if (items[j].origin)
                    items[j].log(body[j], t, hash[j], stats[row + j],
                                 trace ? trace + size_t(row + j) * time : nullptr);
        }
        for (int j = 0; j < 4; j++)
            conclude(body[j], stats[row + j], hash[j], time);
    }
    return 0;
}
} // namespace check3
