// Portable 64-bit receipt decoder. This translation unit needs no simulator,
// score tables, actor implementation, images or ledger headers.
#include <cstdint>
#include <algorithm>
#include <array>
namespace decode126 {
using U = std::uint32_t;
struct Counters {
    // Keep these entirely independent of the 18 x 80 observation layout.
    int wealth, dividend, living, ticks, moves, harm, gain, life, read, muscle, growth, rent, bytes;
    int post_moves, post_zero, post_lead, post_shrink, post_reads, post_wakes;
    int pre_bytes, last_bytes, last_cost, post_harm, post_muscle, post_food;
    int denied, empty, hungry, ready, real, crafted, post_revised, post_correct, after_eligible;
};
static_assert(sizeof(Counters) == 34 * sizeof(int));
struct Damage {
    int line, index, tick;
};
#define CHECK(v)                                                                                               \
    do {                                                                                                       \
        if (!(v))                                                                                              \
            throw Damage{__LINE__, i, t};                                                                      \
    } while (false)
void derive(int i, const U *stream, const U *seat, int end, Counters &h) {
    const int branch = int(seat[7]) * 6;
    const int leg = int(seat[8]);
    int capital = 32768;
    h = {};
    bool ceased = false;
    for (int t = 0; t < end; t++) {
        U a = stream[t * 2], b = stream[t * 2 + 1];
        if (ceased) {
            CHECK(!a && !b);
            continue;
        }
        const int ymap[7] = {0, 20, 32, 48, 72, -48, -192};
        int m = a & 7, lead = (a >> 3) & 7, index = (a >> 6) & 7, death = (a >> 19) & 7;
        CHECK(index < 7 && death <= 5 && m <= 6 && lead <= 5);
        int reward = ymap[index];
        bool entitled = a & 512, sampled = m > 0, prune = (a >> 24) & 1;
        int investigations = (a >> 17) & 3;
        int created = (a >> 22) & 1, parents = (b >> 24) & 3;
        int movement = (b >> 26) & 3;
        int bytes = b & 511, active = (b >> 9) & 31, idle = (b >> 14) & 31, bank = (b >> 19) & 31;
        CHECK(active + idle <= 16 && bank <= 16 && bytes <= (leg == 3 ? 264 : 464));
        CHECK(investigations <= 2 && movement < 3 && parents <= 2);
        CHECK(!reward || (sampled && (t & 1)));
        CHECK(reward <= 0 || entitled);
        CHECK(!entitled || (m > 1 && (t & 1) && reward >= 0));
        if (leg != 2 && leg != 3) {
            if ((a >> 30) & 1)
                CHECK((b >> 28) & 3);
            if (a >> 31)
                CHECK((a >> 30) & 1);
            if (sampled)
                CHECK(bool(a >> 31) == (m != lead + 1));
        }
        int tax = active * 4 + idle + bank, production = 128 * created + 32 * parents,
            thinking = 6 * investigations;
        int action = movement == 0 ? 0 : movement == 1 ? 24 : 80;
        int stop = 0;
        capital -= tax + 40;
        if (capital <= 0) {
            stop = 1;
            CHECK(!production);
        }
        capital -= production;
        if (!stop && capital <= 0)
            stop = 2;
        CHECK(!stop || !thinking);
        capital -= thinking;
        if (!stop && capital <= 0)
            stop = 3;
        CHECK((action == 0) == bool(stop));
        capital -= action;
        if (!stop && capital <= 0)
            stop = 4;
        CHECK(sampled == !stop);
        if (sampled)
            CHECK((m == 1) == (action == 24));
        capital += 64 * reward;
        if (!stop && capital <= 0)
            stop = 5;
        CHECK(death == stop);
        ceased = stop != 0;
        h.ticks++;
        h.moves += sampled;
        h.harm -= std::min(0, reward) * 64;
        h.gain += std::max(0, reward) * 64;
        h.life += 40;
        h.growth += production;
        h.muscle += action;
        h.read += thinking;
        h.rent += tax;
        h.bytes += bytes;
        h.denied += entitled && !reward;
        h.empty += sampled && m == 1;
        h.hungry += sampled && !lead;
        h.ready += ((a >> 30) & 1u);
        h.real += (a >> 31);
        h.crafted += created;
        if (t >= branch) {
            h.post_moves += sampled;
            h.post_zero += sampled && m == 1;
            h.post_lead += sampled && !lead;
            h.post_shrink += prune;
            h.post_reads += investigations;
            h.post_wakes += (a >> 25) & 1;
            h.post_harm -= std::min(0, reward) * 64;
            h.post_muscle += action;
            h.post_food += std::max(0, reward) * 64;
            h.post_revised += a >> 31;
            h.post_correct += bool(t % 6 == 1 && entitled);
            h.after_eligible += bool(t % 6 == 5 && entitled);
        } else if (t >= branch - 128 * 6)
            h.pre_bytes += bytes;
        if (t >= end - 256 * 6) {
            h.last_bytes += bytes;
            h.last_cost += tax + production;
        }
    }
    h.wealth = capital;
    h.dividend = ceased ? 0 : std::max(0, capital - 32768);
    h.living = !ceased;
}
extern "C" int decode(const U *stream, const U *contract, int n, int end, Counters *out, int *fail) {
    int bad = 0;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        try {
            derive(i, stream + std::size_t(i) * end * 2, contract + i * 12, end, out[i]);
        } catch (Damage e) {
#pragma omp critical
            {
                if (!bad) {
                    fail[0] = e.line;
                    fail[1] = e.index;
                    fail[2] = e.tick;
                }
                bad++;
            }
        }
    }
    return bad;
}
} // namespace decode126
