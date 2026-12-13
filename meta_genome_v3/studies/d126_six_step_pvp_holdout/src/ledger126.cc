// D126 third party ledger. No interface to any body or environment.
// Reads the sealed event schema and the seat contract, never a score suggestion.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <array>
namespace receipts {
using I = std::uint32_t;
using Tick = std::array<I, 48>;
using Cut = std::array<std::uint8_t, 968>;
using Birth = std::array<int, 48>;
using Card = std::array<I, 12>;
using Account = std::array<int, 80>;
using Record = std::array<Account, 18>;
using std::max;
using std::min;
struct Refuse {
    int line, birth, t;
};
#define PROVE(x)                                                                                               \
    do {                                                                                                       \
        if (!(x))                                                                                              \
            throw Refuse{__LINE__, i, t};                                                                      \
    } while (false)
inline int byte(I n, int k = 0) {
    return int(n >> (k * 8)) & 255;
}
inline int lo(I n) {
    return int(n & 65535);
}
inline int hi(I n) {
    return int(n >> 16);
}
inline int result(I n) {
    return int(int16_t(n >> 16));
}
inline I shuffle(I z) {
    z = I(0x7feb352d) * (z ^ (z >> 16));
    z = I(0x846ca68b) * (z ^ (z >> 15));
    return z ^ (z >> 16);
}
inline I draw(I key, int t, int c) {
    return shuffle(key + I(t) * I(0x9e3779b9) + I(c) * I(0x6c8e9cf5));
}
inline int reference(int panel, int j) {
    if (panel < 3)
        return j < 10 ? j : 0;
    if (panel == 6)
        return 0;
    return j - j % 18 + j % 6;
}
inline bool heap(int a, int b, int bytes, int actor) {
    int total = a + b;
    int node = actor == 3 ? 16 : 28;
    int flexible = bytes - node * total;
    return total <= 16 && a >= 0 && b >= 0 && bytes <= (actor == 3 ? 264 : 464) && flexible >= 0 &&
           flexible % 6 == 0 && flexible / 6 <= total;
}
inline void blend(Account &total, const Account &part) {
    for (int col = 0; col < 80; col++) {
        if (col == 24 || col == 25 || col == 27)
            total[col] = max(total[col], part[col]);
        else
            total[col] += part[col];
    }
}
struct Windows {
    int size, first, nflip;
    int edges[8];
    void initialize(const Card &w) {
        size = int(w[2]);
        nflip = w[1] == 6 ? 1 : w[1] % 3 == 1 ? 6 : 2;
        edges[0] = 0;
        for (int j = 1; j <= nflip; j++)
            edges[j] = 192 * j + int(draw(w[0], j, 505) % 32);
        first = edges[1];
        edges[nflip + 1] = size;
    }
    // Flush at the next change in the combination of observational windows.
    int group(int j, Account *destinations[], Record &target, int &n) const {
        int ep = 0;
        while (ep < nflip && j >= edges[ep + 1])
            ep++;
        int next = edges[ep + 1];
        n = 0;
        destinations[n++] = &target[0];
        destinations[n++] = &target[j < first ? 1 : 2];
        destinations[n++] = &target[5 + ep];
        if (j < first - 128)
            next = min(next, first - 128);
        else if (j < first)
            destinations[n++] = &target[3];
        if (j < size - 256)
            next = min(next, size - 256);
        else
            destinations[n++] = &target[4];
        if (ep && j < edges[ep] + 32) {
            destinations[n++] = &target[11 + ep];
            next = min(next, edges[ep] + 32);
        }
        return next * 6;
    }
};
inline bool zero(const void *bytes, size_t len) {
    if (!len)
        return true;
    auto p = static_cast<const uint8_t *>(bytes);
    if (p[0])
        return false;
    return len == 1 || std::memcmp(p, p + 1, len - 1) == 0;
}
void verify(int i, int col, int length, const Card *map, const Birth *expected, const Tick *log,
            const Cut *captures, Record *results) {
    int t = 0;
    const auto &w = map[i];
    const auto &s = expected[i];
    const auto &img = captures[i];
    const Tick *tape = log + size_t(i) * length;
    Record &rec = results[i];
    rec = {};
    Windows schedule{};
    schedule.initialize(w);
    const int boundary = schedule.first * 6;
    const int actor = w[8], p = w[1];
    const bool modern = actor != 2 && actor != 3;
    int base = i - col + reference(p, col);
    PROVE(int(w[7]) == schedule.first && length == int(w[2]) * 6);
    if (i != base) {
        PROVE(map[base][8] == w[8] && map[base][11] == w[11] && !map[base][9]);
        PROVE(!std::memcmp(tape, log + size_t(base) * length, sizeof(Tick) * boundary));
        PROVE(captures[base] == img);
    }
    int level = 32768, parents = 0, active = 0, quiet = 0, heapB = 0, ended = 0;
    int next = 0, period = 0, first = 0, locks = 0, place = 0, tooth = 0, root = 0, tag = 0;
    int before = 0;
    I chain = 123;
    while (t < length && !ended) {
        int n = 0;
        Account *target[6]{};
        next = schedule.group(t / 6, target, rec, n);
        PROVE(next > t && next <= length && n <= 6);
        Account money{};
        money[27] = 1;
        for (; t < next && !ended; t++) {
            auto &z = tape[t];
            int attempt = t / 6, seg = t % 6 / 2;
            if (t == boundary) {
                int pos = actor == 3 ? 604 : actor == 2 ? 948 : 944;
                int fuel = 0;
                std::memcpy(&fuel, img.data() + 4 + pos, 4);
                PROVE(img[0] == 1 && fuel == level && img[1] == 0 && img[2] == 0 && img[3] == 0);
                if (actor == 3)
                    PROVE(zero(img.data() + 612, img.size() - 612));
            }
            if (t % 6 == 0) {
                if (period < schedule.nflip && attempt == schedule.edges[period + 1])
                    period++;
                first = locks = tooth = tag = 0;
                place = root = int(draw(w[0], attempt, 506) & 1);
            }
            PROVE(z[0] == I(t + 1) && level > 0 && I(level) == z[5]);
            PROVE(parents == byte(z[6]) && active == byte(z[6], 1) && quiet == byte(z[6], 2) &&
                  heapB == lo(z[19]));
            PROVE(parents <= 16 && heap(active, quiet, heapB, actor));
            int death = byte(z[6], 3), motor = byte(z[12], 2), plan = byte(z[12], 3), lead = byte(z[12]);
            int moved = byte(z[17]), submitted = byte(z[17], 1), y = result(z[17]);
            int nextParents = byte(z[38]), grow = byte(z[30], 2), add = byte(z[20]), evict = byte(z[20], 1);
            int nextActive = byte(z[28], 3), later = byte(z[30], 3), newHeap = hi(z[19]);
            int lost = byte(z[30]) != 0, freed = byte(z[30], 1);
            PROVE(grow <= 2 && nextParents == parents + grow && nextParents <= 16);
            PROVE(add <= 1 && evict <= add && heap(nextActive, later, newHeap, actor));
            PROVE(active + quiet + add - evict - lost == nextActive + later);
            PROVE((lost && modern && (freed == 28 || freed == 34) && !(t % 8)) || (!lost && freed == 0));
            int k = level;
            int rent = parents + active * 4 + quiet;
            k -= 40 + rent;
            if (k <= 0)
                ended = 1;
            PROVE(z[7] == I(k));
            if (ended)
                PROVE(!z[1] && !z[2] && !z[3] && !z[4] && !z[8] && !z[9] && !add && !grow && !lost);
            else
                PROVE(z[4] == draw(w[6], t, 530 + w[11]) && !(z[1] >> 24) && !(z[2] >> 24) && !(z[3] >> 24));
            int synthesis = grow * 32 + add * 128;
            PROVE(hi(z[37]) == synthesis);
            k -= synthesis;
            if (k <= 0 && !ended)
                ended = 2;
            PROVE(z[15] == I(k));
            int reads = byte(z[31]);
            PROVE(reads <= 2 && (!ended || !reads));
            k -= 6 * reads;
            if (k <= 0 && !ended)
                ended = 3;
            PROVE(z[16] == I(k) && byte(z[38], 1) == ((ended == 2 || ended == 3) ? ended : 0));
            PROVE(lead <= 5 && motor <= 5 && plan <= 3);
            PROVE(bool(plan & 1) == (reads > 0 && !ended));
            PROVE(!(plan & 2) || (plan & 1));
            int op = t >= boundary ? int(w[9]) : 0;
            if (modern) {
                if (plan & 1) {
                    int conf = (z[13] >> 6) & 3;
                    PROVE(conf > 0 && lead > 0);
                    PROVE((reads == 2) == (((z[32] >> 6) & 3) > 0));
                    PROVE(bool(plan & 2) == (lead != motor));
                } else if (!ended)
                    PROVE(lead == motor);
                if (op == 1)
                    PROVE(!reads && !plan);
                if (op == 2)
                    PROVE(!byte(z[20], 2) && !byte(z[20], 3) && !byte(z[23], 1) && !byte(z[28]) &&
                          !byte(z[31], 1));
                if (op == 3)
                    PROVE(!lost);
                if (op == 4)
                    PROVE(!(plan & 2) && (!moved || lead == motor));
            } else
                PROVE(!lost && reads <= (actor == 2 ? 1 : 0));
            int cost = ended ? 0 : (motor ? 80 : 24);
            k -= cost;
            if (!ended && k <= 0)
                ended = 4;
            PROVE(z[34] == I(k) && lo(z[37]) == cost);
            PROVE(moved == (ended ? 0 : motor + 1) && byte(z[38], 2) == moved);
            PROVE(submitted == int(bool(t % 2 && moved)));
            int wish = int(int16_t(z[35])), used = hi(z[35]), cap = lo(z[36]), rank = hi(z[36]);
            if (!submitted)
                PROVE(!wish && !used && !cap && !rank && !y);
            if (!moved)
                PROVE(!(z[39] | z[40] | z[41] | z[42] | z[43]));
            if (moved) {
                int law = p == 6 ? (w[10] && period ? 3 : 0) : p % 3 == 2 ? period : period % 2;
                PROVE(z[39] == I(attempt + 1) && byte(z[40]) == period && byte(z[40], 1) == law &&
                      byte(z[40], 2) == seg && byte(z[40], 3) == root);
                PROVE(byte(z[41]) == place && byte(z[41], 1) == tooth && byte(z[41], 2) == first &&
                      byte(z[41], 3) == locks);
                if (!(t % 2)) {
                    first = motor;
                    tooth = first ? 1 + ((first - 1 + int(draw(w[0], place, 511) % 5)) % 5) : 6;
                    PROVE(!z[43]);
                } else {
                    int rich[] = {48, 32, 72}, poor[] = {32, 20, 48};
                    int size = law == 1 || law == 2 ? poor[seg] : rich[seg];
                    int legal = byte(z[43], 1), thorn = byte(z[43], 2), claim = byte(z[43], 3);
                    bool pair = first && motor;
                    PROVE(cap == size && rank >= 1 && rank <= 6 && (used == 0 || used == cap));
                    PROVE(legal <= int(pair) && thorn <= int(pair) && legal + thorn <= 1 &&
                          byte(z[43]) == int(pair));
                    PROVE(claim == (law == 3 ? pair : legal && (seg < 2 || locks == 3)));
                    PROVE(!thorn || law != 3);
                    PROVE(wish == (claim ? size : thorn ? (draw(w[0], t / 2, 514) % 16 ? -48 : -192) : 0));
                    PROVE(y == (claim ? size - used : wish));
                    if (!pair)
                        PROVE(!wish && !y);
                    if (seg < 2)
                        locks += legal << seg;
                    if (seg == 0) {
                        tag = (root + first * motor) % 2;
                        place = 2 + int((draw(w[0], root, 515) + root + first + motor) % 2);
                    } else if (seg == 1)
                        place = 4 + int((draw(w[0], place, 516) + tag + place + first + motor) % 2);
                    money[48] += pair;
                    money[49 + seg] += claim;
                    money[52 + seg] += y > 0;
                    money[55 + seg] += legal;
                    money[58] += seg == 2 && locks == 3;
                    money[59] += seg == 2 && legal && locks != 3 && law != 3;
                    money[60] += !pair;
                    money[61] += claim && y == 0;
                    money[62] += claim && y == 0 && ((z[21] | z[22]) & 0xffffffu);
                    money[63] += pair && !wish;
                    money[64 + seg] += y < 0;
                    money[67 + seg] += max(y, 0);
                    money[70 + seg]++;
                    money[79] += seg == 2 && y > 0 && law != 3;
                    first = tooth = 0;
                }
                PROVE(byte(z[42]) == place && byte(z[42], 1) == tooth && byte(z[42], 2) == tag &&
                      byte(z[42], 3) == locks);
            }
            PROVE(!(z[44] | z[45] | z[46] | z[47]));
            k += y * 64;
            if (!ended && k <= 0)
                ended = 5;
            PROVE(death == ended && z[18] == I(k));
            PROVE(byte(z[23]) == int(submitted && !ended) * 2);
            if (!ended && submitted)
                PROVE(byte(z[38], 3) == 1);
            chain = shuffle(chain + I(t) + I(moved) * 65536u + I(y * 59) + I(k) * 101u + I(death * 17));
            PROVE(chain == z[29]);
            auto &r = money;
            r[0] += k - level;
            r[2]++;
            r[3] += moved > 0;
            r[4] += 40;
            r[5] += rent;
            r[6] += reads * 6;
            r[7] += cost;
            r[8] += 64 * max(y, 0);
            r[9] += 64 * max(-y, 0);
            r[10] += y >= 12;
            r[11] += y < 0;
            r[12] += plan & 1;
            r[13] += bool(plan & 2);
            r[14] += byte(z[20], 3) + byte(z[23], 1);
            r[15] += byte(z[20], 2);
            r[16] += evict;
            r[17] += add;
            r[18] += z[11] != 0;
            r[19] += (z[11] >> 27) & 1;
            r[20] += byte(z[23], 3);
            r[21] += active;
            r[22] += heapB;
            r[23] += submitted;
            r[24] = max(r[24], newHeap);
            r[25] = max(r[25], nextActive);
            r[26] += ended;
            r[29] += byte(z[28]);
            r[30] += byte(z[28], 1);
            r[31] += byte(z[28], 2);
            r[32] += byte(z[23], 2);
            r[33] += byte(z[23]);
            r[34] += y <= -192;
            r[36] += synthesis;
            r[37] += grow;
            r[38] += moved == 1;
            r[39] += moved && !lead;
            r[40] += lost;
            r[41] += max(0, wish);
            r[42] += wish - y;
            r[43] += quiet;
            r[44] += reads;
            r[45] += byte(z[31], 1);
            r[46] += parents;
            r[47] += quiet > 0;
            r[73] += freed;
            r[74] += modern && (plan & 1) && z[33] != 0;
            r[75] += modern && (plan & 2) && !(t % 2);
            r[76] += modern && (plan & 2) && (t % 2);
            r[77] += bool(plan & 1) && moved;
            r[78] += bool(plan & 2) && moved;
            parents = nextParents;
            active = nextActive;
            quiet = later;
            heapB = newHeap;
            level = k;
            before += t < boundary;
        }
        for (int j = 0; j < n; j++)
            blend(*target[j], money);
    }
    if (t <= boundary)
        PROVE(zero(img.data(), img.size()));
    else
        PROVE(img[0] == 1);
    PROVE(t == length || ended);
    PROVE(zero(tape + t, size_t(length - t) * sizeof(Tick)));
    auto &x = rec[0];
    PROVE(before == rec[1][2]);
    x[0] += 32768;
    x[1] = max(level - 32768, 0);
    x[27] = !ended;
    x[28] = int(chain);
    PROVE(x[0] == level && x[1] == max(0, x[0] - 32768) && x[2] == t && x[3] == t - int(ended && ended != 5));
    PROVE(!ended || !x[1]);
    for (int k = 0; k < 48; k++)
        PROVE(x[k] == s[k]);
}
void inventory(int i, int group, int length, const Tick *log, const Birth *bills) {
    int t = 0;
    int limit = 0;
    for (int id = 0; id < group; id++)
        limit = max(limit, bills[i + id][2]);
    for (t = 1; t < limit; t += 2) {
        int amount[7]{}, before[7]{}, paid[7]{};
        int stock = 0;
        for (int k = 0; k < group; k++) {
            auto &w = log[size_t(i + k) * length + t];
            if (!byte(w[17], 1))
                continue;
            int rank = hi(w[36]);
            PROVE(rank > 0 && rank <= group && !amount[rank]);
            if (!stock)
                stock = lo(w[36]);
            PROVE(stock == lo(w[36]));
            amount[rank] = int(int16_t(w[35])) + 256;
            before[rank] = hi(w[35]);
            paid[rank] = result(w[17]);
        }
        int taken = 0;
        for (int k = 1; k <= group; k++)
            if (amount[k]) {
                PROVE(taken == before[k]);
                int claim = amount[k] - 256;
                PROVE(paid[k] == min(claim, stock - taken));
                taken += max(paid[k], 0);
            }
        PROVE(taken <= stock);
    }
}
extern "C" int inspect(const Card *args, int worlds, int cols, int width, int ticks, const Birth *b,
                       const Tick *x, const Cut *c, Record *records, int *error) {
    int issues = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (int row = 0; row < worlds * cols; row += width) {
        try {
            for (int k = 0; k < width; k++)
                verify(row + k, (row + k) % cols, ticks, args, b, x, c, records);
            inventory(row, width, ticks, x, b);
        } catch (Refuse e) {
#pragma omp critical
            {
                if (!issues) {
                    error[0] = e.line;
                    error[1] = e.birth;
                    error[2] = e.t;
                }
                ++issues;
            }
        }
    }
    return issues;
}
} // namespace receipts
// Lossless for every quantity entering the 17 decisions. A zero pair of words
// is outside life. Any actual event has either a move or a stop code.
namespace receipts {
extern "C" void archive_moves(const Tick *path, int persons, int duration, I *compact) {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < persons; j++) {
        auto *compressed = compact + size_t(j) * duration * 2;
        auto *life = path + size_t(j) * duration;
        int t = 0;
        for (; t < duration && life[t][0]; t++) {
            auto &z = life[t];
            int y = result(z[17]);
            I value = !y ? 0 : y == 20 ? 1 : y == 32 ? 2 : y == 48 ? 3 : y == 72 ? 4 : y == -48 ? 5 : 6;
            I s = I(byte(z[17])) | (I(byte(z[12])) << 3) | (value << 6);
            s |= (I(byte(z[43], 3)) << 9) | (I(byte(z[43], 1)) << 10) | (I(byte(z[10])) << 11);
            s |= (I(byte(z[31])) << 17) | (I(byte(z[6], 3)) << 19);
            s |= (I(byte(z[20])) << 22) | (I(byte(z[20], 1)) << 23) | (I(byte(z[30]) != 0) << 24);
            s |= (I(byte(z[20], 2) != 0) << 25) | (I((byte(z[20], 3) + byte(z[23], 1)) > 0) << 26) |
                 (I(byte(z[28])) << 27);
            s |= (I(byte(z[42], 3)) << 28) | (I(byte(z[12], 3)) << 30);
            I m = lo(z[19]) | (I(byte(z[6], 1)) << 9) | (I(byte(z[6], 2)) << 14) | (I(byte(z[6])) << 19);
            m |= I(byte(z[30], 2)) << 24;
            m |= I(lo(z[37]) == 80 ? 2 : lo(z[37]) == 24 ? 1 : 0) << 26;
            m |= I((z[13] >> 6) & 3u) << 28;
            m |= I(z[33] != 0) << 30;
            m |= I(((z[21] | z[22]) & 0xffffffu) != 0) << 31;
            compressed[2 * t] = s;
            compressed[2 * t + 1] = m;
        }
        std::memset(compressed + 2 * t, 0, size_t(duration - t) * 8);
    }
}
} // namespace receipts
