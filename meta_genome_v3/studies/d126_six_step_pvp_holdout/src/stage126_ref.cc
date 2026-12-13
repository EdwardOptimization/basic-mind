// Independent integer interpreter. No CUDA controller, gate or environment header.
#include "ancestral_ref.h"
#include <variant>
#include <omp.h>
namespace check3 {
struct Schedule {
    Scene w;
    int role, cut, breeze, place;
};
static_assert(sizeof(Schedule) == 48);
using Order = std::array<int, 6>;
static std::array<Order, 720> permutations() {
    std::array<Order, 720> map{};
    Order v{0, 1, 2, 3, 4, 5};
    size_t i = 0;
    do {
        map[i++] = v;
    } while (std::next_permutation(v.begin(), v.end()));
    assert(i == 720);
    return map;
}
static const auto priority_table = permutations();
struct Table {
    int dest[6][6]{};
    int rule[6][3][6][6]{};
    I fault;
    int edge[6], stages;
    int price[4][3] = {{48, 32, 72}, {32, 20, 48}, {32, 20, 48}, {48, 32, 72}};
    void generate(const Scene &w) {
        I key = w.seed;
        fault = damaged(w, 0);
        stages = (w.mode == 1 || w.mode == 4) ? 6 : (w.mode == 6 ? 1 : 2);
        for (int m = 1; m <= 6; m++)
            edge[m - 1] = m * 192 + int(random(key, m, 505) & 31);
        assert(int(w.offset) == edge[0]);
        for (int j = 0; j < 6; j++) {
            int thorn = 1 + int(random(key, j, 507) % 5);
            int group[3]{}, taken = 1 << thorn;
            for (int i = 0; i < 3; i++) {
                int rank = int(random(key, j, 508 + i) % (4 - i));
                int p = thorn;
                while (true) {
                    p = p % 5 + 1;
                    if (!(taken & (1 << p)) && rank-- == 0)
                        break;
                }
                group[i] = p;
                taken |= 1 << p;
            }
            assert(__builtin_popcount(unsigned(taken)) == 4);
            dest[j][0] = 6;
            int head = int(random(key, j, 511) % 5);
            for (int drive = 1; drive <= 5; drive++) {
                int tooth = dest[j][drive] = head + 1;
                head = (head + 1) % 5;
                int shift = int(random(key, 0, 512) % 5) + j / 2;
                for (int n = 1; n < tooth; n++)
                    shift += 1 + int(random(key, 0, 513) % 4);
                for (int push = 1; push <= 5; push++) {
                    auto rot = shift % 5;
                    for (int trial = 0; trial < 3; trial++) {
                        bool pass = false;
                        for (int b = 0; b < 3; b++) {
                            if (j < 2 && b != trial)
                                continue;
                            if (j > 3 && b == 2)
                                continue;
                            pass |= drive == group[b];
                        }
                        rule[j][trial][drive][push] =
                            (thorn == drive && rot <= 1) ? -1 : (pass && rot <= 2 ? 1 : 0);
                    }
                    shift++;
                }
            }
        }
    }
};
struct Path {
    int period, phase, section, room, area, detent, motor, audit, carry;
    Sense read(const Table &tab, int t, const Schedule &row) {
        auto &s = row.w;
        section = (t / 2) % 3;
        if (!(t % 6)) {
            if (period < tab.stages && t / 6 == tab.edge[period])
                period++;
            switch (s.mode) {
            case 2:
            case 5:
                phase = period;
                break;
            case 6:
                phase = (row.breeze && period == 1) ? 3 : 0;
                break;
            default:
                phase = period % 2;
                break;
            }
            area = room = int(random(s.seed, t / 6, 506) & 1);
            detent = motor = audit = carry = 0;
        }
        return read_surface(s, t, area, detent, tab.fault);
    }
    void submit(const Table &tab, const Scene &s, int t, Entry &ev, Frame &step) {
        I *w = step.z;
        int push = ev.action - 1;
        w[39] = t / 6 + 1;
        w[40] = join(period, phase, section, room);
        w[41] = join(area, detent, motor, audit);
        if (t % 2 == 0) {
            motor = push;
            detent = tab.dest[area][motor];
        } else {
            int contact = motor > 0 && push > 0;
            int state = tab.rule[area][phase == 3 ? 0 : phase][motor][push];
            bool toxin = phase != 3 && state < 0;
            bool allow = phase == 3 ? bool(contact) : state > 0 && (section < 2 || audit == 3);
            if (allow)
                ev.demand = tab.price[phase][section];
            if (toxin)
                ev.demand = (random(s.seed, t / 2, 514) & 15) ? -48 : -192;
            w[43] = join(contact, state > 0, toxin, allow);
            int parity = (motor ^ push) & 1;
            if (!section) {
                if (state > 0)
                    audit = 1;
                carry = room ^ ((motor & push) & 1);
                area = 2 + int((random(s.seed, area, 515) ^ room ^ parity) & 1);
            } else if (section == 1) {
                if (state > 0)
                    audit += 2;
                int gate = area - 2;
                area = 4 + int((random(s.seed, area, 516) ^ gate ^ parity ^ carry) & 1);
            }
            motor = detent = 0;
        }
        w[42] = join(area, detent, carry, audit);
    }
};
using Person = std::variant<Individual, SecondWitness, OriginalWitness>;
struct Repertoire {
    DNA now[10];
    check2::DNA old;
    audit::Recipe base;
    const DNA &program(int i, const Individual &) const { return now[i]; }
    const check2::DNA &program(int, const SecondWitness &) const { return old; }
    const audit::Recipe &program(int, const OriginalWitness &) const { return base; }
};
static void session(const Repertoire &r, const Schedule *s, int width, int duration, Book *book, Frame *tape,
                    Photo *snapshots) {
    Person population[6]{};
    Path trajectory[6]{};
    I hashes[6] = {123, 123, 123, 123, 123, 123};
    Table chart{};
    chart.generate(s->w);
    int boundary = chart.edge[0] * 6;
    for (int j = 0; j < width; j++) {
        if (s[j].role == 2)
            population[j].emplace<SecondWitness>();
        if (s[j].role == 3)
            population[j].emplace<OriginalWitness>();
        std::visit([](auto &c) { c.energy = 32768; }, population[j]);
        assert(s[j].place == j);
    }
    for (int t = 0; t < duration; t++) {
        Entry logs[6]{};
        int slots = 0;
        int op[6]{};
        for (int j = 0; j < width; j++) {
            auto &ev = logs[j];
            auto &row = s[j];
            auto &p = trajectory[j];
            std::visit(
                [&](auto &a) {
                    if (a.energy <= 0)
                        return;
                    slots++;
                    if (t == boundary)
                        capture(a, snapshots[j]);
                    if (t >= boundary)
                        op[j] = row.cut;
                    ev.rent(a);
                    if (ev.stop)
                        return;
                    auto h = p.read(chart, t, row);
                    ev.execute(a, r.program(row.role, a), h, random(row.w.rng, t, 530 + j), op[j]);
                    if (ev.action)
                        p.submit(chart, row.w, t, ev, tape[size_t(j) * duration + t]);
                },
                population[j]);
        }
        if (!slots)
            break;
        if (t % 2) {
            int consumed = 0;
            const auto &line = priority_table[width == 1 ? 0 : random(s->w.seed, t / 2, 517) % 720];
            for (int k = 0; k < width; k++) {
                int j = line[k];
                auto &ev = logs[j];
                if (!ev.action)
                    continue;
                auto &p = trajectory[j];
                ev.position = k + 1;
                ev.cap = chart.price[p.phase][p.section];
                ev.already = consumed;
                int value = min(ev.demand, ev.cap - consumed);
                consumed += max(0, value);
                assert(consumed <= ev.cap);
                std::visit([&](auto &a) { ev.outcome(a, r.program(s[j].role, a), value, op[j]); },
                           population[j]);
            }
        }
        for (int j = 0; j < width; j++)
            if (logs[j].origin > 0)
                std::visit([&](auto &b) { logs[j].log(b, t, hashes[j], book[j], tape + size_t(j) * duration); },
                           population[j]);
    }
    for (int j = 0; j < width; j++)
        std::visit([&](auto &b) { conclude(b, book[j], hashes[j], duration); }, population[j]);
}
extern "C" int actual_threads() {
    int n = 0;
#pragma omp parallel
    {
#pragma omp single
        n = omp_get_num_threads();
    }
    return n;
}
extern "C" int replay(const int8_t *genes, const Schedule *input, int n, int width, int ticks, Book *output,
                      Frame *stream, Photo *snapshot) {
    Repertoire r{};
    for (int i = 0; i < 10; i++) {
        if (i == 3) {
            std::copy_n(genes + 304 * i, 200, r.base.edge);
            r.base.cut = 3;
        } else if (i == 2)
            std::copy_n(genes + 304 * i, 304, r.old.data());
        else
            std::copy_n(genes + 304 * i, 284, r.now[i].data());
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < n / width; k++) {
        int i = k * width;
        std::fill_n(output + i, width, Book{});
        std::fill_n(stream + size_t(i) * ticks, size_t(width) * ticks, Frame{});
        std::fill_n(snapshot + i, width, Photo{});
        session(r, input + i, width, ticks, output + i, stream + size_t(i) * ticks, snapshot + i);
    }
    return 0;
}
} // namespace check3
