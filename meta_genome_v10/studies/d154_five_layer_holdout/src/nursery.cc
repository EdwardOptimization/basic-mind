// Descriptive D152/D153 sensory-capacity audit, independent of the controller.
// No DNA, no births, no fitness. Traverse physical branches to enumerate reachable
// surfaces of a world, including dead ends, before taking its uninterrupted rich route.
#include "meadow.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#include <array>
#include <iostream>
#include <cstdio>

struct Row {
    U id, kind;
};
struct Record {
    U reachable, rich, lengths[16], seats[4], conjunctions[2], laws, remapped, eligible;
};
int main() {
    std::vector<Row> batch;
    Row input{};
    while (fread(&input, sizeof input, 1, stdin) == 1)
        batch.push_back(input);
    if (!feof(stdin) || batch.empty())
        return 2;
    std::vector<Record> answer(batch.size());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < int(batch.size()); i++) {
        auto [id, kind] = batch[i];
        assert(kind <= 4);
        auto &sample = answer[i];
        Job j{id, int(kind), 0, 0, 0, -1};
        U k = key8(id);
        bool set[256]{}, path[256]{};
        int prev = 0;
        for (int lap = 0; lap < 48; lap++) {
            Meadow field{};
            field.open(j, k, lap);
            int law = kind == 0 ? 0 : kind == 3 ? lap / 16 : lap / 24;
            assert(law == field.phase);
            sample.seats[field.cues]++;
            int total = 0, distance = 0;
            while (field.node >= 0) {
                if (++total > 48)
                    std::abort();
                path[field.skin(k)] = set[field.skin(k)] = true;
                if (field.node < 12 || field.node == 39) {
                    int target = 0;
                    int door = 0;
                    for (int a = 1; a <= 5; a++) {
                        Meadow trial = field;
                        Frame f{};
                        trial.act(j, k, a, f);
                        if (trial.node >= 0)
                            set[trial.skin(k)] = true;
                        if (f.lot == 1 || f.lot >= 3) {
                            assert(!target);
                            target = a;
                        }
                    }
                    assert(target);
                    if (field.node == 39) {
                        // A change of phase need not permute the two profitable doors.
                        if (kind >= 2)
                            sample.lengths[distance - 20]++;
                        int x = field.cues % 2, y = field.cues / 2;
                        int b = !kind ? 0 : kind == 1 ? y : kind == 4 ? (x && y) : (x != y);
                        sample.conjunctions[b]++;
                        if (lap == 0 || law != (kind == 0   ? 0
                                                : kind == 3 ? (lap - 1) / 16
                                                            : (lap - 1) / 24)) {
                            int mapping = 0;
                            for (int cue = 0; cue < 4; cue++) {
                                for (int a = 1; a <= 5; a++) {
                                    auto v = field;
                                    v.cues = cue;
                                    Frame f{};
                                    v.act(j, k, a, f);
                                    if (f.lot == 1)
                                        mapping += a << (3 * cue);
                                }
                            }
                            if (lap) {
                                sample.laws++;
                                sample.remapped += mapping != prev;
                            }
                            prev = mapping;
                        }
                        sample.eligible++;
                    }
                    door = target;
                    Frame f{};
                    field.act(j, k, door, f);
                } else {
                    distance += field.node >= 17 && field.node < 37;
                    Frame f{};
                    field.act(j, k, 1, f);
                }
            }
            assert(kind <= 1 ? distance == 2 : distance >= 20 && distance <= 35);
        }
        sample.reachable = std::count(set, set + 256, true);
        sample.rich = std::count(path, path + 256, true);
        assert(sample.reachable <= 40 && sample.rich <= sample.reachable && sample.eligible == 48);
    }
    assert(fwrite(answer.data(), sizeof(Record), answer.size(), stdout) == answer.size());
}
