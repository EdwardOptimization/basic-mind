#define HARNESS_ONLY
#include "unit.cc"
#include <omp.h>
int main(int argc, char **argv) {
  int winner = -1;
  setbuf(stdout, nullptr);
#pragma omp parallel for schedule(dynamic)
  for (int k = 0; k < 8192; k++) {
    auto a = probe();
    int t = k;
    a.d[12] = -14 - (t % 4) * 3;
    t /= 4;
    a.d[17] = 18 + (t % 4) * 4;
    t /= 4;
    a.d[27] = 18 + (t % 4) * 4;
    t /= 4;
    a.d[29] = -24 + (t % 8) * 4;
    t /= 8;
    a.d[145] = 12 + (t % 4) * 6;
    t /= 4;
    a.d[126] = -48 + 4 * (t % 4);
    t /= 4;
    int hit = 0, h = 0, last = 0, seen = 0, plan = 0, pk = 0;
    for (int j = 8801; j <= 8804; j++) {
      Tests s = course(j, a);
      for (int i = 0; i < 4; i++) {
        hit += s.hit[i];
        h += s.tail[i];
        last += (i == 3) * s.tail[i];
        seen += s.keep[i];
        plan += s.plate[i] + s.wall[i];
        pk += s.released[i];
      }
    }
    int score = (h * 10 >= 128 * 9 && last >= 29 && seen == 384 &&
                 plan == 384 && pk == 384) *
                    10000 +
                hit + h * 3 + last * 2;
#pragma omp critical
    if (score > winner) {
      winner = score;
      printf(
          "%d: %d hit%d tail%d/128 last%d/32 observed%d paid%d active%d params",
          k, score, hit, h, last, seen, plan, pk);
      for (int d : {12, 17, 27, 29, 145, 126})
        printf(" %d %d", d, a.d[d]);
      puts("");
    }
  }
}
