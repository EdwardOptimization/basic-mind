// No arena, law, global coordinates, target direction, competitors or analytic
// labels.
#include "scalar.h"
#include <cstring>
static_assert(sizeof(Frame) == 576 && sizeof(Pool) == 2044);
struct Contact {
  int active, coin, hit, y, home, reserved, z[8], move, press;
};
static_assert(sizeof(Contact) == 64);
extern "C" int shadow(const DNA *d, const unsigned char *bytes, int length,
                      Frame *stream, Pool *history) {
  Pool p{};
  ref::birth(p);
  if (length < 1 || length > 65534)
    return -1;
  for (int i = 0; i < length; i++) {
    Contact x;
    std::memcpy(&x, bytes + size_t(i) * sizeof x, sizeof x);
    if (unsigned(x.active) > 1 || x.reserved != 0 || x.coin < 0)
      return 1;
    Frame f{};
    f.start = x.active;
    for (int j = 0; j < 8; j++) {
      if (x.z[j] < -127 || x.z[j] > 127)
        return 2;
      f.z[j] = x.z[j];
    }
    ref::begin(p, *d, U(x.coin), 0, f);
    if (x.move < 0 || x.move > 512 || x.press < 0 || x.press > 100000)
      return 6;
    f.traction = x.move;
    f.friction = x.press;
    if (f.a) {
      f.move = x.move;
      f.a = ref::debit(p, f, f.move, 4);
    }
    if ((!f.a && (x.hit || x.y || x.home)) ||
        (f.a && (x.hit < ADVANCE || x.hit > EMPTY)))
      return 3;
    if ((x.hit == HARM) != (x.y < 0) || (x.hit == FOOD) != (x.y > 0) ||
        x.y < -120000 || x.y > 120000)
      return 4;
    if (unsigned(x.home) > 1)
      return 5;
    f.h = x.hit;
    f.y = x.y;
    if (x.hit != BUMP && x.press) return 7;
    f.home = x.home;
    ref::learn(p, *d, 0, f);
    if (f.t)
      f.post = p.cash;
    stream[i] = f;
    history[i] = p;
  }
  return 0;
}
