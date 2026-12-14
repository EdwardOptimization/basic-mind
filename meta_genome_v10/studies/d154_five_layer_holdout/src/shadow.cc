// A policy replay knows no map, turn schedule, opponent outcome, world ID or analytic tags.
#include "scalar.h"
#include <cstring>
static_assert(sizeof(Frame) == 224 && sizeof(Pool) == 1920);
struct Contact {
    int x, coin, hit, y, home;
};
extern "C" int shadow(const DNA *d, const Contact *observations, int length, Frame *stream,
                      Pool *history) {
    Pool p{};
    ref::birth(p);
    if (length < 1 || length > 65534)
        return -1;
    for (int i = 0; i < length; i++) {
        const auto &input = observations[i];
        Frame f{};
        if (input.x < 0 || input.x > 256)
            return 1;
        ref::begin(p, *d, input.x - 1, static_cast<U>(input.coin), 0, f);
        if ((!f.a && (input.hit || input.y)) || (f.a && (input.hit < ADVANCE || input.hit > EMPTY)))
            return 2;
        if ((input.hit == HARM) != (input.y < 0) || (input.hit == FOOD) != (input.y > 0) ||
            input.y < -120000 || input.y > 120000)
            return 3;
        f.h = input.hit;
        f.y = input.y;
        if (input.home < 0 || input.home > 1 || (input.home && !f.a))
            return 4;
        f.home = input.home;
        ref::learn(p, *d, 0, f);
        if (f.t)
            f.post = p.cash;
        stream[i] = f;
        history[i] = p;
    }
    return 0;
}
