#include "infant.hpp"
#include <cassert>
#include <memory>
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
static_assert(mjVERSION_HEADER == 4002000 && sizeof(mjtNum) == 8);
#ifdef NDEBUG
#error Must enable assertions
#endif
// Instrument each native substep without changing the archived world or
// controller.
static thread_local long long disconnected;
static void checked_step(mjModel *m, mjData *d) {
  mj_step(m, d);
  for (int i = 0; i < m->nu; ++i)
    if (m->actuator_gear[6 * i] == 0) {
      assert(d->qfrc_actuator[6 + i] == 0.);
      ++disconnected;
    }
}
#define mj_step checked_step
#include "native/stage.cpp"
#undef mj_step
#define FN(x) x##8
namespace N8 {
#include "arena.hpp"
}
#undef FN
#define FN(x) x##6
namespace N6 {
#include "arena.hpp"
}
#undef FN
#define FN(x) x##12
namespace N12 {
#include "arena.hpp"
}
