// Interpose on the real mj_step. Save the torque readings after the 4th substep
// and replace them through update, observation, and actor. Restore before
// physics.
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <mujoco/mujoco.h>
static std::atomic<long> count{0};
extern "C" long injection_count() { return count.load(); }
extern "C" void mj_step(const mjModel *m, mjData *d) {
  static auto real_step =
      reinterpret_cast<decltype(&mj_step)>(dlsym(RTLD_NEXT, "mj_step"));
  if (!real_step || m->nu != 8)
    std::abort();
  thread_local double saved[8], force[8];
  thread_local bool poisoned = false;
  if (poisoned && d->time > 0) {
    for (int i = 0; i < 8; i++) {
      d->qfrc_actuator[6 + i] = saved[i];
      d->actuator_force[i] = force[i];
    }
  }
  poisoned = false;
  real_step(m, d);
  long step = std::lround(d->time / .005);
  if (step % 4 == 0) {
    for (int i = 0; i < 8; i++) {
      saved[i] = d->qfrc_actuator[6 + i];
      force[i] = d->actuator_force[i];
      d->qfrc_actuator[6 + i] = 1e6 * (i + 1) * step;
      d->actuator_force[i] = -1e6 * (i + 1) * step;
    }
    poisoned = true;
    count++;
  }
}
