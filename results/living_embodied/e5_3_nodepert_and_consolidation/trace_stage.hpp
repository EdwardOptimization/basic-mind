#define HOLD 5
#define DECAY 4.f
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <iomanip>
#include <mujoco/mujoco.h>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>
#define MOTOR_COUNT 8
#define FN(a) a##8
namespace Quad {
#include "engine.hpp"
}
#undef MODEL_PATH
#undef NET_PATH
#undef MOTOR_COUNT
#undef FN
#define MOTOR_COUNT 6
#define FN(a) a##6
namespace Crawler {
#include "engine.hpp"
}
