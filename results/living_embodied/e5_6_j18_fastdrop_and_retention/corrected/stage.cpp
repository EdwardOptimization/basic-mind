#include <memory>
#define WIDTH 18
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
#define FN(x) x##8
namespace N8 {
#include "engine.hpp"
}
#undef FN
#undef MOTOR_COUNT
#define MOTOR_COUNT 6
#define FN(x) x##6
namespace N6 {
#include "engine.hpp"
}
#undef FN
#undef MOTOR_COUNT
#define MOTOR_COUNT 12
#define FN(x) x##12
namespace N12 {
#include "engine.hpp"
}
#undef FN
#undef MOTOR_COUNT
