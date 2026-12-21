#include "stage.cpp"
#define FN(x) x##8
namespace N8 {
#include "trace.hpp"
}
#undef FN
#define FN(x) x##6
namespace N6 {
#include "trace.hpp"
}
