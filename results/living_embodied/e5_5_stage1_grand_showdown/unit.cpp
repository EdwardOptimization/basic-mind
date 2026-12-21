#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
using namespace std;
#define WIDTH 18
#include "core.hpp"
extern "C" void audit_delta(const float *g,float *out){
 mt19937 engine(550017);
 uniform_real_distribution<float> rand(-1.5f,1.5f);
 for(int i=0;i<100000;++i){
  Cell c{rand(engine),rand(engine),rand(engine)};
  float u=rand(engine),m=abs(rand(engine));
  Cell a=delta(c,u,m,g),b=delta({-c.w,-c.s,-c.t},-u,m,g);
  Cell z=delta({},0,m,g),silent=delta(c,u,0,g);
  float odd=max({abs(a.w+b.w),abs(a.s+b.s),abs(a.t+b.t)});
  float drift=max({abs(z.w),abs(z.s),abs(z.t),abs(silent.w),abs(silent.s),abs(silent.t)});
  assert(isfinite(odd)&&isfinite(drift));
  out[0]=max(out[0],odd);out[1]=max(out[1],drift);
 }
}
