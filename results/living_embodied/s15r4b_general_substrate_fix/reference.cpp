// Only source-level unit checks on the locked fixtures, no historical DNA.
#include "brain.hpp"
#define infant baseline
#include "../s15r3_substrate_decrutch/brain.hpp"
#undef infant
#define infant previous
#include "../s15r4_general_substrate/brain.hpp"
#undef infant
#include <cassert>
#include <cstring>
extern "C" void sensor_compare(const float *v, int t, double *z) {
  previous::Sensor old[16]{};
  infant::Sensor now[16]{};
  for(int k=0;k<t;k++)
    for(int i=0;i<16;i++,v++) {
      *z++=old[i].read(*v,k==0,k<t-16);
      *z++=now[i].read(*v,k==0,k<t-16);
    }
}
extern "C" double baseline_check(const float *dna, const double *x, int n, int t) {
  baseline::Brain old(n,dna,2);
  infant::Brain now(n,dna,0);
  double highest=0;
  for(int k=0;k<t;k++,x+=68) {
    float inputs[50]{};
    std::copy_n(x,3*n+14,inputs);
    infant::Z cmd{x[62],x[63],x[64]};
    double a[12],b[12];
    double u=old.tick(inputs,x+50,a,x[66],x[67],cmd,x[65]);
    double v=now.tick(inputs,x+50,b,x[66],x[67],cmd,x[65]);
    assert(u==v);
    for(int i=0;i<n;i++) {
      highest=std::max(highest,std::abs(a[i]-b[i]));
      assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    }
  }
  return highest;
}
