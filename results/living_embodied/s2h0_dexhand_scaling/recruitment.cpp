#include "brain.hpp"
using namespace infant;
// Deterministic branch coverage with synthetic context, independent of all bodies.
extern "C" void recruit(int arm,int cap,const float* dna,int *when){
  Brain b(16,dna,arm,cap);
  double x[62]{},eps[16]{},act[16]{};
  assert(!b.active);
  int count=0;
  for(int t=0;t<8000 && b.active<cap;t++){
    Z z{};
    // Repeating large changes in sensor direction with zero external progress.
    for(int j=0;j<8;j++)x[54+j]=((t>>(j+2))&1)?1.:-1.;
    z[(t/25)%6]=(t/150)%2?1.:-1.;
    int prev=b.active;
    b.tick(x,eps,act,true,true,z,0);
    if(b.active>prev){
      assert(b.active==prev+1 && b.cooldown==50);
      when[count++]=t;
    }
  }
  for(int j=count;j<cap;j++)when[j]=-1;
}
