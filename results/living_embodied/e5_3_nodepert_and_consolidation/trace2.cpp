#include "trace_stage.hpp"
using namespace Quad;
extern "C" void trace(const double *g,const double *wx,const double *gs,const F*z,double *out){
#pragma omp parallel for num_threads(28)
 for(int i=0;i<32;i++){
  int k=i%8;
  Life<Brain> l(g,4+i/8,wx+k*16500*(D+3),gs+k*4096,z+k*16500*N*J);
  for(int j=0;j<11;j++){
   l.set(0,j>=2 && j<10 ? 2:0);
   Stats st;
   for(int t=0;t<1500;t++){
    auto p=out+(i*16500+l.t)*8;
    p[0]=l.w.d->xmat[17]+F(l.wx[l.t*(D+3)+24]);
    l.tick(false,t,st,nullptr,nullptr);
    auto &b=l.b;
    p[1]=b.sense.level;p[2]=b.sense.second;p[3]=b.evidence;p[4]=b.gate;p[5]=b.mean;p[6]=l.w.d->qpos[2];p[7]=b.sense.level;
   }
  }
 }
}
