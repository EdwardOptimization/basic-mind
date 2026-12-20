#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <vector>
using namespace std;
double now() {
  return chrono::duration<double>(
             chrono::steady_clock::now().time_since_epoch())
      .count();
}
#include "../e1c_warp_aligned/core.hpp"
extern "C" void production_reference(const Net *net,const double *dna,const F *in,const F *noise,F *out){
 Brain b(dna);
 for(int t=0;t<16500;t++,in+=39,noise+=144,out+=441){
   F base[N]; bool pure=t>=13500 && t<15000;
   b.action(*net,in,noise,pure,out,base);
   if(!pure)b.update(in[38],true);
   out[8]=b.gate;
   for(int i=0;i<144;i++){
    auto c=b.cell[i/J][i%J];out[9+3*i]=c.w;out[10+3*i]=c.s;out[11+3*i]=c.t;
   }
 }
}
