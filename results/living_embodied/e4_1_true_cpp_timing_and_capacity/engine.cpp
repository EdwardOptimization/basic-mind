#include <bits/stdc++.h>
#include <omp.h>
#include <mujoco/mujoco.h>
namespace quad{
#define MOTOR_COUNT 8
#define MODEL_PATH "raw/quad.xml"
#define NET_PATH "raw/net.bin"
#include "life.hpp"
}
#undef MOTOR_COUNT
#undef MODEL_PATH
#undef NET_PATH
namespace crawl{
#define MOTOR_COUNT 6
#define MODEL_PATH "raw/crawler.xml"
#define NET_PATH "raw/crawler.bin"
#include "life.hpp"
}
extern "C" int setup(){
 omp_set_dynamic(0);
 int n=0;
 #pragma omp parallel num_threads(28)
 {
 #pragma omp single
 n=omp_get_num_threads();
 }
 return quad::init()||crawl::init()||n!=28;
}
extern "C" void batch(int B,int S,const int*cfg,const double*genes,int kind,int delay,int mode,
 const double*wx,const double*goals,const float*noise,double*out,double*trace,int forkZ){
 #pragma omp parallel for num_threads(28) schedule(dynamic)
 for(int l=0;l<B*S;l++){
  int b=l/S,s=l%S,n=cfg[2*s],mask=cfg[2*s+1];
  (n==8?quad::run:crawl::run)(b,s,genes+b*144,kind,delay,mode,
    wx+s*16500*41,goals+s*4096,noise+s*16500*144,mask,out+l*28,
    trace?trace+l*16500*(2*n+16):nullptr,forkZ);
 }
}
#include "unit.hpp"
