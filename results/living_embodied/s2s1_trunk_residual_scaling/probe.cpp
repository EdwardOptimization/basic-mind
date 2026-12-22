#include "common.hpp"
extern "C" void probe(const char *path,int count,const double *program,const float *dna,double *metrics){
 auto model=load(path);
 #pragma omp parallel for num_threads(20) schedule(dynamic)
 for(int i=0;i<count;i++){
   int kind=i%4;
   World w(mj_copyModel(nullptr,model),nullptr);
   Brain b(w.N,dna,3,64);
   mt19937 rng(39001+i);
   normal_distribution<double> normal;
   double noise[64]{},o[12]{},torque=0; F x[64]{},u[12]{};
   auto out=metrics+i*512;
   auto seq=program+i*46*4;
   int T=kind==2?12000:kind==3?750:9000;
   for(int t=0;t<T;t++){
     int len=kind==2||t<6000?375:100;
     int j=len==375?t/375:16+(t-6000)/100;
     auto cmd=seq+j*4;
     Z z{cmd[0],cmd[1],0};
     if(kind==2||kind==0){
       w.obs(x,noise);
       b.tick(x,noise,o,true,false,z,0);
       if(t%len>=(len==375?20:10))for(int k=0;k<8;k++)out[16+8*j+k]+=b.last[3+k]/(len-(len==375?20:10));
     }
     for(int k=0;k<w.N;k++)u[k]=kind?.1*normal(rng):0;
     bool up=advance(w,u,kind==3&&t>=200&&t<550?3:0,cmd+2,torque);
     out[0]+=!up;
     if(t%len>=(len==375?20:10)){
       Motion mot(w,z,up);
       out[1+(j>=16)]+=mot.k/((len-(len==375?20:10))*(j>=16?30:16));
       out[400+j*2]+=x[3*w.N+1]/double(len-(len==375?20:10));
       out[401+j*2]+=x[3*w.N+2]/double(len-(len==375?20:10));
     }
     if(t==1499)out[6]=b.active;
   }
   out[3]=b.active;out[4]=w.checks;out[5]=torque;
 }
 mj_deleteModel(model);
}
