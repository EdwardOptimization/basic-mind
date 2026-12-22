#include "common.hpp"
extern "C" void probe(const char *path,int count,const double *program,const float *dna,double *metrics){
 auto model=load(path);
 #pragma omp parallel for num_threads(20) schedule(dynamic)
 for(int i=0;i<count;i++){
   int kind=i%5;
   World w(mj_copyModel(nullptr,model),nullptr);
   Brain b(w.N,dna,3,64);
   mt19937 rng(39001+i);
   normal_distribution<double> normal;
   double eps[64]{},o[12]{},torque=0; F x[64]{},u[12]{};
   auto out=metrics+i*128;
   auto seq=program+i*48*5;
   int T=kind==2?13500:kind==3?750:kind==4?1500:9750;
   for(int t=0;t<T;t++){
     int len=kind==2||t<6750?375:100;
     int j=len==375?t/375:18+(t-6750)/100;
     auto cmd=seq+j*5;
     Z z{cmd[0],cmd[1],cmd[2]};
     w.field(cmd+3);
     w.obs(x,eps);
     for(int k=0;k<w.N;k++){
       double a=normal(rng);
       u[k]=kind==0?0:.1*a;
       if(kind==4||kind==2){
         int leg=k/2; double phase=.16*t+M_PI*(leg==0||leg==3?0:1);
         u[k]=k%2 ? (leg%2?1:-1)*.32*cos(phase) : .32*sin(phase);
       }
     }
     if(kind==2||kind==4)b.tick(x,eps,o,true,false,z,0);
     bool up=advance(w,u,kind==3&&t>=200&&t<550?3:0,cmd+3,torque);
     out[0]+=!up;
     int r=cmd[4]==0?0:cmd[4]>0?1:2;
     out[8+r]+=!up;out[11+r]++;
     if((len==375?t:t-6750)%len>=(len==375?20:10)){
       Motion mot(w,z,up);
       out[1+(j>=18)]+=mot.k/((len-(len==375?20:10))*(j>=18?30:18));
       out[16+j]+=mot.k/(len-(len==375?20:10));
     }
     if((len==375?t:t-6750)%len==len-1)out[64+j]=b.active;
     if(t==1499)out[6]=b.active;
   }
   out[3]=b.active;out[4]=w.checks;out[5]=torque;out[7]=w.d->qpos[0];
 }
 mj_deleteModel(model);
}
