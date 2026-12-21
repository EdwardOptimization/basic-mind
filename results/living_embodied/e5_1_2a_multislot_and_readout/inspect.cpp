// Independent, observer-only live replay. No probes, no writes into controller.
#include "stage.cpp"
static_assert(sizeof(F)==4);
extern "C" int inspect(int count,int test,int mode,const double *gene,const double*wx,
 const double*goals,const F*z,double*out,double *events,int watch){
 int T=test==ABA?25500:16500,threads=0;
#pragma omp parallel num_threads(28)
 {
#pragma omp single
  threads=omp_get_num_threads();
#pragma omp for schedule(dynamic)
  for(int i=0;i<count;i++){
   Life a(gene,mode,wx+i*T*(D+3),goals+i*4096,z+i*T*N*J);
   auto &b=a.b;
   int mix[8]={10,2,40,32,10,8,40,32};
   int prev=-1;
   for(int start=0;start<T;start+=1500){
    auto p=out+(i*T/1500+start/1500)*10;
    Stats q;
    int s=start/50;
    int mask=0,kp=0;
    if(test==ABA){
     if((s>=60&&s<240)||s==480)mask=10;
     if(s>=270&&s<450)mask=160;
    }else if(s>=60){
     if(test==Crawler)mask=mix[i%8];
     else if(s<300){
      if(test==Gain)kp=2;else mask=test==Front?10:160;
     }
    }
    a.set(mask,kp);
    for(int t=0;t<1500;t++){
     Bank before[4];
     int used=b.used;
     if(mode)memcpy(before,b.slot,sizeof before);
     a.tick(false,t,q,nullptr,nullptr);
     if(mode){
      assert(b.used>=used && b.used<=4 && b.used-used<=1);
      for(int m=0;m<4;m++){
       if(b.gate==0||m!=b.id)assert(!memcmp(&before[m],&b.slot[m],sizeof(Bank)));
      }
      if(b.gate==0)assert(used==b.used);
      if(b.gate>0){
       assert(0<=b.id&&b.id<b.used&&b.ready);
       if(prev>=0&&prev!=b.id)p[9]++;
       prev=b.id;
      }
     }
     if(i==watch && s==300){
      auto e=events+6*t;
      e[0]=b.sense.level;e[1]=b.run;e[2]=b.ready;e[3]=b.gate;e[4]=b.id;e[5]=a.w.d->xmat[17];
     }
    }
    p[0]=q.sum;p[1]=q.low;p[2]=q.active;p[3]=q.caps;p[4]=q.last;
    p[5]=q.torque;p[6]=q.checks;p[7]=b.used;p[8]=q.diff;
   }
  }
 }
 return threads;
}
extern "C" int footprint(int i){return i==0?sizeof(Bank):sizeof(Brain);}
