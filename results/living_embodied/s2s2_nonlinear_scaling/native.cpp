#include "common.hpp"
#include <openssl/sha.h>
#include <memory>
struct Digest {
 SHA256_CTX ctx;
 Digest(){ SHA256_Init(&ctx); }
 template<class T> void add(const T* a,size_t count){SHA256_Update(&ctx,a,sizeof(T)*count);}
 template<class T> void scalar(const T& a){add(&a,1);}
 void finish(unsigned char* p){SHA256_Final(p,&ctx);}
 void brain(const Brain& b){
   scalar(b.f_slow);scalar(b.active);scalar(b.cooldown);scalar(b.nov);scalar(b.first_step);
   scalar(b.imu);scalar(b.self_rms);scalar(b.other_rms);scalar(b.value);scalar(b.Vt);
   scalar(b.Vprev);scalar(b.baseline);scalar(b.smooth);scalar(b.center);scalar(b.beta);
   scalar(b.h);scalar(b.mu);scalar(b.feat);add(b.a.data(),b.n);
 }
 void step(World &w,Brain& b,double *action){
   add(action,w.N);add(w.d->qpos,w.m->nq);add(w.d->qvel,w.m->nv);
   add(w.d->qfrc_actuator+6,w.N);scalar(b.active);scalar(b.trunk_work);scalar(b.res_work);
   scalar(b.Vprev);scalar(b.delta);scalar(b.Vt);add(b.mu,b.active);
 }
};
// A schedule supplies a scoring vector and a force. No state or clock is sent to Brain.
extern "C" void simulate(const char* path,int count,int arm,int cap,int mode,int size,
     const int* seeds,const double* plans,const float* dna,double *blocks,double *trace,
     unsigned char* digests,double* checks){
 auto model=load(path);
 const bool health=size==0;
 const int nb=health?48:3*size,nt=health?9750:size*675;
 assert(health||size>0);
 #pragma omp parallel for schedule(dynamic) num_threads(24)
 for(int i=0;i<count;i++){
   auto w=make_unique<World>(mj_copyModel(nullptr,model),nullptr);
   auto b=make_unique<Brain>(w->N,dna+72*i,arm,cap);
   mt19937 rng(20000+seeds[i]);normal_distribution<double> norm;
   auto output=blocks+i*nb*6;
   auto record=trace+(size_t)i*nt*4;
   auto hashes=digests+i*96;
   auto stats=checks+i*8;
   Digest hash;
   vector<double> times(nt);
   double torque=0;
   int t=0;
   for(int j=0;j<nb;j++){
     int phase=health?(j<18?0:1):j/size;
     int len=phase==0?375:phase==1?100:200, skip=phase==1?10:20;
     const double* plan=plans+(i*nb+j)*6;
     Z target{plan[0],plan[1],plan[2]},seen=target;
     if(mode==3)seen={-target[0],-target[1],-target[2]};
     if(mode==4)seen={2*target[0],2*target[1],2*target[2]};
     if(!health && j==size*2){
       assert(t==size*475);
       hash.brain(*b);hash.finish(hashes);
       auto wc=make_unique<World>(*w);auto bc=make_unique<Brain>(*b);
       Digest d1,d2;
       auto checkpoint=[](Digest& d,World& w,Brain& b){
          d.brain(b);d.add(w.prev.data(),w.N);
          int spec=mjSTATE_INTEGRATION;
          vector<double> a(mj_stateSize(w.m,spec));mj_getState(w.m,w.d,a.data(),spec);
          d.add(a.data(),a.size());
       };
       checkpoint(d1,*w,*b);checkpoint(d2,*wc,*bc);
       d1.finish(hashes+32);unsigned char copy[32];d2.finish(copy);
       assert(!memcmp(copy,hashes+32,32));
       stats[2]=w->checks;stats[3]=w->steps;
       w=move(wc);b=move(bc);hash=Digest();hash.add(copy,32);
     }
     double *y=output+j*6;
     for(int k=0;k<len;k++,t++){
       F x[64]{},u[12]{}; double noise[64]{},eps[12]{};
       bool learn=phase!=2 && mode!=2;
       if(learn)for(auto &e:eps)e=norm(rng);
       w->field(plan+3);
       const int weak=int(plan[5]);
       for(int l=0;l<w->N;l++)if((weak>>l)&1) w->m->actuator_gear[6*l]=.25;
       w->obs(x,noise);
       double start=now();
       int old=b->active;
       b->tick(x,eps,u,learn,learn,seen,0.);
       times[t]=(now()-start)*1e6;
       if(!learn)assert(b->active==old && !b->res_work && !b->trunk_work);
       if(b->active>old)for(auto& c:b->a)for(int l=2*old;l<2*old+2;l++)
           assert(!c.syn[l].w && !c.syn[l].s1 && !c.syn[l].s2);
       int mask=mode==1 && t>=size*375/2 && t<size*375?3:0;
       bool up=advance(*w,u,mask,plan+3,torque);
       hash.step(*w,*b,u);
       record[4*t]=b->active;record[4*t+1]=b->res_work/b->n;record[4*t+2]=b->trunk_work/b->n;
       record[4*t+3]=up;
       y[0]+=up;
       if(k>=skip){
         Motion m(*w,target,up);
         y[1]+=m.k;y[2]+=m.cs;
       }
       y[3]=b->active;y[4]+=record[4*t+1];y[5]+=record[4*t+2];
     }
     y[0]/=len;y[1]/=len-skip;y[2]/=len-skip;
   }
   assert(t==nt);
   hash.brain(*b);hash.finish(hashes+(health?0:64));
   stats[0]=torque;stats[1]=b->active;stats[2]+=w->checks;stats[3]+=w->steps;
   assert(stats[0]==0 && stats[2]==(mode==1?size*375*4:0) && stats[3]==nt*4);
   nth_element(times.begin(),times.begin()+nt*99/100,times.end());
   stats[4]=times[nt*99/100];stats[5]=*max_element(times.begin(),times.end());
   stats[6]=b->g.theta;stats[7]=b->g.bal;
 }
 mj_deleteModel(model);
}
