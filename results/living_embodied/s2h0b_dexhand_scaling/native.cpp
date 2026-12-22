#include "brain.hpp"
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <omp.h>
#include <cstring>
#include <chrono>
#include <cstdio>
using namespace infant;
static_assert(mjVERSION_HEADER==4002000 && sizeof(mjtNum)==8);
#ifdef NDEBUG
#error Require assertions
#endif
struct Digest {
 SHA256_CTX c;
 Digest(){assert(SHA256_Init(&c));}
 template<typename T>void add(const T* a,int n){assert(SHA256_Update(&c,a,sizeof(T)*n));}
 void finish(unsigned char* out){assert(SHA256_Final(out,&c));}
};
struct World {
 mjModel *m;
 mjData *d;
 int n;
 Brain b;
 double last[24]{},prevK=0;
 int checks=0;
 World(mjModel *base,const float *dna,int arm,int cap):
 m(mj_copyModel(nullptr,base)),d(mj_makeData(m)),n(m->nu),b(n,dna,arm,cap){
   mj_resetData(m,d);mj_forward(m,d);
 }
 World(const World& w):m(mj_copyModel(nullptr,w.m)),d(mj_makeData(m)),n(w.n),b(w.b),prevK(w.prevK){
   mj_copyData(d,m,w.d);std::copy_n(w.last,n,last);
 }
 ~World(){mj_deleteData(d);mj_deleteModel(m);}
 void injury(int mask){
   for(int j=0;j<n;j++){
     bool cut=mask&(1<<j);
     m->actuator_gear[j*6]=cut?0.:1.;
     m->dof_damping[6+j]=cut?.48:.024;
   }
 }
 void obs(double*x){
   for(int i=0;i<n;i++){x[i]=d->qpos[7+i];x[n+i]=d->qvel[6+i];x[2*n+i]=last[i];}
   double R[9];mju_quat2Mat(R,d->qpos+3);
   double*y=x+3*n;
   mju_mulMatVec3(y+3,R,d->qvel+3);
   for(int j=0;j<3;j++){y[j]=d->qvel[j];y[j+6]=d->qpos[j];y[j+9]=-R[6+j];}
   y[12]=R[0];y[13]=R[1];
 }
 bool up(){
   auto q=d->qpos;
   return q[0]*q[0]+q[1]*q[1]<.007225&&q[2]>.015&&q[2]<.135;
 }
 void step(int mask,Digest& h){
   for(int j=0;j<n;j++){assert(std::isfinite(last[j]));d->ctrl[j]=.32*last[j];}
   for(int i=0;i<4;i++){
     mj_step(m,d);
     for(auto &w:d->warning)assert(!w.number);
     for(int j=0;j<n+6;j++){
       assert(std::isfinite(d->qpos[j])&&std::isfinite(d->qvel[j])&&std::isfinite(d->qacc[j])&&std::isfinite(d->qfrc_actuator[j]));
       if(j>=6 && (mask&(1<<(j-6)))){assert(d->qfrc_actuator[j]==0.);checks++;}
     }
     assert(std::isfinite(d->qpos[n+6]));
     h.add(d->qpos,n+7);h.add(d->qvel,n+6);h.add(d->qfrc_actuator+6,n);
   }
 }
};
void frozen(const Brain &b,const Brain &ref,bool pure){
 #define SAME(f) assert(!memcmp(&b.f,&ref.f,sizeof(b.f)))
 SAME(value);
 for(int j=0;j<b.n;j++){
   SAME(a[j].syn);
   if(pure){SAME(a[j].velocity);SAME(a[j].color);SAME(a[j].r);SAME(a[j].out_ema);SAME(a[j].prev);SAME(a[j].q);SAME(a[j].power);SAME(a[j].cross);}
 }
 if(pure){
   SAME(center);SAME(beta);SAME(nov);SAME(cooldown);SAME(active);SAME(imu);SAME(self_rms);SAME(other_rms);SAME(smooth);SAME(baseline);
 }
 #undef SAME
}
constexpr int L=375,F=11;
using Clock=std::chrono::steady_clock;
// columns U, K, cos, relative error, pass, active, remodeling per channel, checks, control ticks retained, raw projection, cumulative substeps
void phase(World &w,int begin,int num,int mode,int wound,const double *targets,const int *order,
           const double *eps,double *out,double *series,int *nsec,unsigned char *hash){
 const bool read=begin==64;
 Digest h;
 auto &b=w.b;
 Brain saved=b;
 int mask=0;
 for(int seg=0;seg<num;seg++){
   if(wound && seg==0){mask=wound;w.injury(mask);}
   if(wound && seg==24){mask=0;w.injury(0);}
   if(mode==1&&seg+begin==8)saved=b;
   int id=order[seg+begin];
   int cue=mode==2?(id+7)%32:id;
   Z z{},goal{};
   for(int j=0;j<6;j++){
     goal[j]=targets[6*id+j]*(mode==3?2.:1.);
     z[j]=targets[6*cue+j]*(mode==3?2.:1.);
   }
   double retain=0,K=0,cosine=0,err=0,remodel=0,proj=0;
   int before=w.checks;
   for(int t=0;t<L;t++){
     int i=seg*L+t,idx=begin*L+i;
     double x[86];
     w.obs(x);
     bool plastic=!read && (mode!=1 || idx<8*L);
     auto start=Clock::now();
     b.tick(x,read?eps:eps+idx*24,w.last,!read,plastic,z,0.);
     nsec[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
     assert(nsec[i]>=0);
     if(!plastic)assert(!b.remodel_total);
     remodel+=b.remodel_total;
     series[2*i]=b.active;series[2*i+1]=b.remodel_total;
     h.add(x,3*w.n+14);h.add(w.last,w.n);h.add(z.data(),6);h.add(series+2*i,2);
     double vv=0,zz=0,dot=0;
     for(int j=0;j<6;j++){
       double s=x[3*w.n+j],a=j<3?1.:.045;
       vv+=a*a*s*s;zz+=a*a*goal[j]*goal[j];dot+=a*a*s*goal[j];
     }
     bool up=w.up();
     retain+=up;
     if(zz>0){
       double raw=2*dot/(vv+zz);
       K+=up?std::max(0.,raw):0.;
       proj+=up?raw:0.;
       cosine+=vv>0?dot/std::sqrt(vv*zz):0.;
       err+=std::sqrt(std::max(0.,1.-raw));
     }else{
       double brake=w.prevK>=.2?.0001/(.0001+vv):0.;
       K+=up?brake:0.;
       err+=std::sqrt(1.-brake);
     }
     w.step(mask,h);
   }
   if(!read && mode==1 && begin+seg>=8)frozen(b,saved,false);
   if(read)frozen(b,saved,true);
   w.prevK=K/L;
   double *r=out+F*seg;
   r[0]=retain/L;r[1]=w.prevK;r[2]=cosine/L;r[3]=err/L;
   r[4]=retain==L&&err/L<=.75&&(id==12?w.prevK>=.5:r[2]>=.5);
   r[5]=b.active;r[6]=remodel;r[7]=w.checks-before;r[8]=retain;r[9]=proj/L;r[10]=(seg+begin+1)*L*4;
   assert(r[7]==__builtin_popcount(mask)*L*4);
   h.add(r,F);
 }
 h.finish(hash);
}
extern "C" void evaluate(int n,int count,int exam,int lesion,const int* jobs,const float *dna,const double* targets,
 const int *order,const double* noise,double* out,double *series,int *ns,unsigned char *sha){
 assert(mj_version()==mjVERSION_HEADER&&(n==16||n==20||(exam&&n==24)));
 char path[64],err[2000]{};
 snprintf(path,sizeof(path),"raw/hand%d.xml",n);
 auto base=mj_loadXML(path,nullptr,err,sizeof(err));
 assert(base&&base->nu==n&&base->opt.cone==1&&base->opt.iterations==8&&base->opt.timestep==.005&&std::abs(base->body_mass[1]-.06)<1e-12);
 int N=exam?(lesion?128:96):24;
 #pragma omp parallel for schedule(dynamic,1) num_threads(32)
 for(int j=0;j<count;j++){
   auto p=jobs+6*j;
   int arm=p[0],cap=p[1],mode=p[2],s=p[3],g=p[4],mask=p[5];
   World w(base,dna+G*g,arm,cap);
   auto run=[&](World &u,int begin,int num,int off,int k,int cut){
     int pos=j*N+off;
     phase(u,begin,num,mode,cut,targets,order+s*(exam?96:24),noise+s*(exam?64:24)*L*24,
           out+F*pos,series+2*L*pos,ns+L*pos,sha+(j*(exam?(lesion?4:3):1)+k)*32);
   };
   if(!exam)run(w,0,24,0,0,0);
   else{
     run(w,0,32,0,0,0);
     if(lesion){World injured(w);run(injured,32,32,96,3,mask);}
     run(w,32,32,32,1,0);
     World clone(w);run(clone,64,32,64,2,0);
     frozen(clone.b,w.b,true);
   }
 }
 mj_deleteModel(base);
}
