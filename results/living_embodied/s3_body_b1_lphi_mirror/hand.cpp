#include "body.hpp"
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <cassert>
#include <cstring>
static_assert(mjVERSION_HEADER==4002000 && sizeof(mjtNum)==8);
extern "C" void probe(const char* file,int n,const float* dna,const int* arms,const int* order,const double* targets,const float* noise,R* out,unsigned char* hash){
 char err[2000];
 auto m=mj_loadXML(file,nullptr,err,sizeof(err));
 assert(m&&m->nu==n&&m->opt.timestep==.005&&m->opt.cone==1&&m->opt.iterations==16&&std::abs(m->body_mass[1]-.06)<1e-12);
 for(int c=0;c<n;c++)assert(m->jnt_dofadr[m->actuator_trnid[2*c]]==6+c);
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<96;i++){
    int s=i%16,g=i/16;
    Body learned{};
    learned.init(dna+g*72);
    auto life=mj_makeData(m);mj_forward(m,life);
    SHA256_CTX h;SHA256_Init(&h);
    double* row=out+i*8;
    for(int r=0;r<42;r++){
      bool read=r>=28;
      Body copy=learned;
      Body& b=read?copy:learned;
      auto d=read?mj_copyData(nullptr,m,life):life;
      int j=order[42*s+r];
      auto goal=targets+3*j;
      float z[3]={float(goal[0]),float(goal[1]),float(goal[2])};
      int length=r<14?500:read?200:150;
      int start=r<14?r*500:read?9100:7000+(r-14)*150;
      double k=0,cosine=0,up=0;
      for(int t=0;t<length;t++){
        R y[3+2*C],rot[9];
        mju_quat2Mat(rot,d->qpos+3);
        mju_mulMatVec3(y,rot,d->qvel+3);
        for(int c=0;c<n;c++){y[3+c]=d->qvel[6+c];y[3+n+c]=d->qfrc_actuator[6+c];}
        if(read&&sq(d->qpos[0])+sq(d->qpos[1])<.007225&&d->qpos[2]>.015&&d->qpos[2]<.135){
          up++;
          R dot=mju_dot3(y,goal),vv=mju_dot3(y,y),zz=mju_dot3(goal,goal);
          k+=2*dot/(vv+zz+1e-8);
          if(vv>0)cosine+=dot/std::sqrt(vv*zz);
        }
        b.step(n,start+t,arms[g],!read,!read,y,z,noise+(s*9300+start+t)*24);
        for(int c=0;c<n;c++)d->ctrl[c]=.32*b.act[c];
        SHA256_Update(&h,d->ctrl,n*sizeof(R));
        for(int l=0;l<4;l++){
          mj_step(m,d);
          for(auto &w:d->warning)assert(!w.number);
          SHA256_Update(&h,d->qpos,(7+n)*sizeof(R));SHA256_Update(&h,d->qvel,(6+n)*sizeof(R));
          SHA256_Update(&h,d->qfrc_actuator,(6+n)*sizeof(R));
        }
      }
      if(read){
        k/=length;cosine/=length;
        row[0]+=k/14;
        if(j<6)row[1+j%3]+=k/2;
        row[4]+=cosine/14;row[5]+=double(k>=.2&&cosine>=.5)/14;
        row[6]+=up/(14*length);
        if(j>=6)row[7]+=k/8;
        assert(!memcmp(b.spin,learned.spin,sizeof b.spin)&&!memcmp(b.inv,learned.inv,sizeof b.inv)&&!memcmp(b.fwd,learned.fwd,sizeof b.fwd));
        mj_deleteData(d);
      }
      SHA256_Update(&h,&b,sizeof b);
    }
    SHA256_Final(hash+32*i,&h);mj_deleteData(life);
 }
 mj_deleteModel(m);
}
