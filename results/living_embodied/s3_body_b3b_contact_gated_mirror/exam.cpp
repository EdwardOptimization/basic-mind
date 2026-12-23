#include "native.cpp"
// Commands and target indices belong to the experiment, never to Body.
static int upper(const R* q){
 R w=q[3],x=q[4],y=q[5],z=q[6],v[]={2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)};
 int j=0;
 for(int k=1;k<3;k++)if(std::abs(v[k])>std::abs(v[j]))j=k;
 return 2*j+(v[j]<0);
}
static bool held(const R* q,bool hand){
 return hand?(sq(q[0])+sq(q[1])<.007225&&q[2]>.015&&q[2]<.135):(1-2*(sq(q[4])+sq(q[5]))>0);
}
extern "C" void exam(const char* path,int count,int n,const float* dna,const float* packets,const int* jobs,int length,R* out,unsigned char* hashes,int mode,int heavy){
 char msg[2048];
 auto model=mj_loadXML(path,nullptr,msg,sizeof(msg));
 assert(model&&model->nu==n&&n<=C&&model->opt.cone==1&&model->opt.timestep==.005&&mj_version()==mjVERSION_HEADER&&model->nv==n+6&&model->opt.solver==2);
 model->opt.iterations=24;
 for(int c=0;c<n;c++)assert(model->jnt_dofadr[model->actuator_trnid[2*c]]==6+c);
 bool hand=n>=16,inj=(mode==1||mode==2);
 int start=hand?1800:1950,width=hand?4:2;
 int dirs=hand?(length-1200)/100:6;
 assert(inj?length==start+(hand?1500:3000):dirs<=14);
 if(heavy){
    assert(!hand&&model->jnt_bodyid[0]==1);
    model->body_mass[1]*=2.5;
    for(int j=3;j<6;j++)model->body_inertia[j]*=2.5;
    auto d=mj_makeData(model);mj_setConst(model,d);mj_deleteData(d);
 }
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<count;i++){
  const int* job=jobs+3*i;
  auto m=mj_copyModel(nullptr,model);
  auto d=mj_makeData(m);
  Body b{};Meter first{},again{};
  b.init(dna+76*job[0]);
  R *r=out+64*i;
  R life=0,readok=0,stop=0,energy=0,vec[6][3]{},cos6=0;
  int face=0,flips=0,valid=0;
  SHA256_CTX h;SHA256_Init(&h);
  for(int t=0;t<length;t++){
    const float* a=packets+(job[1]*length+t)*32;
    int cut=int(a[31]);
    bool sever=inj&&t>=start&&t<start+1500;
    if(inj&&(t==start||t==start+1500))for(int c=cut;c<cut+width;c++){
      assert(c>=0&&c<n&&model->actuator_gear[6*c]!=0);
      m->actuator_gear[6*c]=sever?0:model->actuator_gear[6*c];
      if(!hand)m->dof_damping[6+c]=sever?10:model->dof_damping[6+c];
    }
    R y[3+3*C];velocity(hand,d->qpos,d->qvel,y);
    for(int c=0;c<n;c++){y[3+c]=d->qvel[6+c];y[3+n+c]=d->qfrc_constraint[6+c];y[3+2*n+c]=d->qpos[7+c];}
    R sense[3+3*C];
    for(int j=0;j<3+3*n;j++)sense[j]=y[j]*(mode==5?2:1);
    bool explore=t<1200||(inj&&t>=start);
    bool learn=explore&&mode!=3&&!(mode==2&&t>=start);
    float z[]={a[0],a[1],a[2]};
    if(mode==4&&t>=1200){z[0]=a[2];z[1]=a[0];z[2]=a[1];}
    b.step(n,t,job[2]&&mode!=6,explore,learn,sense,z,a+3);
    assert(std::isfinite(norm2(b.act,n)+b.surp+norm2(y,3+3*n)));
    if(inj){
        if(t<start+1500)first.add(b,t,n,a,d->qpos,y);
        else again.add(b,t-1500,n,a,d->qpos,y);
    }else{
        R ok=held(d->qpos,hand);
        life+=ok;
        if(t>=1200&&t<1200+dirs*100){
          readok+=ok;
          energy+=norm2(b.act,n)/n;
          int j=int(a[30]);assert(j>=0&&j<dirs);
          if(t%100==0){face=upper(d->qpos);valid=1;}
          valid&=bool(ok);
          if(t%100==99&&valid&&face!=upper(d->qpos))flips++;
          if(!hand||t%100>=10){
            R proj=0;
            for(int l=0;l<3;l++){
               proj+=y[l]*a[l];
               if(j<6)vec[j][l]+=ok*y[l];
            }
            r[10+j]+=ok*proj*(hand?2/(norm2(y,3)+1+1e-8):1);
          }
        }else if(t>=1800)stop+=norm2(y,3);
    }
    for(int c=0;c<n;c++)d->ctrl[c]=(hand?.32:.68)*b.act[c];
    for(int s=0;s<4;s++){
     mj_step(m,d);
     if(sever)for(int c=cut;c<cut+width;c++){
       assert(d->qfrc_actuator[6+c]==0&&m->actuator_gear[c*6]==0);
       first.count++;
     }
     if(inj&&t>=start+1500)for(int c=cut;c<cut+width;c++)
       assert(m->actuator_gear[c*6]==model->actuator_gear[c*6]&&m->dof_damping[6+c]==model->dof_damping[6+c]);
     first.nc=std::max(first.nc,R(d->ncon));first.ne=std::max(first.ne,R(d->nefc));
     for(int j=0;j<d->nisland;j++)first.it=std::max(first.it,R(d->solver_niter[j]));
     SHA256_Update(&h,d->qpos,m->nq*sizeof(R));SHA256_Update(&h,d->qvel,m->nv*sizeof(R));
     SHA256_Update(&h,d->qfrc_actuator,m->nv*sizeof(R));
     for(int l=0;l<mjNWARNING;l++)assert(!d->warning[l].number);
    }
    SHA256_Update(&h,d->ctrl,n*sizeof(R));
  }
  SHA256_Update(&h,&b,sizeof(b));SHA256_Final(hashes+32*i,&h);
  if(inj){
    first.finish(r,start+1500,hand);
    if(!hand)again.finish(r+32,1500,hand);
  }else{
    bool strict=readok==dirs*100;
    R sum=0,prod=1;
    for(int j=0;j<dirs;j++){
      r[10+j]/=hand?90:100;
      strict&=r[10+j]>0;
      r[5]+=r[10+j]/dirs;
      if(j<6){
        R v=std::sqrt(norm2(vec[j],3));
        if(v>0)cos6+=(1-2*(j%2))*vec[j][j/2]/v/6;
      }else r[8]+=r[10+j]/(dirs-6);
    }
    for(int j=0;j<3;j++){
      R x=.5*(r[10+j*2]+r[11+j*2]);
      sum+=x;prod*=std::max(0.,x);
    }
    r[0]=.25*(sum/3)+.75*std::cbrt(prod);r[1]=std::sqrt(stop/150);r[2]=life/length;
    r[3]=cos6;r[4]=strict&&(hand||r[1]<.05);r[6]=flips>0;r[7]=readok/(100*dirs);r[9]=energy/(100*dirs);
    r[24]=first.nc;r[25]=first.ne;r[26]=first.it;r[27]=flips/R(dirs);
  }
  mj_deleteData(d);mj_deleteModel(m);
 }
 mj_deleteModel(model);
}
