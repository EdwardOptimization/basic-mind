#pragma once
#include "trial.hpp"
#include <omp.h>
namespace demo42 {
struct Episode {
    int world,src_rule,rec_rule,rec_axis,limb,demo_steps,demo_energy,demo_Z,steps,energy,Z,R,cells,contacts,outer,inner,maint,
        split,axon,terminal,rent,geom,final_n,frac;
};
static_assert(sizeof(Episode)==24*4);
struct Lesson {
    Setup env;
    Closed4Arm guide_map[3];
    int dirs[3];
    void init(int w,Lagoon& native){
        REQUIRE(w>=0);REQUIRE(w<240);
        env.init(w,285230080,285361152,16,native);
        for(int s=0;s<3;s++)guide_map[s].init(env.src,env.born,env.perm_s,s,false);
        for(int j=0;j<3;j++)dirs[j]=env.perm_s[env.order[j]];
    }
};
inline int net_gain(const Animal& a){return a.income-a.loss-51*a.aliveTicks-a.motor-a.rent-a.hurt;}
inline Episode train_episode(const Lesson& study,const local::Network& op,State& work,int src){
    const auto& e=study.env;
    Trial tr{Trained,16,nullptr,&e,false,{},&op};
    work.ag.tissue.start(e.salt);
    diag42::locate("train-demo");
    reset(work,study.guide_map[src].s,Trained);
    auto& a=work.scene.a[0];
    for(int t=0;t<96&&a.e;t++)step(work,tr,t,false,study.dirs[t/32]);
    Episode z{};
    z.world=e.world;z.src_rule=src;z.rec_rule=e.target;z.rec_axis=e.perm_r[e.target];z.limb=e.born.limb;
    z.demo_steps=a.aliveTicks;z.demo_energy=a.e;z.demo_Z=net_gain(a);
    EXACT("train.demo_energy",a.e,pos(BIRTH+z.demo_Z));
    z.rent=a.rent;
    L tmp[12];resources(tmp,work,Trained);
    const auto first=work.meter;
    if(a.e){
        diag42::locate("train-rec");
        reset(work,e.receptor.s,Trained);
        for(int t=0;t<128&&a.e;t++)step(work,tr,t,false,-1);
        resources(tmp,work,Trained);
        z.steps=a.aliveTicks;z.energy=a.e;z.Z=net_gain(a);
        z.R=pos(a.e-BIRTH);z.rent+=a.rent;
        EXACT("train.E",z.energy,pos(BIRTH+z.Z));
        EXACT("train.R",z.R,pos(z.Z));
    }else work.meter={};
    const auto& last=work.meter;
    z.cells=int(first.cells+last.cells);
    z.outer=int(first.exterior+last.exterior);z.inner=int(first.interior+last.interior);
    z.contacts=z.outer+z.inner;z.maint=int(first.maint+last.maint);z.split=int(first.split+last.split);
    z.axon=int(first.axon+last.axon);z.terminal=int(first.terminal+last.terminal);
    z.geom=int(first.geom+last.geom);z.final_n=work.ag.tissue.n;z.frac=work.ag.tissue.frac;
    EXACT("train.rent",z.rent,z.maint+z.split+z.axon+z.terminal);
    EXACT("train.geom",z.geom,0);
    EXACT("train.maint",2048*z.maint+z.frac,z.cells+9*z.outer+4*z.inner);
    return z;
}
// One long-lived CPU worker. Only training bytes are accepted on this channel.
inline void train(){
    std::vector<Lesson> schools(240);
    auto native=std::make_unique<Lagoon>();
    for(int w=0;w<240;w++)schools[w].init(w,*native);
    const int count=6*64;
    std::vector<local::Program> pool(count);
    std::vector<Episode> result(count*12);
    std::vector<std::unique_ptr<State>> threads;
    for(int i=0;i<16;i++)threads.push_back(std::make_unique<State>());
    for(int g=0;g<240;g++){
        int gen=-1;
        REQUIRE(std::fread(&gen,sizeof(gen),1,stdin)==1&&gen==g);
        REQUIRE(std::fread(pool.data(),sizeof(local::Program),count,stdin)==count);
        int base=4*(g%60);
        #pragma omp parallel for schedule(dynamic,1)
        for(int k=0;k<count;k++){
            REQUIRE(omp_get_num_threads()==16);
            State& work=*threads[omp_get_thread_num()];
            local::Network op;op.load(pool[k]);
            diag42::here.phase="train";
            for(int j=0;j<4;j++)for(int s=0;s<3;s++){
                diag42::identify(g*64+k%64,k/64,base+j,5+s);
                result[12*k+3*j+s]=train_episode(schools[base+j],op,work,s);
            }
        }
        REQUIRE(std::fwrite(result.data(),sizeof(Episode),result.size(),stdout)==result.size());
        REQUIRE(std::fflush(stdout)==0);
    }
}
} // namespace demo42
