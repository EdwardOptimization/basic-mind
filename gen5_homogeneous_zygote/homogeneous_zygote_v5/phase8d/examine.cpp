// Examinees see signed pins and one scalar ledger. This translation unit alone
// owns the sealed plants and any privileged telemetry or mechanical shadows.
#include "../phase8b/plants.hpp"
#include "../phase8b/scratch.hpp"
#include "tariff.hpp"
#include <array>
#include <cassert>
#include <fstream>
#include <iostream>
#include <memory>
#include <omp.h>
#include <vector>
using namespace assays;
using anonymous_bus::Socket;
static_assert(anonymous_bus::FULL==AWAKE && sizeof(tide::DNA)==80);
constexpr int ARMS=16,NW=256;
constexpr int CAPS[ARMS]={1,4,16,64,256,1,16,64,256,1,256,256,256,256,256,0};
constexpr int CUTS[ARMS]={0,0,0,0,0,0,0,0,0,0,tide::Fixed,tide::Isolate,tide::Synchronize,tide::StopRate,0,0};
enum Field {
    uid,arm,round_id,inputs,outputs,active,live,broken,starved,solved,issued,integrated,
    consumed,foods,rent,energy,effort,peak,impulse,passes,taps,level,max_level,limit_value,delayin,delayout,
    ticks_total,temp_flux,rewired,work,N,edges,internal,receptors,effectors,cell_time,link_time,
    divisions,losses,joins,drops,blocks,native_bill,peak_n,peak_edges,peak_muscle,peak_inputs,
    max_inputs,used_axes,max_units,changed,nonzero,first_hit,after_hit,lead_force,lead_flux,
    forward,post_forward,hits_end,neutral_fork,neutral_broken,neutral_ticks,neutral_peak,
    due_substeps,timing,fcount
};
struct Line{double x[fcount];unsigned char sha[32],state[32],neutral[32];};
static_assert(sizeof(Line)==fcount*8+96);
enum Channel{world,trial,tick,actual_sub,cmd0,cmd1,cmd2,cmd3,out0,out1,out2,out3,
    max_force,end_force,safety,meter_in,net_in,reserve,goal,fractured,progress,speed,drive,
    population,terminals,nchannels};
struct Step{double x[nchannels];};
static_assert(sizeof(Step)==nchannels*8);
struct Bank {tide::DNA genes[3];};
static tide::DNA draw(U id){
    tide::DNA g{};U state=mix(id^0xc78dd4f3u);
    for(auto& b:g.x)b=int(tide::roll(state)%128)-64;
    return g;
}
// Exact fork after the crossing tick. Future zero public commands retain
// the physical actuator delay, offset, velocity and already queued orders.
void shadow(Plant& origin,Plant& fork,int t,double* r,unsigned char* checksum){
    assert(origin.m&&origin.hit);
    fork.reset(origin.lap);
    mj_copyData(fork.d,origin.m,origin.d);
    std::memcpy(fork.queue,origin.queue,sizeof(origin.queue));
    std::memcpy(fork.buffer,origin.buffer,sizeof(origin.buffer));
    std::memcpy(fork.out,origin.out,sizeof(origin.out));
    fork.previous=origin.previous;fork.hit=origin.hit;fork.exposed=origin.exposed;
    fork.last_force=origin.last_force;fork.last_load=origin.last_load;
    r[neutral_fork]=1;
    int zero[MA]={};Proof h;
    for(int i=t+1;i<STEPS;i++){
        Incident e=fork.advance(i,zero,h);r[neutral_ticks]+=e.ticks;
        r[neutral_peak]=max(r[neutral_peak],e.peak);
        if(e.shattered){r[neutral_broken]=1;break;}
    }
    h.finish(checksum);
}
void census(const Socket& a,double *r,unsigned char* digest){
    auto& p=a.p;
    r[N]=p.n;r[edges]=meter::live(p);r[internal]=p.bonded-p.pruned;
    r[receptors]=tide::peripheral(p)/4-p.muscular;r[effectors]=p.muscular;
    Proof h;h.put(&p,1);h.push(a.stock);h.push(a.flux);h.push(a.balance);h.finish(digest);
    for(int i=0;i<p.n;i++){
        auto& c=p.z[i];
        auto used=[&](const tide::Edge& e){return e.w!=0||e.mu!=0||e.trace!=0||e.rw!=0||e.rm!=0;};
        if(c.na)r[changed]+=used(c.aff);
        if(c.no)r[changed]+=used(c.out);
        for(int j=0;j<c.degree;j++)r[changed]+=used(c.in[j]);
    }
}
int coverage(const Socket& a){
    U bits=0;
    for(int i=0;i<a.p.n;i++)if(a.p.z[i].na){
        int b=a.p.z[i].aff.src;
        bits|=1u<<(b%a.ns);bits|=1u<<((b+1+b/a.ns)%a.ns);
    }
    return __builtin_popcount(bits);
}
void lifetime(Plant& env,Plant* fork,int row,const Bank& bank,Line* log,std::vector<Step>& steps){
    const int ni=env.ns,no=env.na;U id=env.seed,tag=mix(0x7d89a39bu^id);
    const auto dna=row==14?draw(id):bank.genes[row==9?2:int(row>=5&&row<9)];
    bool es=row==15;
    scratch::Search<MS,MA> novice{};Socket o{};
    if(es)novice.birth(ni,no,tag);
    else o.birth(ni,no,tag,CAPS[row],CUTS[row]);
    int charge=AWAKE,cracked=0,empty=0,real=0,sensors=0;
    for(int lap=0;lap<ROUNDS;lap++){
        auto r=log[lap].x;
        r[uid]=id;r[arm]=row;r[round_id]=lap;r[inputs]=ni;r[outputs]=no;r[ticks_total]=real;
        r[broken]=cracked;r[starved]=empty;
        if(empty||cracked)continue;
        env.reset(lap);if(es)novice.explore(lap);
        r[active]=1;r[limit_value]=env.limit;r[delayin]=env.delay_s;r[delayout]=env.delay_a;
        r[rewired]=env.wiring();r[due_substeps]=env.sub;
        Proof trace;trace.push(id);trace.push(lap);
        int start=charge,last=0,axes=0;
        double prev=0,foodprev=0;
        for(int t=0;t<STEPS;t++){
            int seen[MS]={},a[MA]={};env.observe(t,seen);trace.put(seen,ni);
            int fee=0;
            if(es){
                novice.act(seen,lap,a);
                int bundles=((ni+1)*no+germ::K-1)/germ::K;
                fee=3+bundles+int(!real)*bundles*20;
            }else{
                auto& p=o.p;meter::Before before(p);int alive=p.n,died=p.deaths,lost=p.lost,pruned=p.pruned;
                r[native_bill]+=o.act(dna,seen,a);
                fee=before.tax(p,!real);
                r[divisions]+=p.divisions-before.born;r[losses]+=p.deaths-died;
                r[joins]+=meter::joins(p)-before.links+2*int(!real);
                r[drops]+=p.pruned-pruned+(p.lost-lost)/4;
                int ne=meter::live(p);
                r[cell_time]+=p.n;r[link_time]+=ne;r[blocks]+=(ne+3)/4;
                if(!real||alive!=p.n||died!=p.deaths)sensors=coverage(o);
                r[max_inputs]=max(r[max_inputs],double(sensors));
                r[max_units]=max(r[max_units],double(p.muscular));
                if(p.n>r[peak_n]){
                    r[peak_n]=p.n;r[peak_edges]=ne;r[peak_muscle]=p.muscular;r[peak_inputs]=sensors;
                }
            }
            int use=0;real++;
            for(int j=0;j<no;j++){
                assert(abs(a[j])<=1024);use+=a[j]*a[j]/65536;
                axes|=int(a[j]!=0)<<j;
            }
            r[nonzero]+=std::any_of(a,a+no,[](int u){return u!=0;});
            trace.put(a,no);
            auto e=env.advance(t,a,trace);
            int food=int(std::lrint(e.flux)),net=food-fee-8-use;
            trace.push(net);trace.push(e.shattered);trace.push(e.goal);
            r[peak]=max(r[peak],e.peak);r[impulse]+=e.impulse;r[integrated]+=e.ticks;
            r[foods]+=food;r[rent]+=fee;r[consumed]+=8+fee+use;r[effort]+=use;
            r[issued]++;r[passes]+=e.goal;r[taps]+=e.touched;r[work]+=e.kinetic;
            r[level]=e.progress;r[max_level]=max(r[max_level],e.progress);
            r[temp_flux]+=e.flux;last=e.goal;
            double d=env.out[0]*env.side,vel=0;
            if(env.m)vel=env.side*env.d->qvel[env.domain==0?3:2];
            else{
                d=0;
                for(int j=0;j<6;j++)for(int k=0;k<4;k++)d+=env.desired[j]*env.B[j][k]*env.out[k]*env.mode;
            }
            if(r[first_hit]){r[after_hit]++;r[post_forward]+=d;}
            if(e.goal&&!r[first_hit]){
                r[first_hit]=t+1;
                if(row==4&&fork&&!e.shattered&&t+1<STEPS)shadow(env,*fork,t,r,log[lap].neutral);
            }
            r[forward]+=d;
            if(e.shattered){
                r[lead_force]=prev;r[lead_flux]=foodprev;r[hits_end]=e.goal;r[timing]=e.ticks;
            }
            if(row==4){
                steps.emplace_back(Step{});
                auto q=steps.back().x;
                q[world]=id;q[trial]=lap;q[tick]=t;q[actual_sub]=e.ticks;
                for(int j=0;j<no;j++){q[cmd0+j]=a[j];q[out0+j]=env.out[j];}
                q[max_force]=e.peak;q[end_force]=env.last_force;q[safety]=env.limit;
                q[meter_in]=e.flux;q[net_in]=net;q[reserve]=charge;q[goal]=e.goal;q[fractured]=e.shattered;
                q[progress]=e.progress;q[speed]=vel;q[drive]=d;q[population]=o.p.n;q[terminals]=o.p.muscular;
            }
            prev=e.peak;foodprev=e.flux;
            charge+=net;
            if(e.shattered){charge=0;cracked=1;break;}
            if(charge<=0){charge=0;empty=1;break;}
            if(!es){o.feedback(net);assert(o.balance==charge);}
        }
        if(es){
            if(charge)novice.settle(lap,charge-start);
            for(int i=0;i<no;++i)trace.put(novice.theta[i],ni+1);
        }else census(o,r,log[lap].state);
        r[used_axes]=__builtin_popcount(axes);
        r[solved]=last&&charge>0;r[broken]=cracked;r[starved]=empty;r[live]=charge>0;
        r[energy]=charge;r[ticks_total]=real;
        trace.finish(log[lap].sha);
    }
}
int main(int argc,char** argv){
    assert(argc==7&&mj_version()==4000000);
    Bank bank{};
    for(int i=0;i<3;i++){
        std::ifstream f(argv[i+1],std::ios::binary);
        f.read((char*)&bank.genes[i],80);assert(f.good()&&f.peek()==EOF);
    }
    int stride=std::stoi(argv[6]);assert(stride==1||stride==16);
    int n=3*NW/stride;
    std::vector<Line> log(size_t(n)*ARMS*ROUNDS);
    std::vector<std::vector<Step>> monitor(n);
    omp_set_dynamic(0);
#pragma omp parallel num_threads(16)
    {
#pragma omp single
        {assert(omp_get_num_threads()==16);
         std::cout<<"MuJoCo "<<mj_versionString()<<" "<<omp_get_num_threads()<<" threads\n";}
#pragma omp for schedule(dynamic,1)
        for(int idx=0;idx<n;idx++){
            int panel=idx*stride/NW,j=idx*stride%NW;
            U id=81000000u+panel*1000000u+j;
            Plant env(panel,id);
            std::unique_ptr<Plant> fork;
            if(panel<2)fork=std::make_unique<Plant>(panel,id);
            for(int a=0;a<ARMS;a++)
                lifetime(env,fork.get(),a,bank,&log[(idx*ARMS+a)*ROUNDS],monitor[idx]);
        }
    }
    std::ofstream dest(argv[4],std::ios::binary),flow(argv[5],std::ios::binary);
    dest.write((char*)log.data(),log.size()*sizeof(Line));
    for(auto& series:monitor)flow.write((char*)series.data(),series.size()*sizeof(Step));
    dest.close();flow.close();assert(dest.good()&&flow.good());
    std::cout<<log.size()<<" rows "<<sizeof(Line)<<" B "<<sizeof(Step)<<" B telemetry\n";
}
