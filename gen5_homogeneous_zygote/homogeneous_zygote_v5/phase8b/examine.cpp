// Assay executive. The genome's only online input is a signed socket sample and energy change.
#include "plants.hpp"
#include "scratch.hpp"
#include <array>
#include <fstream>
#include <iostream>
#include <vector>
#include <cassert>
#include <omp.h>
using namespace assays;
using namespace germ;
using Organism=Body<MS,MA>;
constexpr int ARMS=7, PANEL=256, GROUPS=3*ARMS+1;
enum Col { domain_id,uid,arm,round_id,inputs,outputs,active,live,broken,starved,solved,
           issued,integrated,consumed,foods,rent,energy,joins,drops,divisions,losses,N,edges,internal,
           receptors,effectors,peak,impulse,passes,taps,level,max_level,limit_value,delayin,delayout,
           participation,relative_entropy,adult_bytes,adult_values,cell_payload,edge_payload,plastic_moves,
           ticks_total,concentration,effort,temp_flux,rewired,cue,openness,work,cell_time,link_time,
           half0, fields=half0+CAP };
struct Line {double x[fields];unsigned char sha[32];};
static_assert(sizeof(Line)==fields*8+32);
struct Stats {
    double loggate[CAP]{}, count[CAP]{};
    U id[CAP]{};
    void gates(const Organism &o,const Work &w) {
        for(int i=0;i<CAP;++i)if(o.cells[i].key){
            if(o.cells[i].key!=id[i]){loggate[i]=count[i]=0;id[i]=o.cells[i].key;}
            for(int k=0;k<K;++k){
                loggate[i]+=std::log1p(-w.rate[i][k]/256.);
                count[i]++;
            }
        }
    }
    void census(const Organism &o,double *r,Proof &p) const {
        double weights[CAP]={},denom=0;
        int ni=0,nr=0,no=0,modified=0;
        auto tape=[&](const Bundle &b){
            p.push(b.on);
            if(b.on){p.put(b.w,K);p.put(b.e,K);for(int a:b.e) modified+=int(a!=0);}
        };
        for(int i=0;i<CAP;++i)if(o.cells[i].key){
            auto &z=o.cells[i];p.push(z.key);p.put(z.s,K);
            assert(count[i]>0 && loggate[i]<0);
            r[half0+i]=std::log(.5)*count[i]/loggate[i];
            for(int j=0;j<o.ns;++j){auto &b=o.input[i][j];tape(b);nr+=b.on;}
            for(int j=0;j<CAP;++j){auto &b=o.inner[i][j];tape(b);ni+=b.on;}
            for(int j=0;j<o.na;++j){
                auto &b=o.output[i][j];tape(b);no+=b.on;
                if(b.on)for(int a:b.w)weights[i]+=abs(double(a));
            }
            denom+=weights[i];
        }
        assert(ni+nr+no==o.edges);
        double h=0;
        for(double x:weights)if(x>0){double f=x/denom;h-=f*std::log(f);}
        r[participation]=h;r[relative_entropy]=(o.n>1?h/std::log(double(o.n)):0.);
        r[openness]=int(denom>0);
        r[plastic_moves]=modified;
        r[internal]=ni; r[receptors]=nr;r[effectors]=no;
        r[N]=o.n;r[edges]=o.edges;
        // Dynamic state only, no alignment, IDs, adjacency masks, energy, cached statistics or vacant slots.
        r[cell_payload]=o.n*K*sizeof(int); r[edge_payload]=o.edges*2*K*sizeof(int);
        r[adult_bytes]=r[cell_payload]+r[edge_payload];
        r[adult_values]=o.n*K+o.edges*2*K;
    }
};
struct Pasture {
    double x=0,y=0;
    void observe(int t,int *seen){
        seen[0]=sample(x);seen[1]=sample(y);seen[2]=sample(.035*std::sin(t*.13));seen[3]=0;
    }
    Incident advance(const int *cmd,Proof &h){
        y=.72*y-.09*x+.022*cmd[0]/1024.;
        x+=y;Incident ev;ev.ticks=1;
        ev.progress=clamp(1.-abs(x),0.,1.);
        ev.flux=62*ev.progress;ev.goal=abs(x)<.09;
        h.push(x);h.push(y); return ev;
    }
};
struct GenomePair { DNA main,one; };
static DNA draw(U seed){
    DNA g;
    for(int i=0;i<16;++i)g.byte[i]=B(mix(seed+0x39ea457bu*(i+1))>>24);
    return g;
}
void lifetime(Plant *plant,int panel,U world,int row,const GenomePair &genomes,Line *log) {
    const int ni=plant?plant->ns:4, no=plant?plant->na:1;
    U tag=mix(0x7d89a39bu^world);
    const DNA dna=row==2?genomes.one:(row==5?draw(mix(world+90063u)):genomes.main);
    const Cut cut=row==1||row==2?Single:(row==3?Pooled:(row==4?Fixed:Intact));
    bool es=row==6;
    Organism o{}; Work buffer{};
    scratch::Search<MS,MA> novice{};
    if(es)novice.birth(ni,no,tag);else o.birth(ni,no,tag);
    int charge=AWAKE,cracked=0,empty=0,real=0;
    for(int lap=0;lap<ROUNDS;++lap) {
        auto r=log[lap].x;
        r[domain_id]=panel; r[uid]=world; r[arm]=row; r[round_id]=lap;r[inputs]=ni;r[outputs]=no;
        r[ticks_total]=real;
        r[broken]=cracked;r[starved]=empty;
        if(empty||cracked)continue;
        Pasture clear;
        if(plant)plant->reset(lap);
        if(es)novice.explore(lap);
        r[active]=1;r[limit_value]=plant?plant->limit:0;
        r[delayin]=plant?plant->delay_s:0;r[delayout]=plant?plant->delay_a:0;
        r[rewired]=plant?plant->wiring():0;
        r[cue]=plant?(panel==2?plant->mode:plant->side):0;
        Stats s;Proof trace;
        trace.push(world);trace.push(lap);
        int last=0,start=charge;
        for(int t=0;t<STEPS;++t){
            int seen[MS]={},a[MA]={};
            if(plant)plant->observe(t,seen);else clear.observe(t,seen);
            trace.put(seen,ni);
            int fee=0;
            if(es){
                novice.act(seen,lap,a);
                int bundles=((ni+1)*no+K-1)/K;
                fee=3+bundles+int(!real)*bundles*20;
            } else {
                Bill b=o.act(dna,cut,seen,buffer);
                fee=b.tax(o.n,o.edges);
                r[joins]+=b.wired;r[drops]+=b.shed;r[divisions]+=b.born;r[losses]+=b.lost;
                for(int i=0;i<no;++i)a[i]=o.command[i];
                s.gates(o,buffer);
                r[cell_time]+=o.n;r[link_time]+=o.edges;
            }
            ++real;int use=0;
            for(int j=0;j<no;++j)use+=a[j]*a[j]/65536;
            trace.put(a,no);
            Incident e=plant?plant->advance(t,a,trace):clear.advance(a,trace);
            int food=int(std::lrint(e.flux)), net=food-fee-8-use;
            trace.push(net);trace.push(e.shattered);trace.push(e.goal);
            r[peak]=max(r[peak],e.peak);r[impulse]+=e.impulse;r[integrated]+=e.ticks;
            r[foods]+=food;r[rent]+=fee;r[consumed]+=8+fee+use;r[effort]+=use;
            r[issued]++;r[passes]+=e.goal;r[taps]+=e.touched;r[work]+=e.kinetic;
            r[level]=e.progress;r[max_level]=max(r[max_level],e.progress);
            r[concentration]+=e.progress;r[temp_flux]+=e.flux;last=e.goal;
            charge+=net;
            if(e.shattered){charge=0;cracked=1;break;}
            if(charge<=0){charge=0;empty=1;break;}
            if(!es)o.feedback(dna,cut,seen,buffer,net);
        }
        if(es){
            if(charge) novice.settle(lap,charge-start);
            for(int i=0;i<no;++i)trace.put(novice.theta[i],ni+1);
        }else s.census(o,r,trace);
        r[solved]=last&&charge>0;
        r[broken]=cracked;r[starved]=empty;r[live]=charge>0;
        r[energy]=charge;r[ticks_total]=real;
        trace.finish(log[lap].sha);
    }
}
int main(int argc,char **argv) {
    assert(argc==5 && mj_version()==4000000);
    GenomePair genes{};
    for(int i=0;i<2;++i){
        std::ifstream f(argv[i+1],std::ios::binary);
        f.read((char*)(i?&genes.one:&genes.main),16);
        assert(f.good() && f.peek()==EOF);
    }
    int threads=std::stoi(argv[4]);
    std::vector<Line> rows(size_t(GROUPS)*PANEL*ROUNDS);
    omp_set_dynamic(0);
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        { std::cout<<"MuJoCo "<<mj_versionString()<<" workers "<<omp_get_num_threads()<<std::endl;
          assert(omp_get_num_threads()==threads); }
#pragma omp for schedule(dynamic,1)
        for(int index=0;index<4*PANEL;++index){
            int panel=index/PANEL,id=index%PANEL;
            U uid=81000000u+panel*1000000u+id;
            Line *p=&rows[(panel*ARMS*PANEL+id*(panel<3?ARMS:1))*ROUNDS];
            if(panel==3)lifetime(nullptr,panel,uid,0,genes,p);
            else {
                Plant env(panel,uid);
                for(int arm=0;arm<ARMS;++arm)lifetime(&env,panel,uid,arm,genes,p+arm*ROUNDS);
            }
        }
    }
    std::ofstream f(argv[3],std::ios::binary);
    f.write((char*)rows.data(),rows.size()*sizeof(Line));f.close();assert(f.good());
    std::cout<<rows.size()<<" records "<<sizeof(Line)<<" bytes/record"<<std::endl;
}
