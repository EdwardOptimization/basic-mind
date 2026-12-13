// Offline forensic reader. No simulator, controller, original accounting, or CUDA dependencies.
#include "readback.h"
#include <cstdio>
#include <exception>
#include <atomic>
namespace examine {
using namespace receipt;
using U=uint32_t;
enum Index {
    AT_RISK,SURVIVOR,BEGIN,END,NET,TICKS,MOVES,CONTACT,FOOD,INJURY,BASE,UPKEEP,THINK,MOTION,
    HITS,HEAVY,PLANS,VETO,KNOWN,KNOWNVETO,DANGER,DANGERVETO,
    INIT,EVICT,FOLDS,BRANCH,SLEEP,WAKE,ACTIVE,OCCUPIED,PARENT,TRANSITION,GAP,FORECAST,CORRECT,
    FRONT,BACK,WAIT,OBSERVED,PAIRS_FRESH,FRESH_HARM,PAIRS_PARALLEL,PARALLEL_HARM,
    PAIRS_AWAKE,AWAKE_HARM,DRAWS,WITHDRAW,SHARED,PAIR_NONZERO,READY,BACK_SAMPLES,
    RISK_COST,BRANCH_HITS,BRANCH_HEAVY,UNITS
};
constexpr int PERIODS=12;
static_assert(UNITS==54);
struct Panel{U key,kind,attempts,flips,failure,special,dice,first;};
static U noise(U seed,int index,int stream){
    U x=seed+U(index)*0x9e3779b9+U(stream)*0x6c8e9cf5;
    x=(x^(x/65536))*0x7feb352dU;x=(x^(x/32768))*0x846ca68bU;
    return x^(x/65536);
}
struct Oracle {
    Panel w;
    int edges[6],gates[5][3],poison[5],danger[5][6];
    int room=0,relay=0,motor=0,law=0,sw=0;
    bool passed=false,rich=false;
    Oracle(Panel p,const int* schedule):w(p){
        for(int j=1;j<=6;j++){
            edges[j-1]=j*192+(noise(p.key,j,405)&31);
            need(edges[j-1]==schedule[j-1]);
        }
        need(w.first==U(edges[0]));
        for(int i=0;i<5;i++){
            poison[i]=1+int(noise(p.key,i,410)%5);
            int mask=0;
            for(int j=0;j<3;j++){
                int rank=noise(p.key,i,411+j)%(4-j);
                int a=0;
                for(int step=0;step<4;step++)if(((mask>>step)&1)==0){
                    if(!rank){
                        a=(poison[i]+step)%5+1;mask|=1<<step;break;
                    }
                    --rank;
                }
                need(a!=0&&a!=poison[i]);gates[i][j]=a;
            }
            need(gates[i][0]!=gates[i][1]&&gates[i][0]!=gates[i][2]&&gates[i][1]!=gates[i][2]);
            for(int u=1;u<=5;u++)danger[i][u]=1+int((noise(p.key,i,414)%5+(u-1)*(1+noise(p.key,i,415)%4))%5);
        }
    }
    void begin(int attempt,bool wind){
        int n=w.kind==3?0:w.kind==1?6:2;
        if(sw<n&&attempt>=edges[sw])++sw;
        law=(sw&1)?1:(w.kind==2&&sw==2?2:0);
        room=noise(w.key,attempt,403)&1;
        rich=(w.kind==3)||(wind&&sw);
        passed=false;
    }
    int move(int step,int tick,int actual){
        if(step%2==0){
            motor=actual;
            return 0;
        }
        bool late=step==3;
        int at=late?relay:room;
        if(!late){
            int index=(motor+actual*2+int(noise(w.key,room,418)%3))%3;
            relay=2+index;
        }
        if(motor==0||!actual)return 1;
        int bonus=late?(law&&!rich?24:40):(law&&!rich?16:28);
        if(!rich){
            const int bad=danger[at][motor];
            if(actual==bad||motor==poison[at])return noise(w.key,tick/4,420+late)%32==0?-192:-48;
            const bool key=(actual==bad%5+1||actual==(bad+1)%5+1);
            const int* r=gates[at];
            const bool right=late?(passed&&(motor==r[0]||motor==r[1])):(motor==r[law]);
            if(!key||!right)return 2;
        }
        if(!late)passed=true;
        return bonus;
    }
};
struct Segment{
    int v[UNITS];
    int first,limit,initial=-1;
    bool set(int a,int b){
        first=a;limit=b;v[WAIT]=v[OBSERVED]=b-a;
        return true;
    }
    void add(int clock,int index,Record r,int before,int after,bool advanced,bool created,bool parallel,bool recovered){
        if(index<first||index>=limit)return;
        if(initial<0){
            initial=before;v[BEGIN]=before;v[AT_RISK]=1;
        }
        v[END]=after;v[SURVIVOR]=after>0;v[NET]=after-initial;
        v[TICKS]++;v[MOVES]+=r.touched();v[CONTACT]+=r.pay();
        v[FOOD]+=64*std::max(0,r.value());v[INJURY]+=64*std::max(0,-r.value());
        v[BASE]+=40;v[UPKEEP]+=r.fee();v[THINK]+=r.mind()*6;v[MOTION]+=r.cost();
        v[HITS]+=r.value()<0;v[HEAVY]+=r.value()<=-192;
        v[PLANS]+=r.mind();v[VETO]+=r.veto();
        bool known=(r.forecast&192)!=0,danger=(r.forecast&65280)!=0;
        v[KNOWN]+=known;v[KNOWNVETO]+=known&&r.veto();v[DANGER]+=danger;v[DANGERVETO]+=danger&&r.veto();
        v[INIT]+=r.grow();v[EVICT]+=r.evict();v[FOLDS]+=r.retire();v[BRANCH]+=r.branch();
        v[SLEEP]+=r.sleep()+r.change();v[WAKE]+=r.wake();v[ACTIVE]+=r.awake();v[OCCUPIED]+=r.used();
        v[PARENT]+=r.parents();v[TRANSITION]+=r.updated();v[GAP]+=r.neutral();v[FORECAST]+=r.known();
        v[CORRECT]+=r.accurate();v[SHARED]+=r.scar();
        if(r.touched()){
            v[DRAWS]+=r.selected()!=0;v[WITHDRAW]+=r.selected()==0;
            if(r.pay()){
                bool last=clock==3;
                v[PAIR_NONZERO]+=r.value()!=1;
                v[PAIRS_FRESH]+=created;v[FRESH_HARM]+=created&&r.value()<0;
                v[PAIRS_PARALLEL]+=parallel;v[PARALLEL_HARM]+=parallel&&r.value()<0;
                v[PAIRS_AWAKE]+=recovered;v[AWAKE_HARM]+=recovered&&r.value()<0;
                v[RISK_COST]+=64*(parallel?std::max(0,-r.value()):0);
                v[BRANCH_HITS]+=parallel&&r.value()>=12;v[BRANCH_HEAVY]+=parallel&&r.value()<=-192;
                v[BACK_SAMPLES]+=last;
                if(last&&advanced)v[READY]++;
                if(r.value()>=12){
                    if(last){++v[BACK];v[OBSERVED]=std::min(v[OBSERVED],index-first);}
                    else ++v[FRONT];
                }
            }
        }
    }
    void report(int* result){
        if(v[SURVIVOR])v[WAIT]=v[OBSERVED];
        need(v[NET]==v[FOOD]-v[INJURY]-v[BASE]-v[UPKEEP]-v[THINK]-v[MOTION]);
        need(v[READY]>=v[BACK]);
        need(v[UPKEEP]==2*v[ACTIVE]+v[PARENT]);
        need(v[DRAWS]+v[WITHDRAW]==v[MOVES]);
        std::copy(v,v+UNITS,result);
    }
};
static void restore(const Record* events,Panel spec,const int* edges,int mode,bool comfort,int* counts,int* window){
    Oracle land(spec,edges);
    Segment ranges[PERIODS]{};
    const int n=spec.attempts,start=edges[0];
    ranges[0].set(0,n);ranges[1].set(0,start);ranges[2].set(start,n);
    ranges[3].set(start-128,start);ranges[4].set(0,128);ranges[5].set(n-128,n);
    const int transitions=spec.kind==1?6:spec.kind==3?1:2;
    for(int j=0;j<transitions;j++)ranges[6+j].set(edges[j],edges[j]+128);
    Account book{};
    bool fresh=false,parallel=false,woke=false;
    for(int t=0;t<4*n;t++){
        const Record& d=events[t];
        int enter=book.fuel;
        book.step(d);
        if(!d.present())continue;
        int attempt=t/4,part=t%4;
        if(!part)land.begin(attempt,comfort);
        if(!(part%2))fresh=parallel=woke=false;
        if(t>=4*start){
            if(mode==1)need(!d.mind()&&!d.veto());
            if(mode==4)need(!d.veto());
            if(mode==2)need(!(d.wake()||d.change()||d.branch()||d.sleep()));
            if(mode==6)need(!d.scar());
        }
        fresh|=d.grow();parallel|=d.branch();woke|=d.wake();
        if(d.touched()){
            need(d.act_word()==d.selected()+1&&d.pay()==t%2);
            int predicted=land.move(part,t,d.act_word()-1);
            need(predicted==d.value());
            if(part%2==1&&!d.fatal())need(d.issued()==2);
        }
        for(auto& h:ranges)h.add(part,attempt,d,enter,book.fuel,land.rich||land.passed,fresh,parallel,woke);
    }
    book.settle();
    std::copy(book.total,book.total+36,counts);
    for(int l=0;l<PERIODS;l++)ranges[l].report(window+l*UNITS);
    if(!comfort&&spec.kind!=3)for(auto& span:ranges)need(span.v[BACK]<=span.v[FRONT]);
    need(ranges[0].v[NET]==ranges[1].v[NET]+ranges[2].v[NET]);
    need(ranges[0].v[NET]==book.total[0]-32768);
    need(ranges[1].v[SURVIVOR]==ranges[2].v[AT_RISK]);
}
extern "C" int recount(const Record* data,const Panel* spec,const int* law,const int* plan,
                       int m,int n,int steps,int units,int* table,int* sheet){
    if(units!=UNITS)return -1;
    std::atomic<int> error{0};
    #pragma omp parallel for schedule(dynamic,8)
    for(int i=0;i<m*n;i++){
        try{
            int world=i%n,profile=i/n;
            need(steps==int(4*spec[world].attempts));
            restore(data+size_t(i)*steps,spec[world],law+world*6,plan[profile*3+1],plan[profile*3+2],
                    table+36*i,sheet+size_t(i)*PERIODS*UNITS);
        }catch(const std::exception&){
            if(!error.exchange(1))std::fprintf(stderr,"record failed physical reconstruction at row %d\n",i);
        }
    }
    return error.load();
}
} // examine

