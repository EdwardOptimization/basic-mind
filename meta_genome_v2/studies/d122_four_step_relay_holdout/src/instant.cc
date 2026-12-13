// Read-only, single-decision diagnostic. No environment, clock schedule, candidate scores,
// or changes to the factual trajectory. Evaluate the settled and unsettled actions as recorded.
#include "witness.h"
namespace instant {
using namespace check2;
struct Trace { I f[30]; };
static_assert(sizeof(Trace)==120);
bool probe(const Individual& prior,const DNA& g,Sense input,I tie,const Intention& base,int mode){
    Individual copy=prior;
    if(mode==0){
        // The incoming successor is itself an observation for the transition table.
        // Suppress this write in the clone as well. No unlearned target enters the action.
        copy.previous=-1;
        for(int j=0;j<copy.number;j++)for(int k=1;k<6;k++)
            copy.cells[j].cert[k]=copy.cells[j].direction[k]=0;
    }
    if(mode==1)for(auto& x:copy.context)x=0;
    if(mode==2)for(auto& x:copy.expected)x=0;
    Intention trial=copy.think(g,input,tie,0);
    assert(trial.candidate==base.candidate&&trial.runnerup==base.runnerup&&trial.rollup==base.rollup);
    assert(trial.proposal==base.proposal&&trial.idx==base.idx&&trial.mask==base.mask&&(trial.bits&1));
    if(mode==0)assert((trial.predict&255)==0);
    return base.selected!=trial.selected;
}
void explain(const Trace* events,int n,const DNA& g,uint8_t* mask){
    Individual q{};q.energy=32768;
    for(int t=0;t<n;t++){
        const I* x=events[t].f;
        if(!x[0])break;
        assert(q.energy==int(x[5]));
        q.energy-=q.banks()+2*q.awake()+40;
        assert(I(q.energy)==x[7]);
        if(q.energy<=0)break;
        const Sense input{{x[1],x[2],x[3]}};
        Intention r{};
        if((x[12]>>24)&1){
            Individual before=q;
            r=q.think(g,input,x[4],0);
            assert(r.bits&1);
            int depends=probe(before,g,input,x[4],r,0);
            int risk=probe(before,g,input,x[4],r,1);
            int food=probe(before,g,input,x[4],r,2);
            int known=bool(r.predict&192);
            assert(known||!(depends||risk||food));
            mask[t]=1+(r.bits&2)+4*known+8*depends+16*risk+32*food;
        }else r=q.think(g,input,x[4],0);
        assert(x[11]==r.record&&x[12]==join(r.candidate,r.runnerup,r.selected,r.bits));
        assert(x[13]==r.predict&&x[27]==r.rollup&&x[14]==(I(uint16_t(r.proposal))+(I(uint16_t(r.reject))<<16)));
        q.energy-=6*(r.bits&1);
        if(q.energy>0)q.energy-=r.selected?80:24;
        assert(I(q.energy)==x[16]);
        const int y=int(x[17]>>16)-65536*int(x[17]>>31);
        q.energy+=64*y;
        assert(I(q.energy)==x[18]);
        if(q.energy<=0)break;
        if(x[17]&256){
            auto p=q.collect(g,y,0);
            assert(p.change[0]==x[21]&&p.change[1]==x[22]);
        }
    }
}
extern "C" int shadow_decision(const Trace* tape,const DNA* programs,int m,int n,uint8_t* out){
    #pragma omp parallel for schedule(dynamic,8)
    for(int i=0;i<m;i++)explain(tape+size_t(i)*n,n,programs[i],out+size_t(i)*n);
    return 0;
}
}

