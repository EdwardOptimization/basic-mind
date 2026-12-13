// Passive observers. No simulator, file I/O, motor control, or training.
#include "mg2.h"
#include "witness.h"
#include <new>
#include <stdexcept>
namespace observing {
struct Shadow {
    v2::Brain b{};
    v2::Gene genome{};
    check2::Individual mirror{};
    check2::DNA reference{};
    int phase=0;
    int requests=0;
    int required=-1;
    void reset(){
        b={};mirror={};
        b.fuel=mirror.energy=32768;
        phase=requests=0;required=-1;
    }
    bool ok()const{
        return b.fuel==mirror.energy&&b.depth==mirror.count&&b.load()==mirror.volume()&&
               b.active()==mirror.awake()&&b.parents()==mirror.banks()&&b.pool.n==mirror.number;
    }
    int charge(int amount,int stage){
        b.fuel-=amount;mirror.energy-=amount;
        if(b.fuel<=0)phase=stage;
        return b.fuel;
    }
    int sample(const uint32_t* in,int* out){
        if(!ok())return -10;
        if(phase)return -1;
        if(required>=0)return -2;
        if(requests>=65535)return -3;
        if((in[0]|in[1]|in[2])>=16777216u)return -4;
        ++requests;
        out[0]=b.fuel;out[1]=b.parents();out[2]=b.active();out[3]=b.load();
        out[4]=charge(40+b.parents()+2*b.active(),1);
        if(!phase){
            auto d=b.act(genome,{in[0],in[1],in[2]},in[3],0);
            auto q=mirror.think(reference,{{in[0],in[1],in[2]}},in[3],0);
            if(!ok()||d.before!=q.candidate||d.next!=q.runnerup||d.motor!=q.selected||d.flags!=q.bits||
               d.gate!=q.proposal||d.refuse!=q.reject||d.options!=q.predict||d.signal!=q.record||
               d.mask!=q.mask||d.code!=q.code||d.transfer!=q.transferred||d.at!=q.position||
               d.wake!=q.woke||d.slept!=q.swapped||d.slot!=q.idx||d.route!=q.selection||
               d.formed!=q.birth||d.evicted!=q.replace||uint32_t(d.alpha)!=q.alpha||d.parents!=q.auxiliary||
               d.valid!=q.available||d.correct!=q.aligned||d.parallel!=q.parallel||
               d.age!=q.older||d.queued!=q.prior||uint32_t(d.signature)!=q.rollup)return -11;
            out[5]=d.code;out[6]=d.mask;out[7]=d.before;out[8]=d.next;out[9]=d.motor;out[10]=d.flags;
            out[11]=d.options&63;out[12]=(d.options>>6)&3;out[13]=(d.options>>8)&255;
            out[14]=v2::sig(d.options>>16);out[15]=d.options>>24;
            out[16]=d.gate;out[17]=d.refuse;out[18]=d.formed;out[19]=d.evicted;
            out[20]=d.wake;out[21]=d.slept;out[22]=d.parallel;
            charge(6*(d.flags&1),2);
            out[23]=b.fuel;
            if(!phase)charge(d.motor?80:24,3);
            if(!phase)required=d.motor;
        }else out[23]=b.fuel;
        out[24]=b.fuel;out[25]=phase;out[26]=required;
        return ok()?0:-12;
    }
    int receive(int actual,int y,int delivered,int* out){
        if(!ok())return -10;
        if(phase||required<0)return -1;
        if(actual!=required)return -5;
        if(delivered==0&&(b.depth!=1||y))return -6;
        if(y< -192||y>40||delivered<0||delivered>1)return -7;
        required=-1;
        charge(-64*y,4);
        if(!phase&&delivered){
            auto a=b.pay(genome,y,0);
            auto p=mirror.collect(reference,y,0);
            if(a.delta[0]!=p.change[0]||a.delta[1]!=p.change[1]||a.sleep!=p.asleep||
               a.paid!=p.paid||a.fold!=p.folded)return -13;
            out[0]=a.sleep;out[1]=a.paid;out[2]=a.fold;
        }
        out[3]=b.fuel;out[4]=b.load();out[5]=b.active();out[6]=b.depth;out[7]=phase;
        return ok()?0:-12;
    }
};
static_assert(sizeof(v2::Brain)==964&&sizeof(v2::Gene)==304);
extern "C" Shadow* start_shadow(const int8_t* g){
    auto s=new(std::nothrow) Shadow;
    if(s){memcpy(&s->genome,g,304);memcpy(&s->reference,g,304);s->reset();}
    return s;
}
extern "C" void close_shadow(Shadow* s){delete s;}
extern "C" void reset_shadow(Shadow* s){s->reset();}
extern "C" int propose(Shadow* s,const uint32_t* info,int* out){return s->sample(info,out);}
extern "C" int respond(Shadow* s,int actual,int y,int delivered,int* out){return s->receive(actual,y,delivered,out);}
}

