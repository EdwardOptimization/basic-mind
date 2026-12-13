#pragma once
#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <string.h>
#ifdef __CUDACC__
#define V2 __host__ __device__ __forceinline__
#else
#define V2 inline
#endif
namespace v2 {
using U=uint32_t; using B=uint8_t; using S=int8_t; using H=uint16_t;
constexpr int WEIGHTS=304,SPACE=464,START=512*64,WORDS=30,COLS=36;
enum Cut : int {NORMAL=0,NO_PLAN=1,NO_BRANCH=2,BLIND=3,BILL=4,NO_FUEL=5,NO_SHARE=6};
enum Counter : int {
    ENERGY,SURPLUS,TICKS,MOVES,BASE,UPKEEP,THINK,MOTION,FOOD,INJURY,HITS,ATTACKS,
    PLANS,VETO,SLEEPS,WAKES,EVICT,BIRTH,UPDATE,ZERO,TRANSFER,ACTIVE,LOAD,RECEIPTS,
    HIGH,LOW,DEATH,ALIVE,HASH,PARALLEL,PREDICT,CORRECT,RETIRED,DRIFT,HEAVY,INVALID
};
struct Gene{U g[WEIGHTS/4];};
static_assert(sizeof(Gene)==WEIGHTS);
struct Setting{U key,kind,count,noise,damage,stable,dice,pad;};
struct Contact{U x,y,z;};
struct Decision{
    int before,next,motor,flags,formed,evicted,wake,slept,parallel,transfer,valid,correct;
    int slot,at,queued,age,gate,refuse,alpha,signature;
    U code,mask,parents,options,signal,route;
};
struct Changes{U delta[2];int sleep,paid,fold,retired;};
struct Stats{int v[COLS];};
struct Event{U w[WORDS];};
V2 int min2(int x,int y){return x<y?x:y;}
V2 int max2(int x,int y){return x>y?x:y;}
V2 int limit(int x,int a,int b){return min2(b,max2(x,a));}
V2 int soil(int x){return limit(x,-16,16);}
V2 int magnitude(int x){return x<0?-x:x;}
V2 int near(int x,int y){return (x+(x<0?-y/2:y/2))/y;}
V2 int sig(U x){return int(x&127)-int(x&128);}
V2 U words(int a,int b=0,int c=0,int d=0){return B(a)|(U(B(b))<<8)|(U(B(c))<<16)|(U(B(d))<<24);}
V2 U pair16(int a,int b){return U(H(a))|(U(H(b))<<16);}
V2 U mix(U x){x=(x^(x>>16))*0x7feb352du;x=(x^(x>>15))*0x846ca68bu;return x^(x>>16);}
V2 U roll(U seed,U at,U channel){return mix(seed+0x9e3779b9u*at+0x6c8e9cf5u*channel);}
V2 int bits(U n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
V2 int dot(U a,U b,int start=0){
#ifdef __CUDA_ARCH__
    return __dp4a(int(a),int(b),start);
#else
    for(int i=0;i<4;i++){start+=sig(a)*sig(b);a>>=8;b>>=8;}
    return start;
#endif
}
V2 U maj(U x,U y,U z){return (x&y)|(x&z)|(y&z);}
struct Input{
    U x,y,z,t,h;
    V2 int direct(const U* a)const{return dot(t,a[3],dot(z,a[2],dot(y,a[1],dot(x,a[0]))));}
    V2 void project(const Gene& p){
        h=words(soil(direct(p.g)/16),soil(direct(p.g+4)/16),soil(direct(p.g+8)/16),soil(direct(p.g+12)/16));
    }
    V2 int vote(const Gene& p,int j)const{const U* a=p.g+16+5*j;return dot(h,a[4],direct(a));}
};
struct Senses{
    U disagree[4],motion[8],previous;int tick;
    V2 U see(Contact x,U& mask){
        U code=maj(x.x,x.y,x.z)&0xffffff;
        disagree[tick%4]=((x.x^x.y)|(x.y^x.z))&0xffffff;
        motion[tick%8]=tick?previous^code:0;previous=code;++tick;
        U a=disagree[0],b=disagree[1],c=disagree[2],d=disagree[3];
        U reliable=0xffffff&~((a&b)|(c&d)|((a|b)&(c|d)));
        U changed=0;
        for(int j=0;j<8;++j)changed|=motion[j];
        mask=tick>=9?reliable&changed:reliable;
        for(int j=0;j<2;j++){
            U half=4095u<<(12*j);
            if(bits(mask&half)<4)mask|=reliable&half;
            if(bits(mask&half)<4)mask|=half;
        }
        return code;
    }
};
struct Parent{
    H key,previous;S q[6];B ready;
    V2 int add(int m,int target){
        int d=target-q[m];int actual=ready&(1<<m)?near(d,4):d;
        ready|=B(1<<m);q[m]=S(q[m]+actual);return actual;
    }
};
struct Bank{
    Parent p[8];int n;
    V2 int label(U x,U mask,int& distance){
        int k=0,best=13;
        x&=4095;mask&=4095;
        #pragma unroll
        for(int i=0;i<8;i++){
            int d=bits((p[i].key^x)&mask);
            if(i<n&&d<best)best=d,k=i;
        }
        if(n<8&&best>max2(1,bits(mask)/6)){
            k=n++;p[k].key=p[k].previous=H(x);best=0;
        }else{
            auto& c=p[k];c.key=H(maj(c.key,c.previous,x));c.previous=H(x);
        }
        distance+=best;return k;
    }
};
struct Slot{
    H last;B at,mark;
    S q[6];B counts[3],hurt,times,tail;
    B next[5],pain[5],stress,trust;
    V2 int count(int j)const{return (counts[j/2]>>(4*(j&1)))&15;}
    V2 void advance(int j){
        int shift=4*(j&1);
        if(count(j)<15)counts[j/2]=B(counts[j/2]+(1<<shift));
    }
    V2 bool off()const{return mark&8;}
    V2 int lead()const{return mark&7;}
};
static_assert(sizeof(Slot)==28&&offsetof(Slot,tail)==15);
struct Pool{
    alignas(4) B data[SPACE];int n,extra,quiet;
    V2 int occupied()const{return n*28+extra*6;}
    V2 Slot read(int i)const{Slot c;memcpy(&c,data+28*i,28);return c;}
    V2 void put(int i,const Slot& c){memcpy(data+28*i,&c,28);}
    V2 int fine(const Slot& c,int j)const{return c.tail?sig(data[SPACE-6*c.tail+j]):0;}
    V2 void unload(Slot& s){
        if(!s.tail)return;
        if(s.tail!=extra){
            for(int j=0;j<6;j++)data[SPACE-6*s.tail+j]=data[SPACE-6*extra+j];
            for(int i=0;i<n;i++)if(data[28*i+15]==extra)data[28*i+15]=s.tail;
        }
        for(int j=0;j<6;j++)data[SPACE-6*extra+j]=0;
        s.tail=0;--extra;
    }
    V2 void create(int pos,int a){
        assert(pos>=0&&pos<=n&&pos<16&&(pos<n||occupied()+28<=SPACE));
        if(pos==n)++n;
        else{
            Slot old=read(pos);quiet-=old.off();unload(old);
        }
        Slot c{};c.at=B(a);
        if(occupied()+6<=SPACE){
            c.tail=B(++extra);
            for(int j=0;j<6;j++)data[SPACE-6*extra+j]=0;
        }
        put(pos,c);
    }
};
struct Ticket{S id,at,motor,up,down,expected;B born,reserve;};
struct Last{S id,at,motor;B no_pay;};
struct Brain{
    Senses sensory;Bank l,r;Pool pool;
    H trace[64]; S meal[64]; // 5 x 2-bit action scars, a 6-bit surface risk, expected local yield
    Ticket pending[2];Last prev;
    int depth,fuel,last,shock,harm;
    V2 int parents()const{return l.n+r.n;}
    V2 int active()const{return pool.n-pool.quiet;}
    V2 int load()const{return pool.occupied();}
    V2 int age(const Slot& s)const{return min2(16,(sensory.tick-s.last+1)/3);}
    V2 int energy_feature(int cut)const{
        return (cut==BLIND||cut==NO_FUEL)?0:soil(fuel/4096-8);
    }
    V2 int fill_feature(int cut)const{return cut==BLIND?8:load()*16/SPACE;}
    V2 int readiness(const Gene& g,int head,const Slot& c,int x,int error,int ef,int load,int peer)const{
        int j=c.lead();
        Input f{words(8,c.off()*8,j?8:0,min2(16,c.times)),
                words(age(c),soil(c.q[j]),c.stress,bits(c.hurt)*4),
                words(soil(error),shock,harm,soil(last)),words(ef,load,peer,x),0};
        f.project(g);
        return f.vote(g,head);
    }
    // Next sensory identity is observed before the new motor or any subsequent outcome.
    V2 void observe_next(int dest,Decision& d){
        if(!prev.motor||prev.id<0)return;
        Slot s=pool.read(prev.id);
        int old=s.next[prev.motor-1];
        int conf=old>>6,pos=old&63;
        d.valid=conf>0;d.correct=conf&&pos==dest;
        int now=(!conf||(pos!=dest&&conf==1))?(dest|64):
                 pos==dest?(pos|min2(3,conf+1)*64):old-64;
        d.signal=words(old,now,prev.id+1,prev.motor+8*prev.no_pay);
        s.next[prev.motor-1]=B(now);pool.put(prev.id,s);
    }
    V2 int choose_slot(const Gene& g,int a,int distance,int ef,int load,int cut,Decision& d){
        int available=-1,alternative=-1,merit=0,asleep=0;
        int reserved=depth?pending[0].id:-1;
        bool busy=false;
        B* data=pool.data;
        for(int i=0;i<pool.n;i++){
            if(data[i*28+2]!=a)continue;
            if(i==reserved){busy=true;continue;}
            if(data[28*i+3]&8)++asleep;
            else available=i;
        }
        if(busy)return -1;
        int current=available>=0?pool.read(available).stress:16;
        if(asleep&&cut!=NO_BRANCH){
            for(int i=0;i<pool.n;i++){
                if(data[28*i+2]!=a||!(data[28*i+3]&8))continue;
                Slot old=pool.read(i);
                int vote=readiness(g,9,old,distance,old.stress,ef,load,current);
                if(vote>merit)merit=vote,alternative=i;
            }
        }
        int pos=available;
        if(alternative>=0){
            if(available>=0){
                data[28*available+3]|=8;
                Slot z=pool.read(available);z.last=H(sensory.tick);pool.put(available,z);
                d.slept++;++pool.quiet;
            }
            pos=alternative;data[28*pos+3]&=B(~8);--pool.quiet;d.wake=1;
        }else if(pos<0&&!(cut==NO_BRANCH&&asleep)){
            Slot probe{};
            int growth=readiness(g,11,probe,distance,shock,ef,load,min2(16,asleep*8));
            if(growth>0){
                if(pool.n<16&&pool.occupied()+28<=SPACE)pos=pool.n;
                else{
                    int best=-1000000;
                    for(int i=0;i<pool.n;i++){
                        if(i==reserved)continue;
                        Slot n=pool.read(i);
                        int score=readiness(g,10,n,distance,n.stress,ef,load,8*(a==n.at));
                        if(score>best)pos=i,best=score;
                    }
                }
                if(pos>=0){
                    d.evicted=pos<pool.n;d.formed=1;d.parallel=asleep>0;
                    pool.create(pos,a);
                }
            }
        }
        d.route=words(available+1,alternative+1,asleep,pos+1);
        return pos;
    }
    V2 Decision act(const Gene& g,Contact sense,U random,int cut){
        Decision d{};
        U code=sensory.see(sense,d.mask);d.code=code;
        int diff=0;
        int left=l.label(code,d.mask,diff);
        int right=r.label(code>>12,d.mask>>12,diff);
        int a=left+8*right;d.at=a;
        observe_next(a,d);
        int ef=energy_feature(cut),fill=fill_feature(cut),dist=min2(16,diff*4);
        int id=choose_slot(g,a,dist,ef,fill,cut,d);
        Slot s{};
        if(id>=0){s=pool.read(id);s.last=H(sensory.tick);pool.put(id,s);}
        d.slot=id;d.age=s.times;
        int highest=32*1024+1023,second=-100000000,first=0,other=0;
        int share=0,estimate=4,up=8,down=8,plan=0;
        int shared=0;d.queued=depth;
        Input leading{};
        U summary=0;
        for(int j=1;j<=5;j++){
            int cnt=s.count(j),q=s.q[j],p1=l.p[left].q[j],p2=r.p[right].q[j];
            int learned=s.pain[j-1];
            int scar=cut==NO_SHARE?0:5*int((trace[a]>>(2*(j-1)))&3);
            Input f{words(8,soil(q),cnt,!cnt?8:0),
                    words(soil(p1),soil(p2),learned,scar),
                    words(s.stress,harm,shock,soil(last)),
                    words(ef,fill,min2(16,s.times),dist),0};f.project(g);
            int want=limit(f.vote(g,0)/12,0,48);
            int cost=limit(f.vote(g,1)/12,0,32);
            int allow=cut==NO_SHARE?0:limit(f.vote(g,2)/10,0,16);
            int combine=limit(f.vote(g,3)/24,0,6);
            int prior=(8-combine)*q+near(combine*(p1+p2),2);
            int fear=max2(learned,scar*allow/16);
            int score=prior+want*(cnt==0?8:cnt==1?4:cnt<4?2:1)-fear*cost;
            int value=1024*score+int(mix(random+31u*j)&1023);
            summary=summary*33+U(value);
            if(value>highest){
                second=highest;other=first;highest=value;first=j;estimate=q;
                share=allow;shared=scar;leading=f;
            }else if(value>second)second=value,other=j;
        }
        d.before=first;d.next=other;d.signature=int(summary);
        int chosen=first;
        if(first){
            plan=leading.vote(g,6);d.gate=plan;
            if(cut!=NO_PLAN&&plan>0){
                d.flags=1;
                int predicted=s.next[first-1];
                if(share>=8&&cut!=NO_BRANCH){
                    for(int i=0;i<pool.n;i++)if(pool.data[28*i+2]==a){
                        int seen=pool.data[28*i+15+first];
                        if((seen>>6)>(predicted>>6))predicted=seen;
                    }
                }
                // A virtual transition. No world function or new sensor read is accessible.
                int conf=predicted>>6;
                int surf=predicted&63;
                int danger=conf&&cut!=NO_SHARE?min2(16,int(trace[surf]>>10))*share/16:0;
                int value=conf?meal[surf]:0;
                int seen=s.pain[first-1],risk=shared*share/16;
                int loss=soil((highest-second)/8192);
                Input probe{words(8,conf*5,danger,soil(value)),words(seen,risk,soil(estimate),loss),
                            words(s.stress,harm,shock,soil(last)),words(ef,fill,min2(16,s.times),dist),0};
                probe.project(g);d.refuse=probe.vote(g,7);
                d.options=words(predicted,danger,value,risk);
                if(d.refuse>0&&cut!=BILL){chosen=other;d.flags|=2;}
            }
        }
        if(chosen){
            int m=chosen;int cnt=s.count(m);
            int p1=l.p[left].q[m],p2=r.p[right].q[m];
            int scar=cut==NO_SHARE?0:5*int((trace[a]>>(2*(m-1)))&3);
            Input f{words(8,soil(s.q[m]),cnt,!cnt?8:0),words(soil(p1),soil(p2),s.pain[m-1],scar),
                    words(s.stress,harm,shock,soil(last)),words(ef,fill,min2(16,s.times),dist),0};
            f.project(g);
            int visible=cut==NO_SHARE?0:limit(f.vote(g,2)/10,0,16);
            d.transfer=int(scar*visible/16>0);
            up=limit(8+f.vote(g,4)/16,1,16);
            down=limit(8+f.vote(g,5)/16,1,16);
            estimate=s.q[m];d.parents=words(p1,p2,scar,visible);
        }else estimate=4;
        d.motor=chosen;d.alpha=words(up,down,estimate,s.mark);
        assert(depth<2);
        pending[depth++]={S(id),S(a),S(chosen),S(up),S(down),S(estimate),B(d.formed),0};
        prev={S(id),S(a),S(chosen),1};
        return d;
    }
    V2 Changes pay(const Gene& g,int y,int cut){
        Changes res{};
        int target=limit(y,-8,24);
        int previous=pending[depth-1].expected;
        const int ef=energy_feature(cut);
        for(int k=0;k<depth;k++){
            Ticket t=pending[k];int j=t.motor,id=t.id,a=t.at;
            int error=soil(previous-y);
            if(j){
                int shift=2*(j-1);
                int old=(trace[a]>>shift)&3;
                int newrisk=y<0?3:max2(old-1,0);
                int locality=int(trace[a]>>10);
                int risk=limit((locality*3+(y<0?16:0)+2)/4,0,16);
                trace[a]=H((trace[a]&1023&~(3<<shift))|(newrisk<<shift)|(risk<<10));
                meal[a]=S(near(3*meal[a]+target,4));
            }
            int delta_l=0,delta_r=0,delta_s=0,halt=0;
            if(id>=0){
                Slot s=pool.read(id);
                assert(!s.off()&&s.at==a);
                error=soil(t.expected-y);
                int pressure=min2(16,max2(error,0));
                bool sleep=cut!=NO_BRANCH&&readiness(g,8,s,j?8:0,error,ef,fill_feature(cut),pressure)>0;
                s.stress=B((s.stress*2+2*pressure+2)/4);
                if(j){
                    int old=s.pain[j-1];
                    s.pain[j-1]=B(y<0?16:(3*old)/4);
                    s.hurt=B((s.hurt&~(1<<j))|((y<0)<<j));
                }
                // A sleep preserves all candidate action weights. Only traces receive the event.
                if(sleep){s.mark|=8;pool.quiet++;res.sleep++;halt=1;}
                else if(j){
                    int alpha=s.count(j)?(target>=s.q[j]?t.up:t.down):16;
                    int fine=s.q[j]*16+pool.fine(s,j);
                    fine+=near((16*target-fine)*alpha,16);
                    int v=near(fine,16);delta_s=v-s.q[j];s.q[j]=S(v);
                    if(s.tail)pool.data[SPACE-6*s.tail+j]=B(fine-v*16);
                    if(y>=12){s.mark=B(j);s.trust=B(min2(16,s.trust+1));}
                }
                if(!sleep){
                    s.advance(j);s.times=B(min2(255,s.times+1));
                    if(s.tail&&s.times>=4)pool.unload(s),++res.fold;
                }
                pool.put(id,s);
            }
            if(j&&!halt){
                delta_l=l.p[a&7].add(j,target);
                delta_r=r.p[a>>3].add(j,target);
            }
            res.delta[k]=words(delta_l,delta_r,delta_s,halt+2*(id>=0)+4*j);
            res.paid++;
        }
        shock=min2(16,(shock*2+2*max2(0,previous-y)+2)/4);
        harm=min2(16,(3*harm+(y<0?24:0))/4);
        last=soil(y);depth=0;prev.no_pay=B(y==0);
        return res;
    }
    V2 U identity()const{
        U t=1;
        for(int i=0;i<pool.n;i++){
            const Slot c=pool.read(i);
            t=mix(t+words(c.at,c.mark,c.stress,c.times));
            t=mix(t+words(c.tail,c.hurt,c.trust,c.counts[0])+pair16(c.last,0));
            for(int j=1;j<=5;j++)t=mix(t+words(c.q[j],c.next[j-1],c.pain[j-1],c.count(j))+U(pool.fine(c,j)));
        }
        for(int i=0;i<8;i++){
            for(int j=0;j<2;j++){
                const Parent& p=j?r.p[i]:l.p[i];
                t=mix(t+pair16(p.key,p.previous));
                for(int a=1;a<6;a++)t=t*33+U(p.q[a]);
                t=mix(t+p.ready);
            }
        }
        for(int i=0;i<64;i++)t=t*33+pair16(trace[i],meal[i]);
        return mix(t+words(depth,last,shock,harm)+U(fuel));
    }
};
static_assert(sizeof(Brain)<=1024&&sizeof(Ticket)==8&&sizeof(Parent)==12);
static_assert(sizeof(Pool)==476&&sizeof(Senses)==56&&sizeof(Bank)==100);
} // namespace v2
