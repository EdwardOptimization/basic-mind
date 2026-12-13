#pragma once
#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <string.h>
#ifdef __CUDACC__
#define MC __host__ __device__ __forceinline__
#else
#define MC inline
#endif
namespace d118 {
using U=uint32_t;
using Byte=uint8_t;
using S=int8_t;
constexpr int K=6, GENES=200, SPACE=264;
constexpr U low24=(1u<<24)-1u;
MC U hash(U z){
    z=(z^(z>>16))*0x7feb352du;
    z=(z^(z>>15))*0x846ca68bu;
    return z^(z>>16);
}
MC U random_word(U key,U index,U channel){
    return hash(key+0x9e3779b9u*index+0x6c8e9cf5u*channel);
}
MC int ones(U x){
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}
MC int lo(int a,int b){return a<b?a:b;}
MC int hi(int a,int b){return a>b?a:b;}
MC int clip(int x,int a,int b){return lo(hi(a,x),b);}
MC int cap(int x){return clip(x,-16,16);}
MC int mag(int x){return x<0?-x:x;}
MC int rounded(int x,int d){return x<0?-((-x+d/2)/d):(x+d/2)/d;}
MC U quart(int a,int b,int c,int d){
    return (U(a)&255)|((U(b)&255)<<8)|((U(c)&255)<<16)|(U(d)<<24);
}
MC int sbyte(U x){return int(x&127)-int(x&128);}
MC int inner(U a,U b,int sum=0){
#ifdef __CUDA_ARCH__
    return __dp4a(int(a),int(b),sum);
#else
    for(int i=0;i<4;i++){sum+=sbyte(a)*sbyte(b);a>>=8;b>>=8;}
    return sum;
#endif
}
MC U majority(U a,U b,U c){return (a&b)|(b&c)|(a&c);}
struct Policy{U data[GENES/4],mode;};
static_assert(sizeof(Policy)==204);
struct Contact { U a,b,c; };
struct Percept { U code,mask; };
// Only onset packets advance reliability. Ticks spent waiting carry no sensory samples.
struct Sense {
    U disagreements[4],edges[8],last;
    int count;
    MC Percept push(Contact f){
        U code=majority(f.a,f.b,f.c)&low24;
        disagreements[count&3]=((f.a^f.b)|(f.b^f.c))&low24;
        edges[count&7]=count?last^code:0;
        last=code;count++;
        U x=disagreements[0],y=disagreements[1],z=disagreements[2],u=disagreements[3];
        U bad=(x&y)|(z&u)|((x|y)&(z|u));
        U changed=0;
        for(int j=0;j<8;j++)changed|=edges[j];
        U stable=low24&~bad;
        U mask=count>=9?stable&changed:stable;
        for(int k=0;k<2;k++){
            U bank=4095u<<(k*12);
            if(ones(mask&bank)<4)mask|=stable&bank;
            if(ones(mask&bank)<4)mask|=bank;
        }
        return {code,mask};
    }
};
// A young circuit uses the same four-word record as a mature one. Six signed
// remainders live at the opposite end of the same byte array, in a dense stack.
struct Node{
    Byte a,b;
    uint16_t when;
    S q[K];
    Byte samples[3],hurt,visits,tail;
    MC int seen(int j)const{return (samples[j>>1]>>((j&1)*4))&15;}
    MC void mark(int j,int val){
        int shift=(j&1)*4;
        samples[j>>1]=Byte((samples[j>>1]&~(15<<shift))|(val<<shift));
    }
};
static_assert(sizeof(Node)==16 && offsetof(Node,tail)==15 && offsetof(Node,q)==4);
struct Heap{
    alignas(4) Byte raw[SPACE];
    int used,young;
    MC int load()const{return used*16+young*6;}
    MC Node get(int id)const{Node t;memcpy(&t,raw+16*id,16);return t;}
    MC void put(int id,const Node& t){memcpy(raw+16*id,&t,16);}
    MC int start(int n)const{return SPACE-6*n;}
    MC int extra(const Node& t,int j)const{return t.tail?sbyte(raw[start(t.tail)+j]):0;}
    MC void store(const Node& t,int j,int v){if(t.tail)raw[start(t.tail)+j]=Byte(v);}
    // Both possible stack relocations per contact are always evaluated.
    MC int release(Node& t,bool request){
        bool now=request & bool(t.tail);
        bool move=now & (t.tail!=young);
        int from=start(hi(1,young)),to=start(hi(1,t.tail));
        for(int j=0;j<6;j++)raw[to+j]=move?raw[from+j]:raw[to+j];
        int scanned=0;
        for(int i=0;i<16;i++){
            Byte& owner=raw[16*i+15];
            owner=move & (i<used) & (owner==young)?t.tail:owner;
            scanned++;
        }
        for(int j=0;j<6;j++)raw[from+j]=now?0:raw[from+j];
        young-=int(now);t.tail=now?0:t.tail;
        return scanned;
    }
    MC int assign(int id,int a,int b,bool born,bool replaced,bool compact){
        bool allocation=born|replaced;
        Node old=get(id);
        int work=release(old,replaced);
        used+=int(born);
        bool stack=allocation & !compact;
        young+=int(stack);
        Node n{};n.a=Byte(a);n.b=Byte(b);n.tail=Byte(stack?young:0);
        int pos=start(hi(1,young));
        for(int j=0;j<6;j++)raw[pos+j]=stack?0:raw[pos+j];
        put(id,allocation?n:old);
        return work;
    }
};
struct Parent{
    uint16_t key,previous;
    S q[K];Byte seen;
    MC int propose(int j,int y)const {
        return (seen&(1<<j))?rounded(y-q[j],4):y-q[j];
    }
};
struct Bank{
    Parent cells[8];int used;
    MC int receive(U code,U mask,int& loss,int& work){
        code&=4095u;mask&=4095u;
        int best=0,cost=99;
        for(int i=0;i<8;i++){
            ++work;
            int err=ones((cells[i].key^code)&mask);
            if((i<used)&(err<cost))cost=err,best=i;
        }
        if(used<8 && cost>hi(1,ones(mask)/6)){
            best=used++;
            cells[best].key=uint16_t(code);cells[best].previous=uint16_t(code);
            loss=0;
        }else{
            Parent& r=cells[best];
            r.key=uint16_t(majority(r.key,r.previous,code));r.previous=uint16_t(code);
            loss=cost;
        }
        return best;
    }
};
struct Features{
    U f[5];
    MC int first(const U* p)const{
        return inner(f[3],p[3],inner(f[2],p[2],inner(f[1],p[1],inner(f[0],p[0]))));
    }
    MC void combine(const Policy& p){
        f[4]=quart(cap(first(p.data)/16),cap(first(p.data+4)/16),
                                    cap(first(p.data+8)/16),cap(first(p.data+12)/16));
    }
    MC int out(const Policy& p,int head)const{
        const U* v=p.data+16+5*head;
        return inner(f[4],v[4],first(v));
    }
};
#include "branch.h"
struct Ticket{
    S id,first,second,motor,strong,weak,estimate,h;
};
static_assert(sizeof(Ticket)==8);
struct Action{
    Ticket ticket;
    int greedy,changed,requested,resisted,formed,retired,novelty,guard,va,vb,reads;
    U key,mask;
    int parents,links,motors,scanned;
    U digest,feature,info,options,path,parents_read,leader,book;
    int relabel;
};
struct Receipt{
    int credited,folded,bytes,edits,precision;
    Write log[2];
    int sweep;U book;
};
struct History {
    int last,error,injury;
    MC void feedback(int y,int expected){
        last=cap(y);error=cap(y-expected);
        injury=lo(16,injury*3/4+(y<=-24?12:0));
    }
};
struct Brain{
    Sense sense;Bank left,right;Heap heap;History history;
    Ticket waiting[2];int pending,clock;
    uint16_t tags[16];
    LocalHistory local;
    MC int location(const Policy& p,int a,int b,int quality,Action& out){
        bool branch=p.mode>=2;
        out.reads=heap.used;
        int saved=pending?waiting[0].id:-1;
        int carried=branch&&pending?tags[saved]:0;
        int follow=branch&&pending&&(waiting[0].h&(CHECK|PROBE))&&
                   winner(carried)==waiting[0].motor?partner(carried):-1;
        int base=-1,base_fit=-1,base_support=0,base_victim=-1,base_cost=-200000;
        int live=-1,fit=-1,support=0,retire=-1,cost=-200000,priority=99;
        int sleeper=-1,stamp=-1,linked=-1,quiet=0,banned=0;
        bool spent=false;
        for(int i=0;i<16;i++){
            const Node n=heap.get(i);
            bool used=i<heap.used;
            int tag=used&&branch?tags[i]:0;
            int peer=partner(tag);
            int near=tags[hi(0,peer)];
            int same=(n.a==a)+(n.b==b);
            int age=clip((clock-int(n.when))/4,0,16);
            int activity=lo(16,n.visits);
            U x=quart(8,same*8,age,activity);
            U y=quart(ones(n.hurt)*4,n.tail?8:0,quality,heap.used);
            int vote=inner(x,p.data[46],inner(y,p.data[47]));
            int scarcity=inner(x,p.data[48],inner(y,p.data[49]));
            int similarity=same*256+activity;
            if(used & (similarity>base_fit))base=i,base_fit=similarity,base_support=vote;
            bool free=used & (i!=saved);
            if(free & (bool(n.tail)|(heap.load()+6<=SPACE)) & (scarcity>base_cost))
                base_victim=i,base_cost=scarcity;
            bool off=bool(tag&SLEEP);
            int merit=similarity+32*int(winner(tag)>0)+64*int(bool(tag&STRIKE));
            if(free & !off & (merit>fit))live=i,fit=merit,support=vote;
            bool adjacent=free & (same==2);
            if(adjacent & off){
                ++quiet;
                spent|=bool(tag&SPENT);
                if(tag&TRIED)banned|=1<<winner(tag);
                if(!(tag&TRIED)&&confident(n,tag)&&n.when>stamp)sleeper=i,stamp=n.when;
            }
            if(adjacent & (i==follow) & (winner(tag)>0) & (!off|!(tag&TRIED)))linked=i;
            bool guarded=off | ((peer>=0)&bool(near&SLEEP));
            int rank=!winner(tag)?0:!folded(n)?1:!guarded?2:off&&same==2?4:3;
            if(free & ((rank<priority)|((rank==priority)&(scarcity>cost))))
                retire=i,cost=scarcity,priority=rank;
            ++out.links;
        }
        int best=base;
        bool capacity=heap.used<16 && heap.load()+22<=SPACE;
        bool grow=heap.used==0||(base_fit<512&&base_support>0);
        bool want=fit<512&&(quiet||live<0||support>0||winner(tags[hi(live,0)])>0);
        bool wired=linked>=0&&(!spent||!(tags[linked]&SLEEP));
        bool probe=fit<512&&sleeper>=0&&!spent;
        if(branch){
            best=wired?linked:probe?sleeper:live;
            grow=want&&!wired&&!probe;
        }
        bool compact=false;
        if(grow){
            if(capacity||(branch&&heap.used<16&&heap.load()+16<=SPACE)){
                best=heap.used;out.formed=1;compact=!capacity;
            }else if(branch||base_victim>=0){
                best=branch?retire:base_victim;
                assert(best>=0);
                out.retired=1;
                compact=!heap.get(best).tail&&heap.load()+6>SPACE;
            }
        }
        assert(best>=0&&best<16);
        bool fresh=out.formed|out.retired;
        int oldtag=out.retired?tags[best]:0;
        int old=branch?oldtag:0;
        out.path=COMPACT*compact+PARALLEL*(branch&&fresh&&quiet)+RETIRED_WIN*(winner(old)!=0)
                 +RETIRED_SLEEP*bool(old&SLEEP)+RETRY_SPENT*(branch&&spent)+RETAINED_LINK*(branch&&wired);
        out.scanned=heap.assign(best,a,b,out.formed,out.retired,compact);
        // Break reciprocal edges before reusing any index, including a pending owner's mate.
        U check=1;
        for(int i=0;i<16;i++){
            int f=tags[i];
            bool detach=branch & bool(out.retired) & (partner(f)==best);
            f=detach?unlink(f):f;
            if(fresh & (i==best))f=0;
            tags[i]=uint16_t(f);
            check=hash(check+U(f));
            ++out.relabel;
        }
        assert(heap.load()<=SPACE);
        out.book=check;
        out.info=U(tags[best])+(U(oldtag)<<16);
        out.options=quart(banned,quiet,sleeper+1,follow+1);
        return best;
    }
    MC Action act(const Policy& p,Contact f,U motor_random){
        assert(pending<2&&p.mode<4);Action out{};clock++;
        Percept v=sense.push(f);out.key=v.code;out.mask=v.mask;
        int da,db;
        int a=left.receive(v.code,v.mask,da,out.parents);
        int b=right.receive(v.code>>12,v.mask>>12,db,out.parents);
        int loss=lo(16,4*(da+db));
        int id=location(p,a,b,loss,out);
        Node n=heap.get(id);
        int age=lo(16,clock-int(n.when));
        n.when=uint16_t(clock);heap.put(id,n);
        int peak=4;
        for(int j=1;j<K;j++)peak=hi(peak,n.q[j]);
        int best=4*8*1024+1023,greedy=best,freebest=best;
        int intention=0,wanted=0;
        const int h=local.state();
        const Triple x=direction(h);
        bool exact=(a==n.a)&(b==n.b);
        const int state=p.mode>=2?tags[id]:0;
        int motor=winner(state);
        bool shield=p.mode==3&&exact&&confident(n,state);
        bool matched=bool(out.path&RETAINED_LINK);
        bool verify=bool(state&STRIKE);
        bool waking=bool(state&SLEEP);
        int forced=(verify||waking||matched)?motor:0;
        int denied=(p.mode>=2&&exact&&!motor&&n.visits<4)?int(out.options&255):0;
        int flags=h+CHECK*verify+PROBE*waking+LINKED*matched;
        assert(!waking||(exact&&!(state&TRIED)&&!(out.path&RETRY_SPENT)&&forced));
        out.path+=SHIELD*shield+BLOCKED*bool(denied);
        out.ticket={S(id),S(a),S(b),0,8,8,4,S(flags)};
        out.leader=quart(motor,n.q[motor],left.cells[n.a].q[motor],right.cells[n.b].q[motor]);
        out.feature=quart(n.q[0],4,exact,folded(n));
        for(int j=1;j<K;j++){
            int count=n.seen(j);
            int pl=left.cells[n.a].q[j],pr=right.cells[n.b].q[j];
            Triple q={pl,pr,n.q[j]};
            int blend=rounded(x.dot(q),x.x+x.y+x.z);
            int contextual=(exact & bool(code_at(tags[id],j)))?blend:q.z;
            int value=p.mode==1?contextual:q.z;
            int va=shield?q.z:pl,vb=shield?q.z:pr;
            int hurt=(n.hurt>>j)&1;
            Features u;
            u.f[0]=quart(8,value,peak,count);
            u.f[1]=quart(!count?8:0,lo(n.visits,16),va,vb);
            u.f[2]=quart(history.last,history.error,history.injury,hurt*8);
            u.f[3]=quart(loss,age,lo(heap.used,16),cap(va-vb));
            u.combine(p);
            int ask=u.out(p,0),safety=u.out(p,1),mix1=u.out(p,2),mix2=u.out(p,3);
            int up=u.out(p,4),down=u.out(p,5);
            // Consume all six raw heads and the unmasked input in the event witness.
            out.digest=hash(out.digest+U(blend)+3u*ask+5u*safety+7u*mix1+11u*mix2+13u*up+17u*down);
            ++out.motors;
            int ca=clip(mix1/16,0,4),cb=clip(mix2/16,0,4);
            int base=(8-ca-cb)*value+ca*va+cb*vb;
            int guard=hurt*8*clip(safety/8,0,48);
            int uncertainty=!count?8:count==1?5:count<=3?3:count<=7?2:1;
            int extra=clip(ask/8,0,48)*uncertainty;
            int tie=int(hash(motor_random+U(j)*31u)&1023u);
            int g=(base-guard)*1024+tie;
            int unguarded=(base+extra)*1024+tie;
            int score=g+extra*1024;
            if(denied&(1<<j))score=g=unguarded=-(1<<30);
            if(forced)score=g=unguarded=forced==j?(1<<30):-(1<<30);
            if(g>greedy)greedy=g,out.greedy=j;
            if(unguarded>freebest)freebest=unguarded,intention=j;
            if(extra>0)wanted=1;
            if(score>best){
                best=score;
                out.ticket.motor=S(j);out.ticket.estimate=S(value);
                out.ticket.strong=S(clip(8+up/16,1,16));
                out.ticket.weak=S(clip(8+down/16,1,16));
                out.feature=quart(n.q[j],value,exact,folded(n));
                out.parents_read=quart(pl,pr,va,vb);
                out.novelty=extra;out.guard=guard;out.va=va;out.vb=vb;
            }
        }
        assert(!forced||out.ticket.motor==forced);
        out.requested=wanted;out.changed=out.greedy!=out.ticket.motor;
        out.resisted=intention!=out.ticket.motor;
        waiting[pending++]=out.ticket;
        return out;
    }
    MC Receipt settle(int y,U arm){
        assert(pending==2&&y&&arm<4);
        Receipt bill{};
        bool branch=arm>=2;
        const int target=clip(y,-8,24);
        const int expected=waiting[1].estimate;
        for(int i=0;i<2;i++){
            const Ticket t=waiting[i];
            Node n=heap.get(t.id);
            int j=t.motor;
            Parent& l=left.cells[t.first];
            Parent& r=right.cells[t.second];
            Triple old={l.q[j],r.q[j],n.q[j]};
            int alpha=n.seen(j)?(target>=old.z?t.strong:t.weak):16;
            int fine=old.z*16+heap.extra(n,j);
            fine+=rounded((16*target-fine)*alpha,16);
            int next=rounded(fine,16);
            const Triple raw={l.propose(j,target),r.propose(j,target),next-old.z};
            const Triple stiff={rounded(raw.x,8),rounded(raw.y,8),rounded(raw.z,8)};
            int before=tags[t.id],prior=code_at(uint16_t(before),j);
            bool exact=(n.a==t.first)&(n.b==t.second);
            bool hard=exact&(j>0)&!n.tail&(prior>0);
            bool good=exact&&(j>0)&&y>=12;
            int slot=branch?before:0;
            bool known=branch&&exact&&j&&winner(slot)==j&&confident(n,slot);
            bool test=t.h&PROBE;
            bool marked=slot&STRIKE;
            bool surprise=known&&y<=4&&!test;
            bool first=surprise&&!marked;
            bool second=surprise&&marked;
            bool failed=test&&!good;
            bool pause=surprise||failed;
            const Triple change=pause?Triple{}:(arm==1&&hard)?stiff:raw;
            int fresh=before;
            if(!branch){
                if(good&&!prior)fresh|=(t.h&3)<<(3*(j-1));
            }else{
                if(good)fresh=(before&248)|j;
                if(first)fresh|=STRIKE;
                if(second||failed)fresh=(before&255)|SLEEP|TRIED|(failed?SPENT:0);
            }
            tags[t.id]=uint16_t(fresh);
            int flags=QUALIFIED*(branch?known:hard)+PAUSED*pause+FIRST*first+SECOND*second+
                      RETURNED*(test&&good)+FAILED*failed+PAID*good+RESCUED*(marked&&good);
            U source=quart(n.visits,n.tail,n.q[winner(slot)],exact);
            l.q[j]=S(old.x+change.x);r.q[j]=S(old.y+change.y);n.q[j]=S(old.z+change.z);
            if(!pause){
                l.seen|=Byte(1<<j);r.seen|=Byte(1<<j);
                heap.store(n,j,fine-16*next);
                bill.edits+=int(change.z!=0);bill.precision+=int(n.tail&&fine!=16*next);
                n.mark(j,lo(15,n.seen(j)+1));
                n.visits=Byte(lo(n.visits+1,255));
                if(y<=-24)n.hurt|=Byte(1<<j);
                else n.hurt&=Byte(~(1<<j));
            }
            bool fold=n.tail&&n.visits>=4;
            int work=heap.release(n,fold);
            bill.folded+=fold;bill.bytes+=6*fold;
            heap.put(t.id,n);bill.credited++;
            Triple after={l.q[j],r.q[j],heap.get(t.id).q[j]};
            Triple actual=after.minus(old);
            int valid=(after.x>=-8&&after.x<=24&&after.y>=-8&&after.y<=24&&after.z>=-8&&after.z<=24&&
                       actual.minus(change).power()==0&&(!pause||actual.power()==0)&&(!test||known));
            bill.log[i]={old,raw,stiff,actual,target,alpha,flags,work,valid,
                         U(l.key)+65536u*r.key,U(before),source};
        }
        // Positive outcomes reset local siblings and their reciprocal continuation edges.
        // Two fixed sweeps: collect a bit mask, then apply, avoiding update-order effects.
        const int a=waiting[0].id,b=waiting[1].id;
        const bool winA=(bill.log[0].flags&PAID)!=0,winB=(bill.log[1].flags&PAID)!=0;
        U reset=0;
        for(int i=0;i<16;i++){
            Node n=heap.get(i);
            bool sameA=(n.a==waiting[0].first)&(n.b==waiting[0].second);
            bool sameB=(n.a==waiting[1].first)&(n.b==waiting[1].second);
            bool yes=branch & (i<heap.used) & ((winA&sameA)|(winB&sameB));
            int peer=partner(tags[i]);
            U mark=(1u<<i)|((peer>=0)?1u<<peer:0u);
            reset|=yes?mark:0u;
            bill.sweep++;
        }
        U check=31;
        for(int i=0;i<16;i++){
            int s=tags[i],mate=partner(s);
            if((reset>>i)&1)s&=~(TRIED|SPENT);
            if(branch&&((winA&&(i==a||mate==a))||(winB&&(i==b||mate==b))))s=unlink(s);
            if(branch&&winA&&winB&&a!=b&&(i==a||i==b))s=pair_with(s,i==a?b:a);
            tags[i]=uint16_t(s);
            check=hash(check+U(s));
            bill.sweep++;
        }
        bill.book=check;
        for(int j=0;j<2;j++)bill.log[j].tag|=U(tags[waiting[j].id])<<16;
        local.paid(y,expected);history.feedback(y,expected);pending=0;
        return bill;
    }
};
static_assert(sizeof(Sense)==56 && sizeof(Bank)==100 && sizeof(Heap)==272);
static_assert(sizeof(History)==12 && sizeof(LocalHistory)==8);
static_assert(sizeof(Brain)==604 && sizeof(Policy)==204 && SPACE==264);
} // namespace d118
