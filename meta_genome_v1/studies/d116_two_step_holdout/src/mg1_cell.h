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
namespace mg1 {
using U=uint32_t;
using Byte=uint8_t;
using S=int8_t;
constexpr int K=6, GENES=200, SPACE=264;
constexpr U low24=(1u<<24)-1u;
enum Mask: U {
    MUTE=1, ALLBITS=2, NOELIG=4, NOFOLD=8, LIMIT12=16, EARLY=32, KEEP=64, NOSEEK=128,
    NOBRAKE=256, SINGLE=512, TWOHIT=1024, FROZEN=2048, NOISE_PROBE=4096, NOSIGNAL=8192,
    FIXORDER=16384, FIXGROW=32768, NOMIX=65536, NOWRITE=131072, NOHIDDEN=262144,
    NOPLASTIC=1048576
};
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
    MC Percept push(Contact f,U mode){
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
        return {code,(mode&ALLBITS)?low24:mask};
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
    MC void release(Node& t){
        if(!t.tail)return;
        if(t.tail!=young){
            for(int j=0;j<6;j++)raw[start(t.tail)+j]=raw[start(young)+j];
            for(int i=0;i<used;i++)if(raw[16*i+15]==young){raw[16*i+15]=t.tail;break;}
        }
        for(int j=0;j<6;j++)raw[start(young)+j]=0;
        young--;t.tail=0;
    }
    MC Node create(int id,int a,int b,U mode){
        if(id==used)used++;
        else{Node old=get(id);release(old);}
        Node n{};n.a=Byte(a);n.b=Byte(b);
        if(!(mode&NOPLASTIC)){
            n.tail=Byte(++young);
            for(int j=0;j<6;j++)raw[start(young)+j]=0;
        }
        put(id,n);return n;
    }
};
struct Parent{
    uint16_t key,previous;
    S q[K];Byte seen;
    MC void feed(int j,int y){
        int v=q[j];
        if(!(seen&(1<<j)))q[j]=S(y);
        else q[j]=S(v+rounded(y-v,4));
        seen|=Byte(1<<j);
    }
};
struct Bank{
    Parent cells[8];int used;
    MC int receive(U code,U mask,int& loss){
        code&=4095u;mask&=4095u;
        int best=0,cost=99;
        for(int i=0;i<used;i++){
            int err=ones((cells[i].key^code)&mask);
            if(err<cost)cost=err,best=i;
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
    MC void combine(const Policy& p,U m){
        f[4]=(m&NOHIDDEN)?0u:quart(cap(first(p.data)/16),cap(first(p.data+4)/16),
                                    cap(first(p.data+8)/16),cap(first(p.data+12)/16));
    }
    MC int out(const Policy& p,int head)const{
        const U* v=p.data+16+5*head;
        return inner(f[4],v[4],first(v));
    }
};
struct Ticket{
    int id,first,second,motor,strong,weak,estimate;
};
struct Action{
    Ticket ticket;
    int greedy,changed,requested,resisted,formed,retired,novelty,guard,va,vb,reads;
    U key,mask;
};
struct Receipt{
    int credited,folded,bytes,edits,precision;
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
    MC int location(const Policy& p,U mode,int a,int b,int quality,int& born,int& evicted,int& reads){
        reads=heap.used;
        int victim=-1,best=-1,fit=-1,cost=-200000,support=0;
        int need=(mode&NOPLASTIC)?16:22;
        bool space=heap.used<((mode&SINGLE)?1:(mode&LIMIT12)?12:16) && heap.load()+need<=SPACE;
        for(int i=0;i<heap.used;i++){
            Node n=heap.get(i);
            int same=int(n.a==a)+int(n.b==b);
            int age=lo(16,(clock-int(n.when))/4);
            int activity=lo(16,n.visits);
            U x=quart(8,same*8,age,activity);
            U y=quart(ones(n.hurt)*4,n.tail?8:0,quality,heap.used);
            int similarity=same*256+activity;
            if(similarity>fit)best=i,fit=similarity,support=inner(x,p.data[46],inner(y,p.data[47]));
            bool busy=pending && waiting[0].id==i;
            int scarcity=(mode&FIXORDER)?age:inner(x,p.data[48],inner(y,p.data[49]));
            if(!busy&&(n.tail||heap.load()+need-16<=SPACE)&&scarcity>cost)victim=i,cost=scarcity;
        }
        bool exact=fit>=512;
        bool grow=heap.used==0||(!exact&&((mode&FIXGROW)||support>0));
        if(grow&&space){born=1;best=heap.used;}
        else if(grow&&!(mode&KEEP)&&victim>=0){evicted=1;best=victim;}
        if(born||evicted)heap.create(best,a,b,mode);
        return best;
    }
    MC Action act(const Policy& p,U mode,Contact f,U motor_random){
        assert(pending<2);Action out{};clock++;
        Percept v=sense.push(f,mode);out.key=v.code;out.mask=v.mask;
        int da,db;
        int a=left.receive(v.code,v.mask,da);
        int b=right.receive(v.code>>12,v.mask>>12,db);
        int loss=lo(16,4*(da+db));
        int id=location(p,mode,a,b,loss,out.formed,out.retired,out.reads);
        Node n=heap.get(id);
        int age=lo(16,clock-int(n.when));
        n.when=uint16_t(clock);heap.put(id,n);
        int peak=4;
        for(int j=1;j<K;j++)peak=hi(peak,n.q[j]);
        int best=4*8*1024+1023,greedy=best,freebest=best;
        int intention=0,wanted=0;
        out.ticket={id,a,b,0,8,8,4};
        // Every active child reads two *learned* upstream action responses.
        for(int j=1;j<K;j++){
            int count=n.seen(j)&((mode&TWOHIT)?7:15);
            int value=n.q[j];
            int va=(mode&MUTE)?0:left.cells[n.a].q[j];
            int vb=(mode&MUTE)?0:right.cells[n.b].q[j];
            int hurt=(mode&NOBRAKE)?0:(n.hurt>>j)&1;
            Features u;
            u.f[0]=quart(8,value,peak,count);
            u.f[1]=quart(!count?8:0,lo(n.visits,16),va,vb);
            u.f[2]=quart(history.last,history.error,(mode&NOBRAKE)?0:history.injury,hurt*8);
            u.f[3]=quart(loss,age,lo(heap.used,16),cap(va-vb));
            u.combine(p,mode);
            int ca=(mode&NOMIX)?0:clip(u.out(p,2)/16,0,4);
            int cb=(mode&NOMIX)?0:clip(u.out(p,3)/16,0,4);
            int base=(8-ca-cb)*value+ca*va+cb*vb;
            int guard=hurt?8*clip(u.out(p,1)/8,0,48):0;
            int uncertainty=!count?8:count==1?5:count<=3?3:count<=7?2:1;
            int extra=(mode&NOSEEK)?0:clip(u.out(p,0)/8,0,48)*uncertainty;
            if(mode&NOISE_PROBE)extra=int((hash(motor_random+17*j)>>24)<32)*128;
            int tie=int(hash(motor_random+U(j)*31u)&1023u);
            int g=(base-guard)*1024+tie;
            int unguarded=(base+extra)*1024+tie;
            int score=g+extra*1024;
            if(g>greedy)greedy=g,out.greedy=j;
            if(unguarded>freebest)freebest=unguarded,intention=j;
            if(extra>0)wanted=1;
            if(score>best){
                best=score;
                out.ticket.motor=j;out.ticket.estimate=value;
                out.ticket.strong=clip(8+u.out(p,4)/16,1,16);
                out.ticket.weak=clip(8+u.out(p,5)/16,1,16);
                out.novelty=extra;out.guard=guard;out.va=va;out.vb=vb;
            }
        }
        out.requested=wanted;out.changed=out.greedy!=out.ticket.motor;
        out.resisted=intention!=out.ticket.motor;
        waiting[pending++]=out.ticket;
        return out;
    }
    MC void blank(U mode){if(mode&NOELIG)pending=0;}
    MC Receipt settle(int y,U mode){
        Receipt bill{};
        if(!y){blank(mode);return bill;}
        int target=clip(y,-8,24);
        int expected=pending?waiting[pending-1].estimate:0;
        if(!(mode&FROZEN)){
            for(int i=0;i<pending;i++){
                Ticket t=waiting[i];
                Node n=heap.get(t.id);
                int j=t.motor;
                int q=n.q[j];
                int alpha=(mode&NOWRITE)?8:(target>=q?t.strong:t.weak);
                if(!n.seen(j))alpha=16;
                int times=n.seen(j),nextCount=lo(15,times+1);
                if(mode&TWOHIT){
                    nextCount=lo(7,(times&7)+1);
                    if(!(times&8)&&q>=12&&target<8&&y>-24){alpha=0;nextCount|=8;}
                }
                int fine=q*16+heap.extra(n,j);
                fine+=rounded((16*target-fine)*alpha,16);
                int next=rounded(fine,16);
                n.q[j]=S(next);
                heap.store(n,j,fine-16*next);
                bill.edits+=int(next!=q);bill.precision+=int(n.tail&&fine!=16*next);
                n.mark(j,nextCount);n.visits=Byte(lo(n.visits+1,255));
                if(y<=-24)n.hurt|=Byte(1<<j);
                else n.hurt&=Byte(~(1<<j));
                left.cells[t.first].feed(j,target);right.cells[t.second].feed(j,target);
                if(n.tail&&!(mode&NOFOLD)&&n.visits>=((mode&EARLY)?1:4)){
                    heap.release(n);bill.folded++;bill.bytes+=6;
                }
                heap.put(t.id,n);bill.credited++;
            }
            history.feedback(y,expected);
        }
        pending=0;return bill;
    }
    MC void rest(){pending=0;}
};
} // namespace mg1
