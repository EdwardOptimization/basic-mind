#pragma once
#include "cell.h"
namespace d118 {
// No simulator identifier, time, endpoint, latent role or future is passed into Brain.
struct World { U seed,kind,A,B,noise,bad,delay,drop,agent; };
static_assert(sizeof(World)==36);
constexpr int METRICS=96,OBS=36;
enum Statistic {
    NET,INJURY,REACHED,SAFE,ACTS,SEEK,ASK,RESIST,CREATED,REWIRED,
    FOLDS,RELEASED,CREDIT,WRITTEN,NOTED,DELAYS,WIDTH,SCANNED,HIGHWATER,HIGHN,
    ENDN,BYTES,YOUNG,LEFT,RIGHT,POSTNET,POSTHURT,POSTSEEK,POSTACT,POSTWIN,
    LAG,RETAIN,ENDGOOD,ACTIVE_PARENT,PRECISION,NO_FEEDBACK,GREW_LATE,
    SUM_BYTES,SUM_N,TRIED_NEW,PRIOR_TOUCH,INDEXED,MAX_USED,CODE_1,CODE_2,
    GOOD_0=45,AGENT_0=53,TRIP=59,TIME=60,USED_BITS=61,HEALTH=62,PENALTY=63
};
MC U cycle12(U z,U b){b%=12;return ((z<<b)|(z>>(12-b)))&4095u;}
MC U damage(const World& w,int phase){
    U x=(1u<<w.bad)-1u;
    return cycle12(x,random_word(w.seed,0,120)%12+phase*6)
        |(cycle12(x,random_word(w.seed,0,121)%12+phase*6)<<12);
}
MC U measurement(U seed,U t,U stream,U code,U broken,U stuck,U rate){
    U r=random_word(seed,t,stream);
    U changes=0;
    if(rate){
        changes=r&random_word(seed,t,stream+1)&random_word(seed,t,stream+2);
        if(rate>=4)changes&=random_word(seed,t,stream+3);
        if(rate>=5)changes&=random_word(seed,t,stream+4);
    }
    U fault=(stuck&random_word(seed,0,106))|(~stuck&random_word(seed,t,stream+5));
    return (((code^changes)&~broken)|(fault&broken))&low24;
}
MC Contact signals(const World& w,U tick,U first,U second,U broken){
    U code=(random_word(w.seed,first,101)&4095u)|((random_word(w.seed,second,102)&4095u)<<12);
    U locked=(w.seed%3u)==0?0u:(w.seed%3u)==1?low24:0x555555u;
    return {measurement(w.seed,tick,16,code,broken,locked,w.noise),
            measurement(w.seed,tick,24,code,broken,locked,w.noise),
            measurement(w.seed,tick,32,code,broken,locked,w.noise)};
}
struct Stats {
    int v[METRICS];
    MC void decision(const Brain& b,const Action& a,bool post){
        int z=a.ticket.motor;
        v[64]+=a.parents;v[65]+=a.links;v[66]+=a.motors;
        v[67]+=a.motors*4;v[68]+=a.motors*6;v[69]+=a.scanned;v[70]+=a.relabel;
        for(int bit=0;bit<8;bit++)v[80+bit]+=(a.path>>bit)&1;
        v[88]+=bool(a.ticket.h&PROBE);
        v[89]+=bool(a.ticket.h&CHECK);
        v[ACTS]++;v[SAFE]+=(z==0);v[SEEK]+=a.changed;v[ASK]+=a.requested;
        v[RESIST]+=a.resisted;v[CREATED]+=a.formed;v[REWIRED]+=a.retired;
        v[WIDTH]+=ones(a.mask);v[SCANNED]+=a.reads;
        v[HIGHWATER]=hi(v[HIGHWATER],b.heap.load());v[HIGHN]=hi(v[HIGHN],b.heap.used);
        v[POSTSEEK]+=post*a.changed;v[POSTACT]+=post;
        v[ACTIVE_PARENT]+=int(a.va||a.vb);
        v[GREW_LATE]+=int(a.formed&&b.heap.used>12);
        v[SUM_BYTES]+=b.heap.load();v[SUM_N]+=b.heap.used;
        Node r=b.heap.get(a.ticket.id);
        v[TRIED_NEW]+=int(z&&r.seen(z)==0);
        v[PRIOR_TOUCH]+=int(r.seen(z)!=0);v[INDEXED]+=int(r.a==a.ticket.first&&r.b==a.ticket.second);
        v[MAX_USED]=hi(v[MAX_USED],int(r.visits));v[AGENT_0+z]++;
        if(a.ticket.id<0||a.ticket.id>=b.heap.used||b.pending>2||b.heap.used>16||b.heap.load()>SPACE)
            v[TRIP]++;
    }
    MC void consequence(const Receipt& r,int i,int episodes,int y,int shown,int lag,bool high,bool post,
                        bool back,int since,int valid){
        v[70]+=r.sweep;
        for(int k=0;k<2;k++){
            const Write& t=r.log[k];
            v[69]+=t.scan;
            for(int bit=0;bit<8;bit++)v[71+bit]+=(t.flags>>bit)&1;
            v[79]+=1-t.valid;
        }
        v[NET]+=y;v[INJURY]+=int(y<=-24);v[REACHED]+=high;
        v[FOLDS]+=r.folded;v[RELEASED]+=r.bytes;v[CREDIT]+=r.credited;v[WRITTEN]+=r.edits;
        v[PRECISION]+=r.precision;v[NOTED]+=shown!=0;v[NO_FEEDBACK]+=shown==0;v[DELAYS]+=lag;
        v[POSTNET]+=post*y;v[POSTHURT]+=post*int(y<=-24);v[POSTWIN]+=post*int(high);
        if(post&&high)v[LAG]=lo(v[LAG],since);
        v[RETAIN]+=back*y;v[ENDGOOD]+=back*int(high);
        v[GOOD_0+8*i/episodes]+=y;v[TIME]+=back;
        v[HEALTH]+=valid;v[PENALTY]+=y<=-24?-y:0;
    }
    MC void finish(const Brain& b,U arm){
        v[91]=b.local.success;v[92]=b.local.shock;
        U state=31;
        for(int k=0;k<16;k++){
            state=hash(state+U(b.tags[k]));
            if(arm>=2){
                int s=b.tags[k],mate=partner(s);
                v[93]+=bool(s&SLEEP);
                v[94]+=mate>=0;
                if(s&STRIKE)v[95]++;
                if(s>=4096||winner(s)>5||(s&&k>=b.heap.used))v[TRIP]++;
                if(mate>=0&&(mate>=b.heap.used||mate==k||partner(b.tags[mate])!=k))v[TRIP]++;
                if((s&SLEEP)&&(!confident(b.heap.get(k),s)||(s&STRIKE)))v[TRIP]++;
            }
        }
        v[90]=int(state);
        v[ENDN]=b.heap.used;v[BYTES]=b.heap.load();v[YOUNG]=b.heap.young;
        v[LEFT]=b.left.used;v[RIGHT]=b.right.used;
        U a=1,z=0;
        for(int i=0;i<b.heap.used;i++){
            Node r=b.heap.get(i);
            if(r.a>=b.left.used||r.b>=b.right.used||r.tail>b.heap.young)v[TRIP]++;
            if(r.tail){
                if(z&(1u<<r.tail))v[TRIP]++;
                z|=1u<<r.tail;
            }
            for(int k=0;k<16;k++)a=hash(a+b.heap.raw[i*16+k]);
            for(int k=0;k<K;k++)a=hash(a+U(b.heap.extra(r,k)));
        }
        if(ones(z)!=b.heap.young||b.pending!=0)v[TRIP]++;
        v[CODE_1]=int(a);
        U d=7;
        for(int k=0;k<2;k++){
            const Bank& bank=k?b.right:b.left;
            for(int j=0;j<bank.used;j++){
                auto& cell=bank.cells[j];
                d=hash(d+cell.key+U(cell.previous)*4096u+U(cell.seen)*0x2020201u);
                for(int y=0;y<K;y++)d=hash(d+U(cell.q[y]));
            }
        }
        v[CODE_2]=int(d);v[USED_BITS]=b.clock;
    }
};
MC void log_event(U *p,Contact sense,const Brain& b,const Action& d,U rnd){
    if(!p)return;
    p[0]=sense.a;p[1]=sense.b;p[2]=sense.c;p[3]=d.key;p[4]=d.mask;
    p[5]=quart(d.ticket.motor,d.greedy,d.changed,d.resisted);
    p[6]=quart(d.ticket.id,d.ticket.first,d.ticket.second,d.formed+2*d.retired+4*d.requested);
    p[7]=quart(d.ticket.strong,d.ticket.weak,d.va,d.vb);
    p[8]=quart(d.ticket.estimate,b.heap.used,b.heap.young,b.pending);
    p[9]=U(d.novelty)+U(d.guard)*1024u;p[10]=rnd;
    p[11]=U(b.clock);p[12]=U(b.heap.load());
    p[13]=p[14]=p[15]=0;
    p[16]=quart(d.ticket.h&3,d.ticket.h&~3,b.local.success,b.local.shock);
    p[17]=d.feature;p[18]=d.digest;
    p[19]=quart(d.parents,d.links,d.motors,d.scanned);
    p[28]=d.info;p[29]=d.options;p[30]=d.path;p[31]=d.parents_read;p[32]=d.leader;
    const Node r=b.heap.get(d.ticket.id);
    p[33]=quart(r.visits,r.tail,d.relabel,d.reads);
    p[34]=d.book;
}
MC void log_end(U *p,int y,int delivered,int lag,const Receipt& r,const Brain& b){
    if(!p)return;
    p[13]=quart(y,delivered,lag,r.credited);
    p[14]=quart(r.folded,r.edits,r.bytes+64*r.precision,b.heap.young);
    p[15]=U(b.heap.load());
}
} // namespace d118
