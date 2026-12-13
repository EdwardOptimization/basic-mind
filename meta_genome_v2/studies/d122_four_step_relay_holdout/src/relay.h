#pragma once
#include "energy.h"
#include "legacy/cell.h"
// D122. Field owns the latch and all laws. The learner receives only Contact, tie and Result.
namespace v2 {
struct Door {
    int unsafe,order[3],offset,slope;
    V2 void init(U key,int place){
        unsafe=int(roll(key,place,410)%5);
        int clear[4];
        for(int i=0;i<4;i++)clear[i]=(unsafe+i+1)%5;
        for(int j=0;j<3;j++){
            int take=int(roll(key,place,411+j)%(4-j));
            order[j]=clear[take];
            for(int r=take;r<3-j;r++)clear[r]=clear[r+1];
        }
        offset=int(roll(key,place,414)%5);
        slope=1+int(roll(key,place,415)%4);
    }
    V2 int try_pair(int u,int v,int law,bool back,bool passed,bool severe,bool simple)const{
        if(!u||!v)return 1;
        int reward=law&&!simple?(back?24:16):(back?40:28);
        if(simple)return reward;
        int route=u-1,lock=(offset+slope*route)%5;
        int delta=(v-1+5-lock)%5;
        if(route==unsafe||!delta)return severe?-192:-48;
        bool valid=back?(route==order[0]||route==order[1]):route==order[law];
        return passed&&valid&&delta<=2?reward:2;
    }
};
struct Relay {
    Setting w;
    Door door[5];
    U faults;
    int edge[6],ease,law,room,prior,node,unlocked;
    V2 void open(const Setting& z,int transition){
        w=z;ease=transition;
        for(int i=0;i<5;i++)door[i].init(w.key,i);
        for(int j=0;j<6;j++)edge[j]=192*(j+1)+int(roll(w.key,j+1,405)%32);
        faults=broken(w.key,w.damage,0);
        law=room=prior=node=unlocked=0;
    }
    V2 int stage(int n)const{
        if(w.kind==3)return 0;
        if(w.kind==2)return (n>=edge[0])+(n>=edge[1]);
        int k=0;
        for(int i=0;i<(w.kind==1?6:2);i++)k^=n>=edge[i];
        return k;
    }
    V2 Contact sense(int t,int){
        int phase=t&3;
        if(!phase){
            room=int(roll(w.key,t/4,403)&1);
            law=stage(t/4);prior=0;node=0;unlocked=0;
        }
        int source=phase<2?room:node;
        int face=phase%2?prior+1:0;
        if(w.kind==3)source=face=0;
        return tactile(w,t,source,face,faults);
    }
    V2 Result touch(int t,int m,int){
        if(!(t&1)){prior=m;return {0,0};}
        bool back=t&2;
        bool severe=!(roll(w.key,t/4,420+int(back))%32);
        bool simple=w.kind==3||t>=ease;
        int amount=door[back?node:room].try_pair(prior,m,law,back,!back||unlocked,severe,simple);
        if(!back){
            unlocked=amount>=12;
            node=2+(prior+2*m+int(roll(w.key,room,418)%3))%3;
        }
        return {amount,1};
    }
};
// A write-only receipt prepared on the preceding settlement. Not visible from Brain.
struct Capture{U reached;B raw[964];};
static_assert(sizeof(Capture)==968&&sizeof(Brain)==964&&offsetof(Brain,pool)==256&&offsetof(Brain,prev)==940);
struct Recorded:Brain{
    int boundary;
    Capture* dest;
    V2 Changes pay(const Gene& g,int y,int cut){
        auto v=Brain::pay(g,y,cut);
        if(sensory.tick==boundary){
            dest->reached=1;
            memcpy(dest->raw,static_cast<const Brain*>(this),sizeof(Brain));
        }
        return v;
    }
};
struct Older {
    d118::Brain b;
    d118::Policy p;
    int fuel;
    V2 int active()const{
        int n=b.heap.used;
        if(p.mode==3)for(int i=0;i<b.heap.used;i++)n-=bool(b.tags[i]&d118::SLEEP);
        return n;
    }
    V2 int parents()const{return b.left.used+b.right.used;}
    V2 int load()const{return b.heap.load();}
    V2 Decision act(const Gene&,Contact s,U toss,int){
        Decision d{};
        const auto e=b.act(p,{s.x,s.y,s.z},toss);
        auto q=e.ticket;
        d.code=e.key;d.mask=e.mask;d.before=d.motor=q.motor;d.next=e.greedy;
        d.formed=e.formed+e.retired;d.evicted=e.retired;
        d.wake=bool(q.h&d118::PROBE);d.parallel=bool(e.path&d118::PARALLEL);
        d.slot=q.id;d.at=q.first+8*q.second;d.age=b.heap.get(q.id).visits;
        d.queued=b.pending-1;d.signature=int(e.digest);d.route=e.path;
        d.parents=e.parents_read;d.alpha=words(q.strong,q.weak,q.estimate,q.h);
        return d;
    }
    V2 Changes pay(const Gene&,int y,int){
        Changes r{};
        auto v=b.settle(y,p.mode);
        r.paid=v.credited;r.fold=v.folded;
        for(int i=0;i<2;i++){
            const auto& z=v.log[i];
            r.delta[i]=z.actual.pack(z.flags);r.sleep+=bool(z.flags&d118::SECOND);
            assert(z.valid);
        }
        return r;
    }
};
// Plan contains only executor configuration, never a learner-visible trait.
struct Line { int history,cut,comfort; };
V2 void trial(const Gene& g,const Line& line,const Setting& w,int length,Stats& s,Event* tape,Capture& checkpoint){
    Relay field;
    const int at=4*int(w.pad);
    field.open(w,line.comfort?at:length);
    assert(field.edge[0]*4==at&&int(w.count)*4==length);
    if(line.history){
        Older animal{};
        animal.p.mode=line.history==1?0:3;
        memcpy(animal.p.data,g.g,200);
        run<true>(g,animal,field,length,0,at,s,tape);
    }else{
        Recorded body;
        memset(static_cast<Brain*>(&body),0,sizeof(Brain));
        body.boundary=at;body.dest=&checkpoint;
        run<true>(g,body,field,length,line.cut,at,s,tape);
    }
}
} // v2

