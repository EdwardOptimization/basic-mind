#pragma once
#include "field.h"
// Held-domain physics. Only Contact, an independent tie break and signed consequences reach the learner.
namespace d118 {
struct Latch {
    int toxic,prior,switched,third,base,slope,hazard_offset;
    MC void initialize(U seed,int k){
        toxic=int(random_word(seed,k,210)%5);
        int rank=int(random_word(seed,k,211)%4);
        int next=(rank+1+int(random_word(seed,k,212)%3))%4;
        prior=(toxic+rank+1)%5;
        switched=(toxic+next+1)%5;
        int pick=int(random_word(seed,k,216)&1);
        int unique=-1;
        for(int z=0;z<4;z++)if(z!=rank&&z!=next){
            if(!pick)unique=z;
            --pick;
        }
        third=(toxic+unique+1)%5;
        assert(unique>=0&&prior!=switched&&third!=toxic&&third!=prior&&third!=switched);
        base=int(random_word(seed,k,213)%5);
        slope=1+int(random_word(seed,k,214)%4);
        hazard_offset=1+int(random_word(seed,k,215)%4);
    }
    MC int payoff(int route,int key,int rule) const {
        if(route==0||key==0)return 4;
        int needle=route-1;
        int target=(base+slope*needle)%5;
        if(needle==toxic||key-1==(target+hazard_offset)%5)return -48;
        if(needle==(rule==2?third:rule==1?switched:prior)&&key-1==target)return 24;
        return 2;
    }
};
MC void rollout(const Policy& stored,const World& w,int episodes,Stats& s,U* trail){
    assert((w.kind==116||w.kind==118)&&w.A>=2&&w.A<=4&&w.B==6&&w.drop==0&&(episodes==1024||episodes==2560));
    Brain b{};
    const Policy& p=stored;
    Latch parts[4];
    for(int i=0;i<int(w.A);i++)parts[i].initialize(w.seed,i);
    int turn=384+int(random_word(w.seed,0,201)%128);
    int back=768+int(random_word(w.seed,0,202)%128);
    const int edge[6]={turn,back,1152+int(random_word(w.seed,0,221)%128),
                       1536+int(random_word(w.seed,0,222)%128),1920+int(random_word(w.seed,0,223)%128),
                       2304+int(random_word(w.seed,0,224)%128)};
    U broken=damage(w,0);
    s.v[LAG]=128;
    for(int t=0;t<episodes;t++){
        bool post=t>=turn&&t<turn+128;
        bool changed=false;
        for(int k=0;k<6;k++)changed^=t>=edge[k];
        int room=int(random_word(w.seed,t,203)%w.A);
        int idle_a=int(random_word(w.seed,t,204)%(w.delay+1));
        int idle_b=int(random_word(w.seed,t,205)%(w.delay+1));
        U* row=trail?trail+size_t(t)*2*OBS:nullptr;
        // Physical entry. No payment, oracle, or location identifier.
        Contact x=signals(w,2*t,room,0,broken);
        U tie1=random_word(w.agent,2*t,130);
        Action a=b.act(p,x,tie1);
        s.decision(b,a,post);log_event(row,x,b,a,tie1);
        log_end(row,0,0,idle_a,Receipt{},b);
        // The first action physically selects the pose of the second contact.
        int route=a.ticket.motor;
        Contact z=signals(w,2*t+1,room,1+route,broken);
        U tie2=random_word(w.agent,2*t+1,130);
        Action c=b.act(p,z,tie2);
        U* second=row?row+OBS:nullptr;
        s.decision(b,c,post);log_event(second,z,b,c,tie2);
        int rule=(w.kind==118&&t>=back)?2:int(changed);
        int y=parts[room].payoff(route,c.ticket.motor,rule);
        int shown=y;
        Receipt receipt=b.settle(shown,p.mode);
        write_log(row,receipt.log[0],receipt.sweep,receipt.book);
        write_log(second,receipt.log[1],receipt.sweep,receipt.book);
        log_end(second,y,shown,idle_b,receipt,b);
        s.consequence(receipt,t,episodes,y,shown,idle_a+idle_b,y==24,post,t>=back,t-turn,
                      ones(a.mask&~broken)+ones(c.mask&~broken));
    }
    s.finish(b,p.mode);
}
} // namespace d118
