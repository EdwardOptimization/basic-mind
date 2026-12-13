// Unpacked independent evaluator. Does not include the device controller or physics.
#include "mg1_alternate.h"
namespace audit {
struct Table {
    int reward[2][6][6];
    void make(I r,int chamber){
        const int danger=1+int(generate(r,chamber,210)%5);
        int clear[4]{},n=0;
        int direction=danger;
        do {
            direction=direction==5?1:direction+1;
            if(direction!=danger)clear[n++]=direction;
        }while(direction!=danger);
        const int i=int(generate(r,chamber,211)%4);
        int j=i+int(generate(r,chamber,212)%3)+1;
        if(j>=4)j-=4;
        int required=1+int(generate(r,chamber,213)%5);
        const int incr=1+int(generate(r,chamber,214)%4);
        const int unsafe=1+int(generate(r,chamber,215)%4);
        for(int stage=0;stage<2;stage++)for(auto& row:reward[stage])std::fill(row,row+6,4);
        for(int gate=1;gate<=5;gate++){
            int trap=required+unsafe;
            if(trap>5)trap-=5;
            for(int key=1;key<=5;key++){
                int v=gate==danger||key==trap?-48:2;
                reward[0][gate][key]=reward[1][gate][key]=v;
            }
            if(gate==clear[i])reward[0][gate][required]=24;
            if(gate==clear[j])reward[1][gate][required]=24;
            required+=incr;
            if(required>5)required-=5;
        }
        assert(n==4&&clear[i]!=clear[j]);
    }
};
static void play(const Recipe& candidate,const Scene& scene,int length,int *x,I *trace){
    assert(scene.type==116&&length==1024&&scene.rows<=4&&scene.rows>=2);
    Table chambers[4];
    for(unsigned i=0;i<scene.rows;i++)chambers[i].make(scene.r,int(i));
    Machine state{};
    std::fill(x,x+64,0);x[30]=128;
    const int at=384+int(generate(scene.r,0,201)&127);
    const int reset=768+int(generate(scene.r,0,202)&127);
    const I faulty=faultset(scene,0);
    const bool ablate=bool(candidate.cut&1073741824u);
    Recipe program=candidate;program.cut&=~1073741824u;
    I option=program.cut;
    for(int trial=0;trial<length;trial++){
        if(ablate&&trial==at)option|=128;
        bool following=trial-at>=0&&trial-at<128;
        int chamber=int(generate(scene.r,trial,203)%scene.rows);
        int elapsed=0,reliable=0;
        int executed[2]={};
        for(int move=0;move<2;move++){
            int slot=move?executed[0]+1:0;
            int time_index=trial*2+move;
            Sample pressure=emit(scene,time_index,chamber,slot,faulty);
            I dice=generate(scene.dice,time_index,130);
            Event action=state.choose(program,option,pressure,dice);
            executed[move]=action.arm;
            audit_step(x,state,action,following);
            reliable+=size_of(action.keep&~faulty);
            I* dest=trace?trace+size_t(time_index)*16:nullptr;
            record(dest,state,action,pressure,dice);
            int wait=int(generate(scene.r,trial,204+move)%(scene.hold+1u));
            elapsed+=wait;
            for(int u=0;u<wait;u++)state.idle(option);
            if(!move){
                logged(dest,state,0,0,wait,Result{});
                continue;
            }
            int phase=(trial>=at)-(trial>=reset);
            int combined=chambers[chamber].reward[phase][executed[0]][executed[1]];
            int observed=option&8192?0:combined;
            const auto update=state.pay(observed,option);
            logged(dest,state,combined,observed,wait,update);
            outcome(x,trial,length,combined,observed,elapsed,combined==24,update,
                    following,trial-at,trial>=reset,reliable);
        }
    }
    finish(x,state);
}
extern "C" int measure(const Recipe* p,const Scene* w,int n,int count,int steps,int* out,I* detail,float* timing){
    (void)timing;
    #pragma omp parallel for schedule(dynamic,16) num_threads(12)
    for(int i=0;i<count*n;i++){
        play(p[i/n],w[i%n],steps,out+size_t(i)*64,detail?detail+size_t(i)*steps*32:nullptr);
    }
    return 0;
}
}
