// This test uses arbitrary packets and consequences. No lock instances or
// performance evaluation. Compile with -I<read-only D116 src> for the old ABI.
#include "field.h"
#include "scalar.h"
#include <mg1_field.h>
#include <iostream>
#include <random>
#include <cstring>
#include <tuple>
using namespace d117;
using audit::Vec;
static Vec as_vec(Triple v){return {v.x,v.y,v.z};}
static int norm_sq(Vec v){return v[0]*v[0]+v[1]*v[1]+v[2]*v[2];}
static void brute(std::mt19937& rnd){
    int count=0,turn=0,zero=0,flip=0;
    for(int a=1;a<=3;a++){
        auto v=direction(a);
        for(int m=0;m<16000;m++){
            Triple q,d;
            auto pick=[&](){return m<1000?int((rnd()%2)*32)-8:int(rnd()%33)-8;};
            q={pick(),pick(),pick()};
            d={pick()-q.x,pick()-q.y,pick()-q.z};
            Vec best{};
            int loss=100000;
            // All 1,089 pairs. No clipping, division, floor or linear search heuristic.
            for(int l=-8;l<=24;l++)for(int r=-8;r<=24;r++){
                int u=l-q.x,w=r-q.y,j=-v.x*u-v.y*w;
                if(j+q.z < -8 || j+q.z>24)continue;
                int score=norm_sq(Vec{u-d.x,w-d.y,j-d.z});
                if(score<loss){loss=score;best={u,w,j};}
            }
            Residual solver=inhibited(q,d,v);
            Vec witness=audit::closest(as_vec(q),as_vec(d),as_vec(v));
            assert(solver.trials==33&&as_vec(solver.delta)==best&&witness==best);
            assert(!v.dot(solver.numerator)&&!v.dot(solver.delta));
            const auto p=solver.numerator;
            assert(p.x==d.x*v.power()-v.x*v.dot(d)&&p.y==d.y*v.power()-v.y*v.dot(d)&&
                   p.z==d.z*v.power()-v.z*v.dot(d));
            count++;
            zero+=(best==Vec{});
            turn+=v.dot(d)!=0&&best!=Vec{};
            flip+=solver.delta.reverses(d);
        }
    }
    assert(turn&&zero&&flip);
    std::cout<<"brute pairs per case 1089, exact cases "<<count<<", zero "<<zero<<", nonparallel "<<turn<<", flipped "<<flip<<"\n";
}
static Brain fixture(bool mature,bool match){
    Brain b{};
    b.heap.assign(0,0,0,true,false);
    Node n=b.heap.get(0);
    if(mature)b.heap.release(n,true);
    n.q[1]=20;n.mark(1,5);n.visits=mature?6:1;
    b.heap.put(0,n);
    b.left.used=2;b.right.used=1;
    b.left.cells[0].q[1]=9;b.left.cells[0].seen=2;
    b.right.cells[0].q[1]=13;b.right.cells[0].seen=2;
    b.tags[0]=1;
    b.waiting[0]={0,S(!match),0,1,8,8,18,2};
    b.waiting[1]={0,0,0,0,8,8,4,2}; b.pending=2;
    return b;
}
static void rules(){
    static_assert(sizeof(Brain)==sizeof(mg1::Brain)&&sizeof(Policy)==sizeof(mg1::Policy));
    for(bool mature:{false,true})for(bool exact:{false,true}){
        Write records[4];
        for(int arm=0;arm<4;arm++){
            auto b=fixture(mature,exact);
            const auto r=b.settle(2,arm);
            records[arm]=r.log[0];
            assert(r.credited==2&&b.pending==0&&r.log[1].prior==0);
            assert(r.log[0].h==2&&r.log[0].prior==1);
            assert(bool(r.log[0].flags&1)==(mature&&exact));
            if(!mature||!exact)assert(r.log[0].applied.minus(r.log[0].raw).power()==0);
        }
        if(mature&&exact){
            auto t=records[3];
            assert(t.applied.power()&&t.v.dot(t.raw)&&!t.v.dot(t.applied));
            assert(records[2].applied.minus(t.stiff).power()==0);
            assert(records[1].applied.minus(t.raw).power()==0);
            assert(records[0].applied.minus(t.raw).power()==0);
            assert(records[2].applied.minus(t.applied).power()!=0);
        }
    }
    Brain b=fixture(true,true);
    b.tags[0]=0;
    auto wrote=b.settle(24,3);
    assert(wrote.log[0].flags&8);
    assert(!(wrote.log[0].flags&1));
    assert(code_at(b.tags[0],1)==2);
    assert(b.local.state()==1);
    b.local.paid(-48,24);
    assert(b.local.state()==3);
    b.local.paid(2,24);
    assert(b.local.state()==2);
    std::cout<<"state "<<sizeof(Brain)<<" B, policy "<<sizeof(Policy)<<" B, heap "<<SPACE
             <<" B, exact/mismatch, young/folded, latch, lag and arm commit OK\n";
}
static void synthetic(std::mt19937& random){
    int seen[4]{},cases=0;
    for(int trial=0;trial<64;trial++)for(int arm=0;arm<4;arm++){
        Policy p{};audit::Recipe model{};mg1::Policy original{};
        for(auto& weight:model.edge)weight=int(random()%21)-10;
        model.cut=arm;std::memcpy(p.data,model.edge,200);p.mode=arm;std::memcpy(original.data,p.data,200);
        Brain b{};audit::Machine other{};mg1::Brain old{};
        int stats[80]{};
        U events[2][32]{},gold[2][32]{},arch[2][16]{};
        for(int t=0;t<512;t++){
            for(int j=0;j<=1;j++){
                U c=(trial%2)?U(random()&low24):U(random()%3)*4095u+uint32_t(j)*65536u;
                Contact sense={c,c,c};
                if(!(trial%2))sense.a^=U(random()%8);
                U tie=random();
                Action d=b.act(p,sense,tie);
                log_event(events[j],sense,b,d,tie);
                auto a=other.choose(model,0,{sense.a,sense.b,sense.c},tie);
                audit::record(gold[j],other,a,{sense.a,sense.b,sense.c},tie);
                if(!arm){
                    mg1::Contact f{sense.a,sense.b,sense.c};
                    auto action=old.act(original,0,f,tie);
                    mg1::log_event(arch[j],f,old,action,tie);
                }
                if(!j){
                    log_end(events[j],0,0,3,Receipt{},b);
                    audit::logged(gold[j],other,0,0,3,audit::Result{});
                    if(!arm)mg1::log_end(arch[j],0,0,3,mg1::Receipt{},old);
                }
            }
            const int outcomes[6]={4,2,24,-48,24,2};
            int y=outcomes[random()%6];
            auto r=b.settle(y,p.mode);
            auto control=other.pay(y,p.mode,stats);
            if(!arm){
                auto d=old.settle(y,0);
                mg1::log_end(arch[1],y,y,1,d,old);
                assert(std::memcmp(b.heap.raw,old.heap.raw,264)==0);
            }
            log_end(events[1],y,y,1,r,b);
            audit::logged(gold[1],other,y,y,1,control);
            for(int j=0;j<2;j++){
                write_log(events[j],r.log[j]);
                std::copy(control.check[j].begin(),control.check[j].end(),gold[j]+20);
                for(int k=0;k<32;k++){
                    if(events[j][k]!=gold[j][k]){
                        std::cerr<<"mismatch trial/arm/t/j/k "<<trial<<" "<<arm<<" "<<t<<" "<<j<<" "<<k
                                 <<" "<<events[j][k]<<" "<<gold[j][k]<<"\n";
                        std::abort();
                    }
                    if(k<16&&!arm)assert(arch[j][k]==gold[j][k]);
                }
                seen[arm]+=r.log[j].flags&1;
                cases++;
            }
        }
    }
    std::cout<<"mock action and write records "<<cases<<", all 32 words matched, old 16 matched for Anchor, gated";
    for(int x:seen){assert(x>0);std::cout<<" "<<x;}
    std::cout<<"\n";
}
int main(){
    std::mt19937 engine(117);
    brute(engine);rules();synthetic(engine);
}
