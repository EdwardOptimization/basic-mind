// Synthetic law verification. No deployment input, model selection, or formal identifiers.
#include "relay.h"
#include "relay_ref.cc"
#include <array>
#include <cstdio>
#include <random>
#include <type_traits>
namespace {
void enumerate(){
    using namespace v2;
    long long paths=0;
    int extreme=0,minor=0,shifts=0;
    for(int ix=0;ix<64;ix++){
        const U seed=(81081000u+ix)*2654435761u+0x640db9d7u;
        Setting w{seed,2,640,5,1,0,33,192+roll(seed,1,405)%32};
        check2::Scene record{seed,2,640,5,1,0,33,w.pad};
        Relay device;device.open(w,2560);
        check2::Circuit ref(record,false,2560);
        int rules[2][3]{};
        for(int room=0;room<2;room++)for(int phase=0;phase<3;phase++){
            int n=phase?device.edge[phase-1]:0;
            while(int(roll(w.key,n,403)%2)!=room)n++;
            int t=n*4;
            device.sense(t,0);
            ref.epoch=phase;
            ref.observation(t,0);
            assert(device.room==room&&device.law==phase&&ref.rule==phase&&ref.space==room);
            int combinations=0,first=0,valid_cells=0;
            bool positions[5]{};
            for(int a=0;a<=5;a++)for(int b=0;b<=5;b++){
                for(int c=0;c<=5;c++)for(int d=0;d<=5;d++){
                    const int path[4]={a,b,c,d};
                    int front=0,back=0;
                    for(int step=0;step<4;step++){
                        auto input=device.sense(t+step,0);
                        auto x=ref.observation(t+step,0);
                        assert(input.x==x.v[0]&&input.y==x.v[1]&&input.z==x.v[2]);
                        auto y=device.touch(t+step,path[step],0);
                        auto v=ref.step(t+step,path[step],0);
                        assert(y.delivered==v.present&&y.y==v.value);
                        assert(y.delivered==step%2);
                        if(step==1)front=y.y;
                        if(step==3)back=y.y;
                        extreme+=y.y==-192;minor+=y.y==-48;
                    }
                    assert(device.node==ref.lane&&device.node>=2&&device.node<5);
                    if(!a||!b)assert(front==1);
                    if(!c||!d)assert(back==1);
                    if(front>=12){
                        assert(a&&b&&front==(phase?16:28));
                        if(!rules[room][phase])rules[room][phase]=a;
                        assert(rules[room][phase]==a);
                        if(!c&&!d){first++;positions[device.node]=true;}
                    }
                    if(back>=12){
                        assert(front>=12&&c&&d&&back==(phase?24:40));
                        combinations++;
                    }
                    paths++;
                }
            }
            for(bool on:positions)valid_cells+=on;
            assert(first==2&&combinations==8&&valid_cells==2);
            shifts+=valid_cells;
        }
        for(auto& rule:rules)assert(rule[0]!=rule[1]&&rule[0]!=rule[2]&&rule[1]!=rule[2]);
        for(int t=0;t<640;t++){
            const int p1=t>=device.edge[0],p2=t>=device.edge[1];
            assert(device.stage(t)==p1+p2);
        }
    }
    assert(extreme&&minor);
    std::printf("synthetic exhaustive %lld action paths; both damage levels; all locks, branches, three distinct routes OK (%d)\n",paths,shifts);
}
void states(){
    // Stress dense allocation, relocation, receipts and unused bytes independently of any terrain.
    std::mt19937 rng(610399u);
    int wide=0,relocated=0,fold=0,restore=0;
    for(int trial=0;trial<128;trial++){
        v2::Recorded body{};
        v2::Capture device{};
        check2::Documented reference{};
        check2::Document mirror{};
        check2::DNA g{};v2::Gene genome{};
        for(auto& j:g)j=int(rng()%29)-14;
        for(int j=0;j<20;j++)g[64+11*20+j]=0;
        g[64+11*20]=1;
        memcpy(&genome,g.data(),304);
        body.dest=&device;reference.target=&mirror;
        for(int t=0;t<1024;t++){
            body.boundary=reference.from=t+1;
            body.fuel=reference.energy=32768+int(rng()%50000);
            uint32_t k=rng()%16,word=v2::roll(41,k,101)&0xffffff,coin=rng();
            auto decision=body.act(genome,{word,word,word},coin,0);
            auto same=reference.think(g,{{word,word,word}},coin,0);
            assert(decision.motor==same.selected&&decision.slot==same.idx);
            relocated+=decision.evicted;restore+=decision.wake;
            if(!(t&1))continue;
            int y=std::array<int,8>{1,2,28,40,24,16,-48,-192}[rng()%8];
            device={};mirror={};
            auto q=body.pay(genome,y,0);
            auto r=reference.collect(g,y,0);
            assert(q.fold==r.folded&&device.reached==1&&mirror.reached==1);
            fold+=q.fold;
            wide+=body.pool.n>=14;
            assert(!std::memcmp(&device,&mirror,968));
        }
    }
    assert(wide&&relocated&&fold&&restore);
    std::printf("65536 synthetic 964-byte snapshot checks, including %d dense, %d evictions, %d folds, %d revivals OK\n",wide,relocated,fold,restore);
}
}
int main(){enumerate();states();}

