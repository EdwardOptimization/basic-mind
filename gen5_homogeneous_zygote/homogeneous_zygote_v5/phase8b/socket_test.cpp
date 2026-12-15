// Out-of-selection bench. Wire identities never enter the organism.
// All ports are independently relabelled AND phase-inverted at an unannounced time.
#include "kernel.hpp"
#include <cassert>
#include <fstream>
#include <iostream>
using namespace germ;
struct Loom {
    int order[32],pol[32];
    void setup(int n,U seed){
        for(int j=0;j<n;++j){
            int k=int(mix(seed+U(j))%U(j+1));
            if(j!=k)order[j]=order[k];
            order[k]=j;pol[j]=int(mix(seed+U(j)*13891u+571u)&1)*2-1;
        }
    }
};
int main(int argc,char **argv){
    assert(argc==3);
    std::ifstream f(argv[1],std::ios::binary);
    DNA g{};f.read((char*)&g,sizeof(g));assert(f.good()&&f.peek()==EOF);
    std::ofstream out(argv[2]);
    out<<"socket,world,off,epoch,block,dot,commands,active_weights,weight_movement\n";
    for(int h=0;h<3;++h)for(int j=0;j<256;++j){
        U w=85000000u+10000*h+j;
        int ns=h==0?5:(h==1?13:23),na=h==0?2:(h==1?3:5);
        for(int variant=0;variant<2;++variant){
            Body<32,8> live{}; Work scratch{};int y[32]={};
            live.birth(ns,na,mix(w+9631));
            Cut cut=variant?Fixed:Intact;
            for(int epoch=0;epoch<2;++epoch){
                Loom eyes{},motors{};
                eyes.setup(ns,mix(w+epoch*3211+233));
                motors.setup(na,mix(w+epoch*9931+837));
                for(int b=0;b<8;++b){
                    int sum=0,n=0,plastic=0,terms=0;
                    for(int t=0;t<32;++t){
                        for(int a=0;a<ns;++a){
                            int i=eyes.order[a];
                            int analog=dev(mix(w+i*199u))/2+dev(mix(w+i+t*619u))/8;
                            y[a]=analog*eyes.pol[a];
                        }
                        Bill bill=live.act(g,cut,y,scratch);
                        int dot=0;
                        for(int a=0;a<na;++a){
                            int hidden=int(mix(w+motors.order[a]*911u)&1)*2-1;
                            dot+=hidden*motors.pol[a]*live.command[a];
                        }
                        sum+=dot;n+=na;
                        int old[CAP][8][K];
                        for(int i=0;i<CAP;++i)for(int a=0;a<na;++a)if(live.output[i][a].on)
                            for(int l=0;l<K;++l) old[i][a][l]=live.output[i][a].w[l];
                        live.feedback(g,cut,y,scratch,dot/(4*na)-bill.tax(live.n,live.edges));
                        for(int i=0;i<CAP;++i)for(int a=0;a<na;++a)if(live.output[i][a].on)
                            for(int l=0;l<K;++l){++terms;plastic+=int(old[i][a][l]!=live.output[i][a].w[l]);}
                    }
                    out<<h<<','<<w<<','<<variant<<','<<epoch<<','<<b<<','<<sum<<','<<n<<','<<terms<<','<<plastic<<'\n';
                }
            }
        }
    }
    out.close();assert(out.good());
}
