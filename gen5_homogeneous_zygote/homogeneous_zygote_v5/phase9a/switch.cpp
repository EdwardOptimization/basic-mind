// Supplemental electrical unit challenge. No training, material world or hidden contact sensors.
#include <cassert>
#include <fstream>
#include <cstring>
#include <cstddef>
#include "socket.hpp"
#include <sstream>
#include <vector>
#include <omp.h>
using namespace tide;
struct Loom {
    int id[32],pol[32];
    void shuffle(int n,U r){
        for(int j=0;j<n;++j){
            int k=mix(r+U(j))%U(j+1);
            if(k!=j)id[j]=id[k];
            id[k]=j;pol[j]=int(mix(r+793u*U(j)+235u)&1)*2-1;
        }
    }
};
int main(int argc,char **argv){
    assert(argc==3);
    DNA g;std::ifstream src(argv[1],std::ios::binary);src.read((char*)&g,LENGTH);
    assert(src.good() && src.peek()==EOF);
    std::ofstream log(argv[2]);
    log<<"shape,world,plastic_off,epoch,block,alignment,cue_inverted,count\n";
    std::vector<std::string> rows(3*256*2);
    omp_set_dynamic(0);
#pragma omp parallel for num_threads(16) schedule(dynamic,1) collapse(3)
    for(int h=0;h<3;++h)for(int j=0;j<256;++j)for(int off=0;off<2;++off){
        std::ostringstream lines;
        const U seed=62000000u+10000*h+j;
        int ns=h==0?5:(h==1?13:23),na=h==0?2:(h==1?3:5);
        anonymous_bus::Socket animal{};
        animal.birth(ns,na,mix(seed+6793),CAP,off?Fixed:Intact);

        for(int pass=0;pass<2;++pass){
            Loom s{},a{};s.shuffle(ns,mix(seed+879U*pass));a.shuffle(na,mix(seed+3387U*pass+76u));
            for(int block=0;block<8;++block){
                int real=0,ghost=0;
                for(int t=0;t<32;++t){
                    int z[24],rev[24],cue[24];
                    // Each physical bit is balanced in every 16-tick pair. Extra channels are exchangeable distractors.
                    for(int i=0;i<ns;++i){
                        int sign=int(mix(seed+787u*i+619u*(2*block+t/16)+pass*37141u)&1u)*2-1;
                        cue[i]=sign*(1-2*((t/8)%2));
                    }
                    for(int i=0;i<ns;++i){
                        z[i]=s.pol[i]*cue[s.id[i]]*768;
                        rev[i]=(s.id[i]<na)?-z[i]:z[i];
                    }
                    // This read-only counterfactual has the same internal history and innovations.
                    // Its command is not executed and contributes no credit to the organism.
                    anonymous_bus::Socket copy;copy.ns=ns;copy.na=na;copy.cap=animal.cap;copy.cut=animal.cut;copy.flux=animal.flux;copy.last_tax=animal.last_tax;copy.path=animal.path;auto &a0=animal.p; auto &b0=copy.p;
                    // Only allocated cells have state. A new daughter is value-initialized at mitosis.
                    std::memcpy(&b0,&a0,offsetof(Pool,z)+a0.n*sizeof(Cell));
                    std::memcpy(&b0.copy,&a0.copy,sizeof(Pool)-offsetof(Pool,copy));
                    int fake[6]{},cmd[6]{};
                    copy.act(g,rev,fake);
                    animal.act(g,z,cmd);
                    int flow=0;
                    for(int d=0;d<na;++d){
                        flow+=a.pol[d]*cue[d]*cmd[a.id[d]];
                        ghost+=a.pol[d]*cue[d]*fake[a.id[d]];
                    }
                    real+=flow;
                    // Bench clamp supplies metabolic stock, as in nonlethal 8B.
                    int tax=animal.last_tax;
                    animal.flux=animal.units(flow/(4*na)-tax);
                }
                lines<<h<<','<<seed<<','<<off<<','<<pass<<','<<block<<','<<real<<','<<ghost<<','<<32*na<<'\n';
            }
        }
        rows[(h*256+j)*2+off]=lines.str();
    }
    for(auto& r:rows)log<<r;
    log.close();assert(log.good());
}
