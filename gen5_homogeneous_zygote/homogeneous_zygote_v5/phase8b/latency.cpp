#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <cassert>
#include <cstdio>
#include "kernel.hpp"
using namespace germ;
int main(int argc,char **argv){
    assert(argc==2);
    DNA champion;std::ifstream f(argv[1],std::ios::binary);f.read((char*)&champion,16);assert(f.good());
    for(int mode=0;mode<=3;++mode){
        DNA g=champion;
        // Worst-case synthetic graph with all channels bonded. Never enters selection or scoring.
        if(mode==3) {
            for(int j=20;j<32;++j){
                int shift=(j&1)*4;
                int nucleotide=(j==20||j==26||j==29)?15:((j==24||j==28)?0:8);
                g.byte[j/2]=B((g.byte[j/2]&~(15<<shift))|(nucleotide<<shift));
            }
        }
        const int ns[]={16,14,19,24},na[]={3,2,4,6};
        Body<24,6> b{};Work w{};
        b.birth(ns[mode],na[mode],85444);
        std::array<double,20000> dt;
        unsigned sum=0;
        for(int t=-3000;t<int(dt.size());t++){
            int input[24];for(int i=0;i<ns[mode];++i)input[i]=dev(mix(73u*U(t)+i));
            int delta=dev(mix(U(t)+2307u))/4;
            auto beg=std::chrono::steady_clock::now();
            Bill fee=b.act(g,Intact,input,w);
            b.feedback(g,Intact,input,w,delta-fee.tax(b.n,b.edges));
            auto end=std::chrono::steady_clock::now();
            sum+=unsigned(b.command[0]);
            if(t>=0)dt[t]=std::chrono::duration<double,std::micro>(end-beg).count();
        }
        std::sort(dt.begin(),dt.end());
        std::printf("%d %d %d %.6f %.6f %.6f %u\n",mode,b.n,b.edges,dt[9999],dt[18999],dt[19799],sum);
        if(mode==3)assert(b.n==CAP&&b.edges==CAP*(CAP-1+24+6));
    }
}
