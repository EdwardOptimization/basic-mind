// Developmental contract, metamorphic wiring and failure boundary checks.
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <fstream>
#include "nursery.hpp"
using namespace germ;
using Creature=Body<32,8>;
static void check_structure(Creature &b){
    int n=0,count=0;
    for(int i=0;i<CAP;++i){
        n+=bool(b.cells[i].key);
        for(int j=0;j<CAP;++j) if(b.inner[i][j].on){
            assert(i!=j && b.cells[i].key && b.cells[j].key);++count;
        }
        for(int j=0;j<b.ns;++j) if(b.input[i][j].on){assert(b.cells[i].key);++count;}
        for(int j=0;j<b.na;++j) if(b.output[i][j].on){assert(b.cells[i].key);++count;}
    }
    assert(b.n==n && b.n>=1 && b.n<=CAP && count==b.edges);
}
static void set(DNA &g,int i,int n){
    int k=i%2*4;g.byte[i/2]=B((g.byte[i/2]&~(15<<k))|((n+8)<<k));
}
static void equal(const Bundle &a, const Bundle &b,int flip) {
    assert(a.on==b.on);
    if(a.on) for(int d=0;d<K;++d){assert(a.e[d]*flip==b.e[d] && a.w[d]*flip==b.w[d]);}
}
static void equivariant(const DNA &g,int ns,int na,U seed){
    Creature a{},b{}; Work s{},t{}; int in[32]={},v[32]={};
    a.birth(ns,na,seed); b.birth(ns,na,seed);
    assert(a.n==1 && !a.edges && !a.feeling && !a.clock);
    int si[32],ai[8],sf[32],af[8];
    auto make=[&](int n, int *idx,int *polarity){
        for(int i=0;i<n;++i){
            int j=int(mix(seed+i)%(i+1)); if(j!=i)idx[i]=idx[j];idx[j]=i;
            polarity[i]=(mix(seed+i+179)&1)?1:-1;
        }
    };
    make(ns,si,sf);make(na,ai,af);
    for(int j=0;j<ns;++j)b.receptor[j]={a.receptor[si[j]].key,sf[j]};
    for(int j=0;j<na;++j)b.terminal[j]={a.terminal[ai[j]].key,af[j]};
    for(int k=0;k<288;++k){
        for(int i=0;i<ns;++i)in[i]=dev(mix(seed+i+k*389));
        for(int i=0;i<ns;++i)v[i]=sf[i]*in[si[i]];
        Bill ba=a.act(g,Intact,in,s),bb=b.act(g,Intact,v,t);
        assert(ba.tax(a.n,a.edges)==bb.tax(b.n,b.edges));
        for(int i=0;i<na;++i)assert(b.command[i]==af[i]*a.command[ai[i]]);
        int energy=dev(mix(seed+k+9482))/4;
        a.feedback(g,Intact,in,s,energy); b.feedback(g,Intact,v,t,energy);
        check_structure(a);check_structure(b);
        assert(a.n==b.n && a.edges==b.edges);
        for(int j=0;j<CAP;++j) if(a.cells[j].key){
            assert(std::memcmp(&a.cells[j],&b.cells[j],sizeof(Cell))==0);
            for(int i=0;i<K;++i)assert(s.rate[j][i]>=1 && s.rate[j][i]<=255);
            for(int i=0;i<ns;++i)equal(a.input[j][si[i]],b.input[j][i],sf[i]);
            for(int i=0;i<na;++i)equal(a.output[j][ai[i]],b.output[j][i],af[i]);
            for(int i=0;i<CAP;++i) equal(a.inner[j][i],b.inner[j][i],1);
        }
    }
    // Reset a populated animal with the same external dimensions and measure clearing bitwise.
    a.birth(ns,na,seed);
    Creature virgin{};virgin.birth(ns,na,seed);
    assert(std::memcmp(&a,&virgin,sizeof(a))==0);
}
int main(int argc,char **argv){
    assert(argc==2);
    DNA g{};std::ifstream src(argv[1],std::ios::binary);src.read((char*)&g,16);
    assert(src.good());
    DNA copies=g;
    for(int j=0;j<24;++j)equivariant(g,3+(j*7)%30,1+j%8,mix(90031u+j));
    assert(!std::memcmp(&copies,&g,16));
    Creature c{};Work w{};int in[32]={};
    DNA lively{};std::memset(&lively,0x88,16);
    set(lively,20,7);set(lively,24,-8);set(lively,26,7);set(lively,28,7);
    set(lively,10,7); set(lively,29,7);set(lively,30,7);
    equivariant(lively,27,7,48321);
    int div=0,die=0,cut=0,recurrent=0;
    c.birth(11,3,210708);
    for(int k=0;k<1300;++k){
        if(k==650){set(lively,24,7);set(lively,20,-8);}
        Bill a=c.act(lively,Intact,in,w);
        c.feedback(lively,Intact,in,w,0);
        div+=a.born;die+=a.lost;cut+=a.shed;check_structure(c);
        for(auto &row:c.inner)for(auto &u:row)recurrent+=u.on;
        assert(a.tax(c.n,c.edges)==3*c.n+c.edges+a.born*320+a.wired*20);
    }
    assert(div>=7 && die>0 && cut>0 && recurrent>0);
    set(lively,20,7); set(lively,24,-8);
    for(Cut kind:{Single,Pooled,Fixed}){
        c.birth(11,3,235604);
        for(int k=0;k<512;++k){
            for(int j=0;j<11;++j)in[j]=dev(mix(79391*k+j));
            c.act(lively,kind,in,w);c.feedback(lively,kind,in,w,172);check_structure(c);
            if(kind==Single)assert(c.n==1);
            if(kind==Pooled)for(int i=1;i<c.n;++i)for(int j=0;j<K;++j){
                assert(w.rate[i][j]==w.rate[0][j] && c.cells[i].s[j]==c.cells[0].s[j]);
            }
            if(kind==Fixed)for(int i=0;i<CAP;++i)for(int j=0;j<c.ns;++j)if(c.input[i][j].on)
                for(int e:c.input[i][j].e)assert(e==0);
        }
    }
    nursery::Contestant child{}; child.start(45192194,2,183);
    child.energy=9;child.settle(g,Intact,w,-9,0);
    assert(!child.energy && !child.finish().surplus && child.ledger.starvation);
    int net=10;assert(child.emit(g,Intact,w,79,net)==0);
    child.settle(g,Intact,w,100000,1);assert(!child.energy && child.ledger.steps==0);
    child.start(45192194,2,183); child.site.sense_step(0);
    child.site.xy[0]=1139;child.site.vel[0]=455;child.site.fragile=20;
    child.emit(g,Intact,w,1,net);
    assert(child.ledger.fractures==1 && child.finish().surplus==0);
    child.settle(g,Intact,w,1024000,1); assert(child.energy==0);
    std::printf("zygote, reset, signed equivariance, 24 mounts x 288, DNA=16, growth=%d apoptosis=%d prune=%d internal=%d, cuts, billing, absorbing death OK\n",div,die,cut,recurrent);
}
