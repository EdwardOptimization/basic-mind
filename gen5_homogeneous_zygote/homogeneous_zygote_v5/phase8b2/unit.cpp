#include "match.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
using namespace tide;
int main(){
    DNA g{};U r=23;
    for(auto &x:g.x)x=int(roll(r)%256)-128;
    Pool p{};germ(p,17);
    assert(p.n==1 && !p.z[0].degree && !p.z[0].dend && !p.bonded);
    g.x[48]=127;g.x[54]=-120;g.x[69]=90;
    Sense f{},q{};
    for(auto& v:f.x)for(auto &a:v)a=int(roll(r)%3001)-1500;
    for(int j=0;j<D;j++)for(int i=0;i<K;i++)q.x[(j*5+3)%D][(i*3+1)%K]=f.x[j][i];
    Pool b=p;
    for(int step=0;step<2048;step++){
        int a1=0,b1=0;
        auto va=tick(p,g,f,50,5000,CAP,Intact,a1);
        auto vb=tick(b,g,q,50,5000,CAP,Intact,b1);
        assert(p.n==b.n && a1==b1 && p.bonded==b.bonded);
        for(int k=0;k<K;k++)assert(va.lane[k]==vb.lane[(k*3+1)%K]);
        int links=0;for(int i=0;i<p.n;i++){
            const auto& c=p.z[i];links+=c.degree;
            for(int j=0;j<c.degree;j++){
                assert(c.src[j]!=i && c.src[j]>=0 && c.src[j]<p.n);
                for(int k=0;k<j;k++)assert(c.src[k]!=c.src[j]);
            }
            for(auto x:c.alpha)assert(x>=2&&x<=254);
        }
        assert(links==p.bonded-p.pruned);
    }
    assert(p.divisions && p.bonded);
    germ(p,77);assert(p.n==1&&p.z[0].degree==0);
    for(int i=0;i<200;i++){int bill;tick(p,g,f,0,340,32,0,bill);assert(p.n==1);}
    Scene s{};create(s,{765432,2,0,0},4);
    s.nr=1;s.obs[0]={{1000,1000},300};
    assert(shadow(s,{300,1000},{1400,0},1960000));
    assert(!shadow(s,{300,1400},{1400,0},1960000));
    Animal a{};a.e=BIRTH; a.v={-100,0};
    contact(a,{1024,0},1,64,0);assert(a.v.x==25&&a.hurt==2*sq(51));
    a.e=0;Matter m={{0,0},100,SHELL,0,0};
    a.e=BIRTH;a.p={185,0};a.v={-32,0};
    for(int j=0;j<18 && !m.rest;j++){a.p={185,0};eat(a,m,{-600,0},r);}
    assert(a.e==BIRTH+HARD&&a.hard==1&&m.rest>0);eat(a,m,{-600,0},r);assert(a.hard==1);
    for(int seed=600000;seed<600160;seed++){
        DNA dna[4]; Ledger results[4];
        for(auto &d:dna)for(auto &x:d.x)x=int(roll(r)%256)-128;
        scalar_match(dna,{seed,seed%4,seed*3,seed%2},results);
        for(auto &h:results){
            assert(h.cells==1+h.births-h.lost && h.surplus==pos(h.remaining-BIRTH));
            assert(h.rent>=11*h.steps&&h.steps<=T);
            assert(h.steps==T||h.remaining==0);
        }
    }
    printf("admissible range, structural, socket, contact, occlusion and accounting checks passed. pool=%zu cell=%zu edge=%zu genome=%zu\n",sizeof(Pool),sizeof(Cell),sizeof(Edge),sizeof(DNA));
}
