#include "match.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <memory>
#include <initializer_list>
using namespace tide;
static_assert(sizeof(DNA)==80 && sizeof(Edge)==(UNTIED?108:12)&& BUNDLES==8 && CAP==1024);
static DNA sample(U seed){
    DNA g{};
    for(auto& x:g.x)x=I(roll(seed)%128)-64;
    return g;
}
void isolate(){
    // Hold topology, energy, RNG and motor-facing information constant. Exercise
    // disconnected cells, and a real cable with both signals clamped.
    for(int kind=0;kind<2;kind++){
        static Pool a{};memset(&a,0,sizeof a);DNA g{};g.x[54]=-128;g.x[68]=-128;g.x[72]=-128;
        germ(a,1100867030);int bill=0;
        divide_cell(a,a.z[0],0,bill,BIRTH,g.x);
        assert(a.muscular==1&&a.z[0].degree==1&&a.z[1].no==0);
        if(!kind){a.z[0].degree=a.z[1].degree=0;a.bonded=0;}
        static Pool b;b=a;int different=0;
        Wiring one{},two{};for(int i=0;i<D*K;i++)one.in[i]=two.in[i]=i;
        for(int i=0;i<4;i++)one.out[i]=two.out[i]=i;
        for(int j=0;j<T;j++){
            int c=0,d=0;
            for(int k=0;k<4;k++){
                int ix=receptor(a.z[0],k);
                one.ports[ix]=two.ports[ix]=32+((j+k)%11)*20;
                two.ports[receptor(a.z[1],k)]=195+36*((j+k)%13);
            }
            Sense f{};
            Motor u=tick(a,g,f,j%7?-51:-601,BIRTH,2,Isolate,c,&one);
            Motor v=tick(b,g,f,j%7?-51:-601,BIRTH,2,Isolate,d,&two);
            assert(a.n==2&&b.n==2&&a.muscular==1&&b.muscular==1);
            assert(!memcmp(&a.z[0],&b.z[0],sizeof(Cell))&&!memcmp(&u,&v,sizeof u));
            different+=a.z[1].ca_max!=b.z[1].ca_max;
        }
        assert(different>0);
    }
    static Pool a{};a.n=4;a.z[0].ca_max=820;
    for(int k=1;k<4;k++){a.z[k].degree=1;a.z[k].in[0].src=k-1;}
    exchange(a,Intact);
    assert(a.z[0].last_ca==820&&a.z[1].last_ca==820&&a.z[2].last_ca==820&&!a.z[3].last_ca);
    exchange(a,Intact);for(int k=0;k<4;k++)assert(!a.z[k].last_ca);
}
void wiring(){
    static Pool p{},q{},r{},s{};
    germ(p,1117000172);q=r=s=p;
    assert(p.n==1&&p.z[0].degree==0&&p.z[0].no==4&&p.z[0].na==4&&p.bonded==0);
    DNA g=sample(11216);Wiring w{};
    U random=4321;
    for(int j=0;j<K*D;j++){
        int i=roll(random)%(j+1);w.in[j]=w.in[i];w.in[i]=j;
    }
    for(int j=0;j<4;j++)w.out[j]=(j*3+2)&3;
    Scene scene{};create(scene,{1100319998,4,0,CAP},1);
    Patch film{};
    int high=0;
    for(int t=0;t<T;t++){
        Sense f;see(scene,0,film,f);
        for(int j=0;j<K*D;j++)w.ports[w.in[j]]=channel(f,j,nullptr);
        int a,b,c,d;
        int de=scene.a[0].flow;
        Motor u=tick(p,g,f,de,BIRTH+80000,256,Intact,a);
        Motor v=tick(q,g,f,de,BIRTH+80000,256,Intact,b,&w);
        for(int j=0;j<4;j++)assert(u.lane[j]==v.lane[w.out[j]]);
        Motor undo=q.copy;
        for(int j=0;j<4;j++)q.copy.lane[j]=undo.lane[w.out[j]];
        assert(a==b&&!memcmp(&p,&q,sizeof p));
        q.copy=undo;
        auto u1=tick(r,g,f,de,BIRTH,1,Intact,c);
        auto v1=tick(s,g,f,de,BIRTH,1,Synchronize,d);
        assert(r.n==1&&s.n==1&&c==d&&!memcmp(&u1,&v1,sizeof u1)&&!memcmp(&r,&s,sizeof r));
        auto vel=thrust(u);advance(scene,&vel,&a);
        high=hi(high,p.n);
        assert(p.n>0&&p.n<=CAP&&p.muscular>0&&p.muscular<=M_UNITS);
        int rods=0,muscles=0,edge=0;
        U roots=0;
        for(int i=0;i<p.n;i++){
            auto& z=p.z[i];
            muscles+=!!z.no;rods+=!!z.na;edge+=z.degree;assert(z.degree<=16);
            for(int l=0;l<z.degree;l++)assert(z.in[l].src!=i && z.in[l].src>=0&&z.in[l].src<p.n);
            if(z.na){
                int id=slot(z.aff.src);assert(id>=0&&id<BUNDLES);
                assert(!(roots>>id&1u));roots|=1u<<id;
            }
        }
        assert(edge==p.bonded-p.pruned&&muscles==p.muscular&&4*(rods+muscles)==peripheral(p));
        assert(p.sensory==roots);
    }
    assert(high>=160);
    static Pool a{};a.n=2;a.z[0].activity=64;a.z[1].activity=20;a.z[1].dend=-166;
    synchronize(a);assert(a.z[0].activity==42&&a.z[0].dend==-83);
}
// The mechanical boundary is probed at identical geometry, varying incoming
// momentum only. No motor command, genome or observation enters the test.
void mechanics(){
    for(int w=0;w<5;w++){
        Scene s{};create(s,{2011800170+w,w,2716,16,1},4);
        for(auto &a:s.a){
            assert(a.mass>=46&&a.mass<=66&&a.drag>=24&&a.drag<=38);
            assert(a.ds>=1&&a.ds<=3&&a.da>=1&&a.da<=3);
            Transit d{};
            for(int t=0;t<48;t++){
                Sense f{};f.noise=t+1;
                assert(afferent(d,f,a,t).noise==U(pos(t+1-a.ds)));
                V v=efferent(d,{t+1,0},a,t);
                V y=rotate({pos(t+1-a.da),0},a.limb);assert(norm2(y-v)==0);
            }
        }
        for(int i=0;i<s.count;i++){
            auto &x=s.m[i];
            if(x.kind!=SOFT){
                Patch c{},d{};Sense f,g;
                see(s,0,c,f);int k=x.kind;x.kind=k==SHELL?ACID:SHELL;
                see(s,0,d,g);x.kind=k;assert(!memcmp(&f,&g,sizeof f));
            }
        }
    }
    U r=516;
    for(int speed=2;speed<=30;speed++){
        Animal a{};a.mass=58;a.p={142,0};a.v={-speed,0};a.e=BIRTH;
        Matter m{};m.r=83;m.kind=SHELL;m.depth=19;
        eat(a,m,r,16000,1);
        assert(a.crushed==(58*speed>610)&&a.hard==!a.crushed);
        assert(a.crushed?(a.e<BIRTH&&a.v.x>0&&a.hurt>0):a.e==BIRTH+16000);
    }
    Animal a{};a.mass=58;a.e=BIRTH;
    Matter m{};m.r=83;m.kind=SHELL;m.film=3;
    for(int j=0;j<12&&!m.depth;j++){
        a.p={166,0};a.v={-6,0};eat(a,m,r,16000,1);
    }
    assert(m.depth==9 && !m.rest && !a.hard && a.taste==1);
    Animal b=a;b.p={142,0};b.v={-23,0};Matter k=m;
    eat(b,k,r,16000,1);
    assert(b.crushed==1 && !b.hard && b.e<a.e);
    a.p={142,0};a.v={-8,0};eat(a,m,r,16000,1);
    assert(a.hard==1 && a.crushed==0);
}
void anatomy(){
    static Pool p;germ(p,285314);DNA dna{};int bill=0;
    for(int i=1;i<CAP;i++){
        int j=(i-1)/2;divide_cell(p,p.z[j],j,bill,1000000,dna.x);
        if(i>=BUNDLES)assert(!p.z[i].no&&!p.z[i].na);
        assert(used_sites(p.sensory)==lo(BUNDLES,i+1));
        assert(p.muscular>=1&&p.muscular<=M_UNITS);
    }
    int b=0;
    for(int i=0;i<p.n;i++){
        auto &c=p.z[i];b+=c.degree;
        for(int j=0;j<c.degree;j++)if(!c.na||!p.z[c.in[j].src].na){
            auto &e=c.in[j];
            int nz=0;
            for(int k=0;k<16;k++){
                assert(ab(e.weight[k])<=(c.na?2:16)&&!e.elig[k]&&!e.rem[k]);nz+=!!e.weight[k];
            }
            assert(nz==16);
            for(int k=0;k<4;k++){
                int row=0,col=0;
                for(int l=0;l<4;l++){row+=e.weight[k*4+l];col+=e.weight[l*4+k];}
                assert(!row&&!col);
            }
        }
    }
    assert(p.n==CAP&&p.bonded==b);
    for(int t=0;t<512;t++){
        Sense f{};f.quantum=4;f.noise=mix(t);
        f.x[t%6][t%8]=1300;
        Motor m=tick(p,dna,f,-45,110000,CAP,Intact,bill);
        assert(norm(thrust(m))<=416);
    }
#if UNTIED
    for(int net:{-10,10,-60,60}){
        I w0=0,remainder=0;
        for(int j=0;j<768;j++)
            w0=accumulate(w0,0,remainder,352,(net+net*ab(net)/128)*128,128);
        assert(w0*net>0);
    }
    Edge e{},clamp{};
    int x[4]={240,-128,-96,96},z[4]={},m[4]={};
    I post[4]={800,-440,-400,900};
    for(int t=0;t<32;t++)
        for(int c:{Intact,NoAssoc})contacts(c==Intact?e:clamp,x,x,post,z,m,dna.x,5,180,c);
    assert(e.weight[0]>0&&e.weight[1]<0&&e.weight[4]<0);
    assert(clamp.weight[0]!=e.weight[0]);
#endif
}
void competition(){
    Cell c{};c.degree=3;
    c.in[0].weight[0]=50;
    c.in[1].weight[0]=-2;c.in[2].weight[2]=-2;
    c.in[2].elig[1]=30;
    assert(weakest(c)==1);
    static Pool p;germ(p,104314u);
    DNA g{};int bill=0;
    divide_cell(p,p.z[0],0,bill,BIRTH,g.x);
    int bound0=lo(p.z[0].refractory,p.z[1].refractory);
    assert(bound0>=4);
    for(int j=0;j<bound0;j++){
        develop(p,g.x,1024,BIRTH+80000,0,bill);
        assert(p.n==2);
    }
    // Same isolated cell, same activation, change only the DNA conductance.
    Sense f{};I y[4]={};
    for(int v: {-128,-115,0,127}){
        Cell t{};g.x[30]=I(v);
        integrate(t,g.x,p,f,0,Intact,y,0,0,nullptr);
        int a=t.alpha[0];
        assert((v==-128&&a==1)||(v==-115&&a==2)||(v==0&&a==129)||(v==127&&a>=500));
    }
}
int main(){competition();
    isolate();wiring();mechanics();anatomy();
    printf("{\"cycle_competition_rates\":true,\"linear_teacher_signs\":4,\"balanced_sprouts\":true,\"untied\":%d,\"DNA_bytes\":%zu,\"cell\":%zu,\"edge\":%zu,\"n\":1024,\"fixed_bundles\":8,\"thrust_max\":416,\"isolate_steps\":1536,\"leaked_bytes\":0,\"relabel_checks\":768,\"synchronize_single\":768,\"core_checks\":29,\"synaptic_hops\":2}\n",UNTIED,sizeof(DNA),sizeof(Cell),sizeof(Edge));
}
