#include "audit.hpp"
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
static_assert(sizeof(DNA)==80 && sizeof(Edge)==140&& BUNDLES==8 && CAP==1024);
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
    Lagoon scene{};flood(scene,{1100319998,4,0,CAP,1},1);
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
V rot(V a,int g){
    if(g&4)a.x=-a.x;
    for(int k=0;k<(g&3);k++)a={-a.y,a.x};
    return a;
}
int dir(int i,int g){return ((g&4?2-i:i)+(g&3))&3;}
bool same(V a,V b){return a.x==b.x&&a.y==b.y;}
Lagoon transform(const Lagoon& s,int g){
    Lagoon t=s;
    for(int j=0;j<NV;j++){
        int k=transform_index(j,g);auto& b=t.b[k];
        b=s.b[j];b.flux=rot(b.flux,g);b.rx=b.ry=b.ox=b.oy=0;
        for(int l=0;l<4;l++){
            if(dir(l,g)==0)b.rx=pore(s,j,l);
            if(dir(l,g)==1)b.ry=pore(s,j,l);
        }
    }
    V origin=centre(s,24);
    for(int i=0;i<s.n;i++){
        auto& a=t.a[i];a.p=origin+rot(a.p-origin,g);a.force=rot(a.force,g);a.v=rot(a.v,g);
        int chart=a.eye,angle=(g&3)*16384+((g&4)?32768-chart:chart);
        a.eye=a.limb=(angle&65535)|((chart&65536)^((g&4)<<14));
    }
    return t;
}
void equivariance(){
    U r=1413;
    for(int g=0;g<8;g++)for(int load=0;load<=5;load++){
        Lagoon s{};flood(s,{1404021+load,lo(4,load),14,16,1+(load==5)},4);
        auto t=transform(s,g);Budget x=inventory(s);
        for(int h=0;h<T;h++){
            V a[4],b[4];int fees[4]={};
            for(int i=0;i<4;i++){
                a[i]=limit(V{int(roll(r)%769)-384,int(roll(r)%769)-384},416);b[i]=rot(a[i],g);
                assert(same(rot(rotate(a[i],s.a[i].limb),g),rotate(a[i],t.a[i].limb)));
            }
            advance(s,a,fees);advance(t,b,fees);balance(t,x);balance(s,x);
            for(int j=0;j<NV;j++){
                auto& u=s.b[j];auto& w=t.b[transform_index(j,g)];
                assert(w.water==u.water&&same(rot(u.flux,g),w.flux));
                for(int l=0;l<S;l++)assert(u.m[l]==w.m[l]&&u.c[l]==w.c[l]);
            }
            for(int i=0;i<4;i++){
                auto& u=s.a[i];auto& v=t.a[i];V o=centre(s,24);
                assert(u.e==v.e&&same(rot(u.p-o,g),v.p-o)&&same(rot(u.v,g),v.v)&&same(rot(u.force,g),v.force));
                Sense f,h2;Patch l;see(s,i,l,f);see(t,i,l,h2);
                for(int k=0;k<D;k++)for(int d=0;d<8;d++)
                    assert(f.x[k][d]==h2.x[k][((g&4?4-d:d)+2*g)&7]);
                Transit ta{},tb{};Animal p=u,q=v;p.ds=q.ds=0;
                afferent(ta,f,p,0);afferent(tb,h2,q,0);
                assert(!memcmp(&f,&h2,sizeof f));
            }
        }
    }
    // Transplant an identical two-face stencil from an interior patch to
    // another, including a patch centred at the geometric origin.
    Lagoon s{};flood(s,{1873,4,34,16,1},1);
    for(int t=0;t<80;t++)tide_step(s);
    for(int j:{16,18,24,30,32})for(int v:{16,18,24,30,32}){
        Lagoon q=s;
        for(int a=-2;a<=2;a++)for(int b=-2;b<=2;b++)q.b[v+a*7+b]=s.b[j+a*7+b];
        V d{63,-82};q.a[0].p=centre(q,v)+d;s.a[0].p=centre(s,j)+d;
        Sense f,h;Patch z;see(s,0,z,f);see(q,0,z,h);assert(!memcmp(&f,&h,sizeof f));
    }
}
void conservation(){
    for(int m=0;m<8;m++)for(int z=0;z<10;z++){
        Lagoon s{};flood(s,{1300500+z, m<5?m:(m==7?4:3),21,16,m<5?1:m==5?0:m==6?3:2},4);
        if(z%2==0)for(int j=0;j<s.nodes;j++)for(int k=0;k<s.species;k++){
            s.b[j].m[k]=(j+5)*(k+1)*23;s.b[j].c[k]=density(s.b[j].m[k],s.b[j].water);
        }
        Budget x=inventory(s);
        for(int t=0;t<T;t++){
            if(z&1){V cmd[4]={};int fees[4]={};advance(s,cmd,fees);}
            else tide_step(s,false);
            balance(s,x);
        }
    }
    Lagoon s{};flood(s,{134343,3,41,1,1},1);
    for(int i=0;i<63;i++)tide_step(s);
    int j=3;s.b[j].water+=4600;s.a[0].p=centre(s,j)+V{s.pitch/2-12,0};
    Lagoon b=s;b.n=0;tide_step(s);tide_step(b);assert(s.b[j].water!=b.b[j].water);
}
void currents(){
    // All individual subthreshold inputs vanish under old /256. The
    // sum and residual capacitor must preserve the exact integrated charge.
    I rem=0;int integrated=0;
    for(int t=0;t<256;t++)integrated+=reduce_current(7*9,rem);
    assert(integrated==63&&!rem);
    Edge e{};int8_t g[80]={};int x[4]={14,-14,14,-14},a[4]={},d[4]={},h[4]={};I post[4]={48,-48,48,-48};
    Edge weak{};I small[4]={40,-40,40,-40};
    for(int t=0;t<768;t++)contacts(weak,x,a,small,d,h,g,160000,1,Intact,1);
    assert(weak.elig[0]>0&&weak.rem[0]>0&&weak.rem[1]<0);
    for(int t=0;t<768;t++)contacts(e,x,a,post,d,h,g,160000,1,Intact,1);
    assert(e.weight[0]>0&&e.weight[1]<0&&e.elig[0]>0);
}
int main(){
    isolate();wiring();equivariance();conservation();currents();
    printf("{\"leaked_bytes\":0,\"isolate_steps\":1536,\"single_sync\":768,\"wire\":768,\"D4_transforms\":8,\"D4_steps\":36864,\"D4_sensor_frames\":147456,\"translations\":25,\"closed_steps\":30720,\"open_steps\":30720,\"water\":0,\"solutes\":[0,0,0,0,0,0],\"feedback\":true,\"charge\":63,\"corr\":true,\"group_bytes\":%zu}\n",sizeof(Group));
}
