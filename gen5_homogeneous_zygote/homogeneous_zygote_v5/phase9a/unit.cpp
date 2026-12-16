#include "match.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <initializer_list>
using namespace tide;
static_assert(sizeof(DNA)==96 && sizeof(Edge)==28 && BUNDLES==160 && CAP==256);
static DNA sample(U seed){
    DNA g{};
    for(auto& x:g.x)x=I(roll(seed)%128)-64;
    return g;
}
void isolate(){
    // Hold topology, energy, RNG and motor-facing information constant. Exercise
    // disconnected cells, and a real cable with both signals clamped.
    for(int kind=0;kind<2;kind++){
        Pool a{};DNA g{};g.x[54]=-128;g.x[68]=-128;g.x[72]=-128;
        germ(a,1200867030);int bill=0;
        divide_cell(a,a.z[0],0,bill,BIRTH,g.x);
        assert(a.muscular==1&&a.z[0].degree==1&&a.z[1].no==0);
        if(!kind){a.z[0].degree=a.z[1].degree=0;a.bonded=0;}
        Pool b=a;int different=0;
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
            assert(c==d);
            auto cmd0=contract(a,g,f,u,j%7?-51:-601,Isolate);
            auto cmd1=contract(b,g,f,v,j%7?-51:-601,Isolate);
            assert(!memcmp(&a.root,&b.root,sizeof(Junction))&&!memcmp(&cmd0,&cmd1,sizeof(V)));
            assert(!memcmp(&a.z[0],&b.z[0],sizeof(Cell))&&!memcmp(&u,&v,sizeof u));
            different+=a.z[1].ca_max!=b.z[1].ca_max;
        }
        assert(different>0);
    }
    Pool a{};a.n=4;a.z[0].ca_max=820;
    for(int k=1;k<4;k++){a.z[k].degree=1;a.z[k].in[0].src=k-1;}
    exchange(a,Intact);
    assert(a.z[0].last_ca==820&&a.z[1].last_ca==820&&a.z[2].last_ca==820&&!a.z[3].last_ca);
    exchange(a,Intact);for(int k=0;k<4;k++)assert(!a.z[k].last_ca);
}
void wiring(){
    Pool p{},q{},r{},s{};
    germ(p,1200000172);q=r=s=p;
    assert(p.n==1&&p.z[0].degree==0&&p.z[0].no==4&&p.z[0].na==4&&p.bonded==0);
    DNA g=sample(11216);Wiring w{};
    U random=4321;
    for(int j=0;j<K*D;j++){
        int i=roll(random)%(j+1);w.in[j]=w.in[i];w.in[i]=j;
    }
    for(int j=0;j<4;j++)w.out[j]=(j*3+2)&3;
    Scene scene{};create(scene,{1200319998,4,0,CAP},1);
    Patch film{};
    int high=0;
    for(int t=0;t<T;t++){
        Sense f;see(scene,0,film,f);
        for(int j=0;j<K*D;j++)w.ports[w.in[j]]=channel(f,j,nullptr);
        int a,b,c,d;
        int de=scene.a[0].flow;
        Motor u=tick(p,g,f,de,BIRTH+1100000,256,Intact,a);
        Motor v=tick(q,g,f,de,BIRTH+1100000,256,Intact,b,&w);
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
        uint64_t roots[3]={};
        for(int i=0;i<p.n;i++){
            auto& z=p.z[i];
            muscles+=!!z.no;rods+=!!z.na;edge+=z.degree;assert(z.degree<=16);
            for(int l=0;l<z.degree;l++)assert(z.in[l].src!=i && z.in[l].src>=0&&z.in[l].src<p.n);
            if(z.na){
                int id=z.aff.src;assert(id>=0&&id<BUNDLES);
                assert(!(roots[id/64]>>(id%64)&1u));roots[id/64]|=uint64_t(1)<<(id%64);
            }
        }
        assert(edge==p.bonded-p.pruned&&muscles==p.muscular&&4*(rods+muscles)==peripheral(p));
        assert(!memcmp(p.sensory,roots,sizeof roots));
    }
    assert(high>=160);
    Pool a{};a.n=2;a.z[0].activity=64;a.z[1].activity=20;a.z[1].dend=-166;
    synchronize(a);assert(a.z[0].activity==42&&a.z[0].dend==-83);
}
void physics(){
    for(int mode=0;mode<=4;mode++){
        Scene s{};create(s,{1200340000+mode,mode,0,0},4);
        int bandmask=0;
        for(int j=0;j<6;j++)bandmask|=1<<s.tint[j];
        assert(bandmask==63);
        assert(s.bands==(mode<2?1:mode==2?3:6));
        int hard=0,harm=0,soft=0;
        for(int k=0;k<s.count;k++){
            auto& m=s.m[k];
            if(m.kind==SOFT)soft++;
            else if(m.kind==SHELL)hard++;else harm++;
            if(!m.rest)assert(m.lum>=64&&m.lum<=256);
        }
        if(!mode)assert(soft==3&&hard+harm==0);
        if(mode>=2)assert(hard*2==harm);
        for(int x=0;x<=BOX;x+=83){
            auto a=current(s,{x,1000}),b=current(s,{137,x});
            assert(a.x==current(s,{x+1,1000}).x && b.y==current(s,{137,x-1}).y);
        }
        // Replacing a surface by another of the same spectrum cannot expose
        // mechanical identity. Reindexing all bands relabels clean radiance exactly.
        Patch m{},n{},k{};Sense x,y,z;
        see(s,0,m,x);
        for(int q=0;q<s.count;q++)if(s.m[q].kind)s.m[q].kind=s.m[q].kind==SHELL?ACID:SHELL;
        see(s,0,n,y);assert(!memcmp(&x,&y,sizeof x));
        for(auto& band:s.tint)band=(band+1)%6;
        see(s,0,k,z);
        for(int j=0;j<6;j++)for(int h=0;h<8;h++)assert(x.x[j][h]==z.x[(j+1)%6][h]);
    }
    for(int speed=0;speed<=56;speed++)for(int line=0;line<6;line++){
        Animal a{};a.p={1680,1600};a.e=BIRTH;a.v={speed,0};U seed=90;
        int kind=line%3?ACID:SHELL;
        Matter m{{1884,1600},119,kind,0,0,0,3,102,line};
        eat(a,m,{400,0},seed,12000);
        assert(!m.wear&& !m.rest&&m.coat==24&&m.film==2&&!a.acid&&!a.hard);
        assert(a.e==BIRTH-a.hurt+(kind==SHELL?380:-550));
    }
    for(int j=0;j<16;j++){
        Spec k={1200330300+j,j%5,j,256};DNA d[4];Ledger l[4];
        for(int u=0;u<4;u++)d[u]=sample(j*4+u);
        scalar_match(d,k,l);
        for(auto a:l)assert(a.cells==a.births-a.lost+1&&a.surplus==pos(a.remaining-BIRTH));
    }
}
// Passive covariance changes coordinates (including private noise). It is distinct
// from regrowing randomly crossed cables with the contact state held fixed.
void signed_gauges(){
    for(int r=0;r<24;r++){
        U rng=1200304010u+r;
        int n=1+r%6,m=n+(int(roll(rng)%19));
        DNA dna=sample(rng);
        int a[INPUTS],b[OUTPUTS],si[INPUTS],so[OUTPUTS];
        auto permutation=[&](int *index,int *sign,int k){
            for(int i=0;i<k;i++){
                int j=roll(rng)%(i+1);if(i!=j)index[i]=index[j];index[j]=i;
                sign[i]=(roll(rng)&1)?1:-1;
            }
        };
        permutation(a,si,m);permutation(b,so,n);
        Junction p{},q{};innervate(p,roll(rng));
        for(int j=0;j<n;j++){
            q.noise[b[j]]=p.noise[j]^U(so[j]<0);
            for(int i=0;i<m;i++)q.contact[a[i]][b[j]].efficacy=p.contact[i][j].efficacy*si[i]*so[j];
        }
        for(int k=0;k<256;k++){
            int x[INPUTS],z[INPUTS],f[INPUTS],v[INPUTS],u[OUTPUTS],w[OUTPUTS];
            for(int i=0;i<m;i++){
                x[i]=int(roll(rng)%2049)-1024;z[a[i]]=x[i]*si[i];
                f[i]=int(roll(rng)%2049)-1024;v[a[i]]=f[i]*si[i];
            }
            int f0=int(roll(rng)%4001)-2000;
            route(p,dna.x,m,n,x,f,f0,true,u);
            route(q,dna.x,m,n,z,v,f0,true,w);
            for(int j=0;j<n;j++){
                assert(w[b[j]]==so[j]*u[j]);
                for(int i=0;i<m;i++){
                    const auto &s=p.contact[i][j],&t=q.contact[a[i]][b[j]];
                    assert(s.efficacy*si[i]*so[j]==t.efficacy&&s.eligibility*si[i]*so[j]==t.eligibility);
                    for(int l=0;l<TAPS;l++)assert(t.lag[l]==s.lag[l]*si[i]*so[j]);
                }
            }
        }
        // Each output can be driven independently through one signed contact,
        // even with a single recruited terminal and six actuators.
        for(int axis=0;axis<n;axis++){
            Junction j0{},j1{};
            for(int j=0;j<n;j++)j0.contact[j][j].efficacy=1024;
            j1=j0;
            int z[INPUTS]{},x[INPUTS]{},a0[OUTPUTS],a1[OUTPUTS];
            z[axis]=768;
            route(j0,dna.x,m,n,x,x,0,false,a0);
            route(j1,dna.x,m,n,z,x,0,false,a1);
            for(int j=0;j<n;j++)assert(a1[j]-a0[j]==(768*1024/(1536+dna.x[94]))*(j==axis));
        }
    }
}
void delayed(){
    for(int d=1;d<=3;d++)for(int e=1;e<=3;e++)for(int q=0;q<8;q++){
        Cable c{};c.eye=q;c.hand=7-q;c.ds=d;c.da=e;
        for(int tick=0;tick<16;tick++){
            Sense f{};int v=tick+1;
            f.load={v,-3*v};f.spindle={v,5*v};f.noise=U(v);
            f.x[0][0]=v;
            convey(c,f);
            const Sense& t=readout(c);int a=pos(v-d),b=pos(v-e);
            assert(t.noise==U(a)&&norm2(t.load-transform({a,-3*a},q))==0);
            assert(norm2(t.spindle-transform({a,5*a},q))==0);
            V out=transmit(c,{v*7,v});
            assert(norm2(out-transform({7*b,b},7-q))==0);
        }
    }
}
// Counterfactual release on precisely the same opened material. No chemical
// warning of a brittle core. The constitutive law sees the mechanical load.
void brittle(){
    U seed=120040u;
    Animal a{};a.e=BIRTH;
    Matter m{{204,0},119,SHELL,0,0,0,3,111,0,0,NECTAR};
    for(int j=0;j<20&&!a.attempts;j++){
        a.v={5,0};a.p={0,0};
        eat(a,m,{345,0},seed,HARD);
        assert(!a.sour&&!a.broken&&!a.hard&&a.e>BIRTH);
    }
    assert(a.attempts==1&&a.paid>0);
    auto b=a;auto k=m;
    eat(a,m,{0,0},seed,HARD);
    assert(a.hard==1&&a.broken==0&&a.paid==HARD+380);
    for(int i=0;i<10&&!b.broken;i++){
        b.p={0,0};b.v={5,0};eat(b,k,{345,0},seed,HARD);
    }
    assert(b.broken==1&&b.hard==0&&b.v.x<0&&b.hurt>a.hurt&&b.paid<a.paid);
}

int main(){
    signed_gauges();delayed();brittle();
    isolate();wiring();physics();
    printf("{\"signed_gauges\":24,\"full_rank_max_outputs\":6,\"delay_pairs\":9,\"brittle_twins\":true,\"isolate_steps\":1536,\"leaked_bytes\":0,\"exchange_hops\":2,\"wire_steps\":768,\"sync_steps\":768,\"spectral_equivariance\":true,\"flux\":[");
    for(int i=0;i<5;i++){
        int n=1<<i;double a=0,b=0;
        constexpr int samples=65536;
        for(int j=0;j<samples;j++){
            double v=0;for(int k=0;k<n;k++)v+=sample_flux(320,mix(U(j))+U(k)*0x9e3779b9u,6);
            v/=n;a+=v;b+=v*v;
        }
        a/=samples;b=b/samples-a*a;
        assert(fabs(a-320)<2.5&&fabs(b*n/(320.*64)-1.)<.025);
        printf("%s{\"fibres\":%d,\"mean\":%.6f,\"variance\":%.6f,\"snr\":%.6f}",i?",":"",n,a,b,a/sqrt(b));
    }
    printf("],\"cell_bytes\":%zu,\"pool_bytes\":%zu,\"dna_bytes\":%zu}\n",sizeof(Cell),sizeof(Pool),sizeof(DNA));
}
