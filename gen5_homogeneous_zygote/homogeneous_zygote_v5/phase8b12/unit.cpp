#include "match.hpp"
#include <cassert>
#include <initializer_list>
#include <cstdio>
#include <cstring>
using namespace tide;
// This construction lives only in this translation unit. No inheritance path.
DNA example(){
 DNA d{};auto g=d.x;
 g[0]=-22;g[1]=21;g[2]=11;g[3]=-33;g[4]=16;g[6]=127;g[7]=-28;g[8]=72;g[9]=-6;g[10]=-10;g[11]=-19;g[12]=17;g[13]=-4;g[14]=27;g[16]=-3;g[17]=22;g[18]=-10;g[19]=13;g[20]=2;g[21]=22;g[22]=-7;g[23]=5;g[24]=24;g[26]=-101;g[27]=-6;g[30]=127;g[34]=34;g[35]=-4;g[37]=7;g[38]=126;g[39]=11;g[40]=6;g[42]=-4;g[43]=3;g[44]=18;g[45]=10;g[46]=-18;g[48]=127;g[49]=100;g[50]=-11;g[51]=-6;g[52]=-15;g[53]=36;g[54]=-21;g[58]=17;g[59]=-3;g[60]=-17;g[61]=10;g[62]=-122;g[63]=-128;g[65]=-4;g[66]=100;g[67]=-127;g[69]=-40;g[70]=18;g[73]=10;g[74]=-14;g[75]=-21;g[77]=127;g[78]=-21;g[79]=57;
 return d;
}
Pool grown(U seed){
    Pool p{};germ(p,seed);assert(p.n==1&&p.z[0].degree==0&&p.z[0].no==4);
    for(int t=0;t<160;t++){int b;tick(p,example(),{},-51,BIRTH,32,0,b);}
    assert(p.n>=6&&p.muscular==1&&peripheral(p)==4*p.n+4);
    for(int i=1;i<p.n;i++)assert(!p.z[i].no);
    return p;
}
int response(Pool p,int k,int type){
    Scene s{};s.n=s.count=1;s.a[0].p={3100,3100};s.a[0].e=BIRTH;
    s.tint[1]=k;s.tint[0]=(k+1)%3;
    s.m[0]={{2860,3100},119,type,0,0,0,3,type==SHELL?64:160};
    Patch b{};Sense x{};int bill;V u{};
    for(int t=0;t<6;t++){
        see(s,0,b,x);u=thrust(tick(p,example(),x,-51,BIRTH,CAP,0,bill));
    }
    return u.x;
}
void membrane(){
    U k=91;
    for(int v=0;v<=56;v++)for(int kind : {int(SHELL),int(ACID)}){
        Animal a{};a.p={1680,1600};a.e=BIRTH;a.v={v,0};
        Matter m{{1884,1600},119,kind,0,0,0,3};
        eat(a,m,{500,0},k);
        assert(!m.wear&&!m.rest&&m.film==2&&m.coat==16);
        assert(!a.acid&&!a.hard&&a.e==BIRTH-a.hurt+(kind==SHELL?380:-550));
    }
    Scene s{};s.n=s.count=1;s.a[0].e=BIRTH;s.a[0].p={1500,1500};
    s.m[0]={{1705,1500},119,ACID,0,0,0,3};
    V push{470,0};int tax=0;
    advance(s,&push,&tax);assert(s.a[0].sour&&!s.a[0].acid);
    for(int i=0;i<4&&!s.a[0].acid;i++)advance(s,&push,&tax);
    assert(s.a[0].acid==1&&s.a[0].e>0);
    for(int mode=0;mode<4;mode++){
        Scene w{};create(w,{1000612000+mode,mode,0,0},1);
        int micro=0;
        for(int j=0;j<w.count;j++)if(w.m[j].kind==SOFT){
            auto& f=w.m[j];Animal a{};a.p=f.p;a.e=BIRTH;eat(a,f,{},k);
            assert(a.e==BIRTH+UNIT&&f.rest==T+1);micro++;
        }
        assert(micro==(mode==0?3:9));
    }
    for(int q=-128;q<=127;q++){
        int weak=pos(48-pos(q)/3),strong=pos(132-pos(q)/3);
        assert(strong*strong>7*weak*weak);
        Edge e{};e.w=e.mu=4096;int x[4]={},dr[4]={},mod=0;DNA w{};
        w.x[20]=q;send(e,w.x,x,0,0,0,0,0,dr,mod);
        assert(e.rw==-16&&e.rm==-16&&!e.trace);
    }
}
void isolation(){
  for(int wired=0;wired<2;wired++){
    DNA d=example();
    Pool base{};germ(base,92);int cost=0;
    divide_cell(base,base.z[0],0,cost,BIRTH,d.x);
    if(!wired){base.z[0].degree=base.z[1].degree=0;base.bonded=0;}
    assert(!wired||base.bonded);
    assert(base.z[0].no&&base.z[1].na&&!base.z[1].no);
    Pool left=base,right=base;
    bool changed=false;
    for(int t=0;t<768;t++){
        Sense f{},other{};
        for(int j=0;j<4;j++){
          int a=receptor(base.z[0],j),b=receptor(base.z[1],j);
          f.x[a/K][a%K]=other.x[a/K][a%K]=15+j*10;
          other.x[b/K][b%K]=220+j*68;
        }
        int l,r;int de=t%7?-51:-601;
        Motor u=tick(left,d,f,de,BIRTH,2,Isolate,l);
        Motor v=tick(right,d,other,de,BIRTH,2,Isolate,r);
        assert(left.n==2&&right.n==2);
        assert(!memcmp(&left.z[0],&right.z[0],sizeof(Cell))&&!memcmp(&u,&v,sizeof(Motor)));
        changed|=left.z[1].ca_max!=right.z[1].ca_max;
    }
    assert(changed);
  }
  Pool p{};p.n=4;p.z[0].degree=2;p.z[0].in[0].src=1;p.z[0].in[1].src=2;
  p.z[1].ca_max=119;p.z[3].ca_max=782;
  exchange(p,Intact);
  assert(p.z[0].last_ca==119&&p.z[1].last_ca==119&&p.z[2].last_ca==119&&p.z[3].last_ca==782);
}
struct Score{int R,peak,cells,hard,early,late,alive,early_n,avoid;};
Score life(const DNA& d,int j,int cut,int mode){
 Scene s{};create(s,{1000610000+j,mode,0,0},1);Pool p{};germ(p,mix(471+j));Patch b{};
 auto& a=s.a[0];int peak=1,cells=0,ma=0,mid=0,early=0;
 for(int t=0;t<T;t++)if(a.e){
    Sense x{};see(s,0,b,x);int bill;cells+=p.n;
    if(t==35)early=p.n;
    V u=thrust(tick(p,d,x,a.flow,a.e,cut==Single?1:CAP,cut,bill));
    peak=hi(peak,p.n);advance(s,&u,&bill);
    if(t==383){mid=a.hard-a.acid;ma=a.acid;}
 }
 return {pos(a.e-BIRTH),peak,cells,a.hard,mid,a.hard-a.acid-mid,a.e>0,early,(a.e>0)*(2*ma-a.acid)};
}
int main(){
 membrane();isolation();
 DNA d=example();int h=0,r[5]={},peak=1,lives=0,saved=0,mask=0,bare=0,rich=0,delta=0,mid=0,early=0;
 for(int j=0;j<64;j++){
    Scene w{};create(w,{1000610000+j,2,0,0},1);
    mask|=1<<(2*w.tint[0]+((w.tint[1]+3-w.tint[0])%3-1));
    for(int cut=0;cut<=4;cut++){
        if(cut==3)continue;
        auto a=life(d,j,cut,2);
        if(!cut){
            peak=hi(peak,a.peak);h+=a.hard;lives+=a.alive;early+=a.early_n;
            saved+=a.avoid;mid+=(a.late-a.early)*a.alive;
            rich+=life(d,j+1000,0,3).cells;
            bare+=life(d,j+1000,0,0).cells;
        }
        r[cut]+=a.R;
    }
 }
 double diff=double(rich-bare)/(64*T);
 printf("{\"main\":%.6f,\"single\":%.6f,\"isolate\":%.6f,\"fixed\":%.6f,\"peak_N\":%d,\"hard\":%d,\"full_lives\":%d,\"maps\":%d,",
        r[0]/64.,r[1]/64.,r[2]/64.,r[4]/64.,peak,h,lives,mask);
 printf("\"high_minus_sparse_768\":%.6f,\"high_N\":%.6f,\"barren_N\":%.6f,\"early_N\":%.6f,\"net_late_minus_early\":%.6f,\"isolation\":1536,",diff,rich/(64.*T),bare/(64.*T),early/64.,mid*12000./(384*64));fflush(stdout);
 printf("\"toxic_avoidance\":%.9f,",saved/(384.*64));fflush(stdout);
 assert(mask==63&&h&&r[0]>64*10000&&hi(r[4],hi(r[1],r[2]))<64*500);
 int least=1024;
 for(int j=0;j<36;j++){
    int k=j%3;Pool p=grown(391+j);
    int old=response(p,k,ACID);
    Scene s{};s.n=s.count=1;s.tint[1]=k;
    Animal&a=s.a[0];a.p={3100,3100};a.e=BIRTH;
    s.m[0]={{3305,3100},119,ACID,0,0,0,3,160};
    Patch film{};Sense f{};see(s,0,film,f);int bill;
    for(int i=0;i<K;i++)assert(f.x[k][i]>f.x[(k+1)%3][i]&&f.x[(k+1)%3][i]>0);
    V u=thrust(tick(p,d,f,-51,BIRTH,CAP,0,bill));advance(s,&u,&bill);
    assert(a.sour==1&&a.acid==0&&a.e);
    see(s,0,film,f);V retreat=thrust(tick(p,d,f,a.flow,a.e,CAP,0,bill));
    int acid=response(p,k,ACID),sweet=response(p,k,SHELL);
    least=lo(least,-retreat.x);least=lo(least,lo(-old,lo(acid,-sweet)));
    if(least<=0)fprintf(stderr,"j %d %d %d %d retreat %d\n",j,old,acid,sweet,retreat.x);
    assert(least>0);
 }
 Pool left{},right{};germ(left,15);right=left;U seed=42;
 Wiring w{};for(int k=0;k<D*K;k++)w.in[k]=(k*13+7)%(D*K);
 for(int k=0;k<M;k++)w.out[k]=(k*3+2)%M;
 Pool a=grown(8),b=a;
 for(int t=0;t<T;t++){
    Sense f{},f2{};int q,j;
    for(int i=0;i<D*K;i++){
        int z=w.in[i];f2.x[z/K][z%K]=f.x[i/K][i%K]=int(roll(seed)%2049)-1024;
    }
    tick(left,d,f,-50,BIRTH,1,0,q);tick(right,d,f,-50,BIRTH,1,Synchronize,j);
    assert(q==j&&!memcmp(&left,&right,sizeof(Pool)));
    auto x=tick(a,d,f,-51,BIRTH,CAP,0,q);auto y=tick(b,d,f2,-51,BIRTH,CAP,0,j,&w);
    for(int i=0;i<4;i++)assert(x.lane[i]==y.lane[w.out[i]]);
    assert(q==j&&!memcmp(a.z,b.z,sizeof(a.z)));
 }
 assert(left.flow_ema/32==-50);
 for(int i=0;i<512;i++){
    Pool p=grown(i);int bill=0;
    while(p.n<CAP)divide_cell(p,p.z[0],0,bill,BIRTH,d.x);
    assert(p.sensory==0xffffffu&&p.muscular==1&&peripheral(p)==ROOTS);
    for(int j=1;j<CAP;j++)assert(!p.z[j].no&&(p.z[j].na==4*(j<24)));
    remove_cell(p,0);
    develop(p,d.x,CAP,0,BIRTH,0,bill);
    int muscles=0;
    for(int j=0;j<p.n;j++)muscles+=p.z[j].no;
    assert(muscles==4&&p.muscular==1);
 }
 Pool q{};q.n=3;
 for(int i=0;i<3;i++){q.z[i].activity=23+i*19;q.z[i].dend=-91+8*i;}
 synchronize(q);for(int i=0;i<3;i++)assert(q.z[i].activity==42&&q.z[i].dend==-83);
 printf("\"opposite_min\":%d,\"flips\":36,\"wiring\":768,\"sync\":768,\"coverage\":512,\"sync_means\":[42,-83]}\n",least);
}
