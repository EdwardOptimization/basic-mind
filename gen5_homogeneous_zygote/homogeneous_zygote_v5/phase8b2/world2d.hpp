#pragma once
#include "base.hpp"
namespace tide {
// Length unit 1/6400 box. Momentum is measured per tick, mass is one.
constexpr int BOX=6400,RAD=86,FOODS=42, ROCKS=9, HARD=13*UNIT, POISON=2*UNIT;
enum {SOFT,SHELL,ACID};
struct Stone {V p; int r;};
struct Matter {V p; int r,kind,rest,wear;};
struct Animal {
    V p,v,force;
    int e,flow,soft,hard,acid,hits,hurt,motor,rent,cracks,failed,aliveTicks;
};
struct Patch {int c;V grad;};
struct Scene {
    Stone obs[ROCKS]; Matter m[FOODS]; Animal a[4];
    U rnd; int n,nr,count,tint[3],mode;
};
struct Spec {int seed,mode,salt,clamp;};
HD bool clear(const Scene &s,V p,int r,int skip){
    for(int j=0;j<s.nr;j++) if(norm2(s.obs[j].p-p)<sq(r+s.obs[j].r+36))return false;
    for(int j=0;j<s.n;j++) if(s.a[j].e && norm2(s.a[j].p-p)<sq(r+RAD+225))return false;
    for(int j=0;j<s.count;j++) if(j!=skip && !s.m[j].rest && norm2(s.m[j].p-p)<sq(s.m[j].r+r+42))return false;
    return true;
}
HD V point(U& r,int margin){
    int w=BOX-2*margin;
    int x=margin+roll(r)%w;
    int y=margin+roll(r)%w;
    return {x,y};
}
HD void grow(Scene& s,int j){
    Matter& m=s.m[j];
    for(int l=0;l<16;l++){
        V v=point(s.rnd,m.r+135);
        if(norm2(v-m.p)>sq(720) && clear(s,v,m.r,j)){m.p=v;m.rest=0;m.wear=0;return;}
    }
    m.rest=1;
}
// modes 0 sparse, 1 easy, 2 ordinary, 3 complex. Same contact equations.
HD void create(Scene& s,Spec k,int n){
    s.rnd=mix(U(k.seed)^0xbb1381U);
    s.mode=k.mode; s.n=0;s.nr=0;s.count=0;
    int perm=roll(s.rnd)%6;
    s.tint[0]=perm/2;s.tint[1]=(perm/2+1+perm%2)%3;s.tint[2]=3-s.tint[0]-s.tint[1];
    int rocks=k.mode==3?9:(k.mode==2?5:2);
    for(int i=0;i<rocks;i++){
        int r=244+roll(s.rnd)%184;
        V p;
        do {p=point(s.rnd,500+r);}while(!clear(s,p,r+316,-1));
        s.obs[s.nr++]={p,r};
    }
    for(int i=0;i<n;i++){
        V p;
        do{p=point(s.rnd,415);}while(!clear(s,p,286,-1));
        Animal& a=s.a[s.n++];a=Animal{};a.p=p;a.e=BIRTH;
    }
    int micro=k.mode==0?8:(k.mode==1?31:22);
    int complex=k.mode==3?9:(k.mode==2?6:0);
    s.count=micro+2*complex;
    for(int j=0;j<s.count;j++){
        int kind=j<micro?SOFT:1+(j%2);
        s.m[j]={{-4096,-4096},kind==SOFT?60:111,kind,1,0};
    }
    for(int j=0;j<s.count;j++) grow(s,j);
}
HD bool shadow(const Scene& s,V p,V d,int rr){
    for(int j=0;j<s.nr;j++){
        V o=s.obs[j].p-p;
        int pr=dot(o,d);
        L cross=d.x*o.y-d.y*o.x;
        if(pr>0 && pr<rr && cross*cross<L(rr)*sq(s.obs[j].r))return true;
    }
    return false;
}
// Continuous piecewise-linear angular response of the adjacent two apertures.
HD void lobes(I *q,V d,int amp){
    int a=ab(d.x),b=ab(d.y),den=hi(hi(a,b),1);
    int frac=lo(a,b)*amp/den;
    int i=a>b?(d.x>0?0:4):(d.y>0?2:6);
    int j=d.y>0?(d.x>0?1:3):(d.x>0?7:5);
    q[i]+=amp-frac; q[j]+=frac;
}
HD void see(const Scene& s,int id,Patch& film,Sense& f){
    f=Sense{};
    const Animal &a=s.a[id];
    int conc=0; V gradient{};
    for(int j=0;j<s.count;j++){
        const Matter& m=s.m[j];
        if(m.rest)continue;
        V d=m.p-a.p; int rr=norm2(d);
        // Smooth screened radial kernel and its spatial derivative. Diffusion
        // around stones is approximated by an isotropic porous substrate.
        int c=(m.kind==SOFT?182000000:6000000)/(174000+rr);
        conc+=c;
        gradient=gradient+scale(d,1024*c,174000+rr);
        int amp=118000000/(110000+rr);
        if(amp && !shadow(s,a.p,d,rr)) lobes(f.x[s.tint[m.kind]],d,amp);
    }
    film.c=(2*film.c+conc)/3;
    film.grad=scale(film.grad+gradient,1,2);
    for(int j=0;j<s.nr;j++){
        V d=s.obs[j].p-a.p; int r=s.obs[j].r+RAD;
        if(norm2(d)<sq(r+490)) lobes(f.x[5],d,-2*pos(490+r-norm(d)));
    }
    for(int j=0;j<K;j++){
        V dir=unit(j);
        int ex=dir.x>0?BOX-a.p.x:a.p.x,ey=dir.y>0?BOX-a.p.y:a.p.y;
        int wall=pos(420+RAD-ex)*ab(dir.x)+pos(420+RAD-ey)*ab(dir.y);
        f.x[3][j]=bound(dot(film.grad,dir)/256,1536);
        f.x[4][j]=lo(1536,film.c/3);
        f.x[5][j]=bound(f.x[5][j]-wall/128,1536);
        f.x[6][j]=-dot(a.v,dir)/32;
        f.x[7][j]=bound(dot(a.force,dir)/32,1536);
        for(int k=0;k<3;k++)f.x[k][j]=lo(1536,int(f.x[k][j]));
    }
}
HD void spend(Animal& a,int amount){a.e=pos(a.e-amount);}
HD void impact(Animal& a,int impulse){
    int damage=2*sq(pos(impulse-74));
    a.hits+=impulse>0;a.hurt+=damage;spend(a,damage);
}
HD void contact(Animal &a,V n,int penetration,int bounce,int friction){
    // n is unit outward normal Q10. Inelastic restitution and tangential loss.
    int w=dot(a.v,n)/1024;
    V vn=scale(n,w,1024),vt=a.v-vn;
    int J=pos(-w)*(256+bounce)/256;
    V df=scale(n,J,1024)-scale(vt,friction,256);
    a.v=a.v+df; a.force=a.force+df;
    a.p=a.p+scale(n,penetration+1,1024);
    impact(a,J);
}
HD void solids(Scene& s,Animal& a){
    if(a.p.x<RAD)contact(a,{1024,0},RAD-a.p.x,64,48);
    if(a.p.x>BOX-RAD)contact(a,{-1024,0},a.p.x-BOX+RAD,64,48);
    if(a.p.y<RAD)contact(a,{0,1024},RAD-a.p.y,64,48);
    if(a.p.y>BOX-RAD)contact(a,{0,-1024},a.p.y-BOX+RAD,64,48);
    for(int j=0;j<s.nr;j++){
        V d=a.p-s.obs[j].p;int rr=norm2(d),r=RAD+s.obs[j].r;
        if(rr<r*r){
            int l=hi(1,root(rr));
            contact(a,scale(d,1024,l),r-l,72,76);
        }
    }
}
HD void eat(Animal& a,Matter& m,V u,U& rng){
    V d=a.p-m.p;
    int rr=norm2(d),r=RAD+m.r;
    if(m.rest || rr>sq(r))return;
    if(m.kind==SOFT){a.soft++;a.e+=UNIT;}
    else if(m.kind==ACID){a.acid++;spend(a,POISON);}
    else{
        int l=hi(root(rr),1); V n=scale(d,1024,l);
        int compress=pos(-dot(n,u)/1024);
        int speed=pos(-dot(n,a.v)/1024);
        contact(a,n,r-l,0,188);
        a.cracks++;
        // A porous capsule stores incremental deformation under compression.
        // Large impacts burst and disperse it. Sub-yield load recovers.
        if(speed>43 || compress>792){
            a.failed++;int burn=sq(pos(speed-43))*3;
            a.hurt+=burn;spend(a,burn);
        }else{
            m.wear+=pos(compress-416);
            if(m.wear<1980 || !a.e)return;
            a.e+=HARD;a.hard++;
        }
    }
    m.rest=27+roll(rng)%49;
}
HD void advance(Scene& s,const V *u,const int *rent){
    int prev[4];
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i]; prev[i]=a.e;
        if(!a.e)continue;
        a.aliveTicks++;
        int mx=norm2(u[i])/14000;
        a.rent+=rent[i];a.motor+=mx;
        spend(a,BASE+mx+rent[i]);
        if(!a.e)continue;
        a.force={};
        a.v=limit(scale(a.v,222,256)+scale(u[i],1,58),114);
        a.p=a.p+a.v;solids(s,a);
    }
    for(int i=0;i<s.n;i++)for(int j=0;j<i;j++){
        Animal &a=s.a[i],&b=s.a[j];
        V d=a.p-b.p; int rr=norm2(d);
        if(!a.e || !b.e || rr>=sq(2*RAD))continue;
        int l=hi(root(rr),1);V n=rr?scale(d,1024,l):V{1024,0};
        int J=pos(-dot(a.v-b.v,n)/1024)*5/8;
        V dp=scale(n,RAD-l/2+1,1024),dv=scale(n,J,1024);
        a.p=a.p+dp;b.p=b.p-dp;a.v=a.v+dv;b.v=b.v-dv;
        a.force=a.force+dv;b.force=b.force-dv;
        impact(a,J);impact(b,J);solids(s,a);solids(s,b);
    }
    int first=roll(s.rnd)%s.n;
    for(int j=0;j<s.count;j++){
        Matter &m=s.m[j];
        if(m.rest){if(!--m.rest)grow(s,j);continue;}
        m.wear=pos(m.wear-35);
        for(int k=0;k<s.n;k++){
            int i=(first+k)%s.n;
            if(s.a[i].e)eat(s.a[i],m,u[i],s.rnd);
        }
    }
    for(int i=0;i<s.n;i++) s.a[i].flow=s.a[i].e-prev[i];
}
}
