#pragma once
#include "base.hpp"
namespace tide {
// Length unit 1/6400 box. Momentum is measured per tick, mass is one.
constexpr int BOX=6400,RAD=86,FOODS=72, ROCKS=9, NECTAR=7400, HARD=861000, POISON=3200, BURN=3850;
enum {SOFT,SHELL,ACID};
struct Stone {V p; int r;};
struct Matter {V p; int r,kind,rest,wear,coat,film,lum,line,strain,nectar; V aperture;};
struct Animal {
    V p,v,force,spindle,load;
    int e,flow,soft,hard,acid,hits,hurt,motor,rent,cracks,failed,aliveTicks,taste,sour,slips,burn,scald,fast,fresh,speed_only;
    int broken,crushed,attempts,unloaded,released,paid,force_sum,stress_max;
};
struct Patch {V grad;};
struct Scene {
    Stone obs[ROCKS]; Matter m[FOODS]; Animal a[4];
    U rnd,photons; int n,nr,count,tint[6],mode,bands,quanta,flow_rate,calories,px,py;
};
struct Spec {int seed,mode,salt,cap;};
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
        if(clear(s,v,m.r,j)){m.aperture={};m.p=v;m.rest=0;m.wear=0;m.strain=0;m.nectar=lo(s.calories,NECTAR);m.coat=0;m.film=3;m.lum=64+mix(s.photons+U(j)*0xb951943u)%193;return;}
    }
    m.rest=1;
}
// Substrate, water and illumination vary. Same integrator for all reefs.
HD void create(Scene& s,Spec k,int n){
    s.photons=mix(U(k.seed)^0x784ef2u);s.rnd=mix(U(k.seed)^0xbb1381U);
    s.mode=k.mode; s.n=0;s.nr=0;s.count=0;
    for(int i=0;i<6;i++){
        int j=roll(s.rnd)%(i+1);
        s.tint[i]=i==j?i:s.tint[j];s.tint[j]=i;
    }
    s.bands=k.mode<2?1:(k.mode==2?3:6);
    s.quanta=k.mode<2?4:k.mode==2?6:7;
    s.flow_rate=k.mode<3?0:(k.mode==3?3:6);
    s.px=roll(s.rnd)%BOX;s.py=roll(s.rnd)%BOX;
    s.calories=k.mode<2?5600:(k.mode==2?214000:(k.mode==3?795000:HARD));
    int rocks=k.mode==4?9:(k.mode==3?8:(k.mode==2?5:1));
    for(int i=0;i<rocks;i++){
        int r=244+roll(s.rnd)%184;
        V p;
        do {p=point(s.rnd,500+r);}while(!clear(s,p,r+228,-1));
        s.obs[s.nr++]={p,r};
    }
    for(int i=0;i<n;i++){
        V p;
        do{p=point(s.rnd,415);}while(!clear(s,p,286,-1));
        Animal& a=s.a[s.n++];a=Animal{};a.p=p;a.e=BIRTH;
    }
    int micro=k.mode<2?3:9;
    int cysts=k.mode==0?0:(k.mode==1?16:(k.mode==2?51:60));
    s.count=micro+cysts;
    for(int j=0;j<s.count;j++){
        int line=j<micro?0:(j-micro)%s.bands;
        int kind=j<micro?SOFT:1+line%3;
        s.m[j]={{-4096,-4096},kind==SOFT?154:119,kind,1,0,0,0,0,line};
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
// Cosine apertures on four axes with antipodal pairs. A local isotropic
// scattering component shares the wavelength, but no material identifier.
HD void lobes(I *q,V d,int amp,int haze=0){
    int r=hi(1,norm(d));
    int a=d.x*amp/r,b=d.y*amp/r;
    int v[4]={a,(a+b)*181/256,b,(b-a)*181/256};
    for(int k=0;k<4;k++){q[k]+=pos(v[k])+haze;q[k+4]+=pos(-v[k])+haze;}
}
// A stream function made from two periodic parabolic waves.
// Each component of velocity depends only on the other coordinate.
// Arcs join with equal first derivative at zero crossings.
HD int wave(int x,int amplitude){
    int q=(x+2*BOX)%(BOX/2);
    int p=q%(BOX/4);
    int t=amplitude*p*(BOX/4-p);
    return (q<BOX/4?t:-t)/sq(BOX/8);
}
HD V current(const Scene& s,V p){
    return {wave(p.y+s.py,s.flow_rate),-wave(p.x+s.px,s.flow_rate)};
}
HD void see(const Scene& s,int id,Patch& film,Sense& f){
    f=Sense{}; f.noise=mix(s.photons+U(id)*0x723a91u); f.quantum=s.quanta;
    const Animal &a=s.a[id];
    V gradient{};
    for(int j=0;j<s.count;j++){
        const Matter& m=s.m[j];if(m.rest)continue;
        V d=m.p-a.p;int rr=norm2(d);
        int c=(m.kind==SOFT?168000000:68000000)/(174000+rr);
        gradient=gradient+scale(d,1024*c,174000+rr);
        int amp=m.kind==SOFT?pos(9000000/(57000+rr)-20):
           (150000000/(70000+rr))*270000/(270000+rr);
        if(!amp)continue;
        bool blocked=shadow(s,a.p,d,rr);
        if(m.kind==SOFT){
            if(!blocked)for(int k=0;k<6;k++)lobes(f.x[k],d,amp);
        }else{
            amp=amp*m.lum/(s.mode==4?94:s.mode==3?99:s.mode==2?220:320);
            int diffuse=amp*(s.mode<2?6:32)/(100+rr/1500);
            if(!blocked||diffuse)lobes(f.x[s.tint[m.line]],d,blocked?0:amp,diffuse);
        }
    }
    film.grad=scale(film.grad+gradient,1,2);
    for(int j=0;j<s.nr;j++){
        V d=s.obs[j].p-a.p; int r=s.obs[j].r+RAD;
        if(norm2(d)<sq(r+430))lobes(f.x[7],d,2*pos(430+r-norm(d)));
    }
    V slip=a.v-current(s,a.p);
    f.spindle=a.spindle; f.load=a.load;f.flow=slip;
    for(int j=0;j<8;j++){
        V dir=unit(j*2);
        int ex=dir.x>0?BOX-a.p.x:a.p.x,ey=dir.y>0?BOX-a.p.y:a.p.y;
        int wall=pos(420+RAD-ex)*ab(dir.x)+pos(420+RAD-ey)*ab(dir.y);
        f.x[6][j]=bound(dot(film.grad,dir)/256,1536);
        f.x[7][j]=-lo(1536,int(f.x[7][j])+wall/128);
        f.x[8][j]=-dot(slip,dir)/32;
        f.x[9][j]=bound(dot(a.force,dir)/12,1536);
        // Finite spectral overlap. Diffuse and direct flux share the same transmission.
        int light=0;
        for(int k=0;k<6;k++)light+=f.x[k][j];
        for(int k=0;k<6;k++)f.x[k][j]=lo(1536,(6*f.x[k][j]+2*light)/14);
    }
}
HD void spend(Animal& a,int amount){a.e=pos(a.e-amount);}
HD void impact(Animal& a,int impulse){
    int damage=2*sq(pos(impulse-72));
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
HD void eat(Animal& a,Matter& m,V u,U& rng,int calories){
    V d=a.p-m.p;
    int rr=norm2(d),r=RAD+m.r;
    // A ruptured wall carries a short wetting meniscus. As the load
    // is released, the fluid can bridge a small gap without teleporting
    // the body back onto a collision surface.
    int slit=m.kind==SHELL && m.wear>=1060+int(m.line/3)*95;
    if(m.rest || rr>sq(r+slit*28))return;
    if(m.kind==SOFT){a.soft++;a.e+=UNIT;a.paid+=UNIT;}
    else{
        int l=hi(root(rr),1); V n=scale(d,1024,l);
        int compress=pos(-dot(n,u)/1024);
        int speed=pos(-dot(n,a.v)/1024);
        V tangent{-n.y,n.x};
        int slip=ab(dot(tangent,a.v))/1024, shear=ab(dot(tangent,u))/1024;
        // Contact has a pressure-dependent stick region; only the unbalanced
        // tangential load and the measured sliding motion dissipate wear.
        const int cone=compress*96/100+7;
        int excess=pos(shear-cone),slide=pos(slip-7);
        int rebound=14+sq(lo(1300,m.wear))/22000;
        if(rr<=sq(r))contact(a,n,r-l,rebound,145);
        int hold=lo(slip,pos(cone-shear)/68);
        V arrest=scale(tangent,bound(-dot(tangent,a.v)/1024,hold),1024);
        a.v=a.v+arrest;a.force=a.force+arrest;
        if(!a.e)return;
        // The contact patch shrinks as the outer layer yields. Its surface
        // pressure rises before the core is reached. Only the local pressure
        // vector, not elastic deformation or a safety limit, is sensed.
        int load=(compress+speed*2)*(256+sq(lo(1900,m.wear))/512*lo(1900,m.wear)/1740)/768;
        a.load=a.load+scale(n,load,1024);
        a.stress_max=hi(a.stress_max,load);
        bool sample=!slit && m.coat==0 && m.film>0 && speed<=61;
        if(sample){
            m.coat=24;--m.film;
            if(m.kind==SHELL){a.e+=380;a.taste++;a.paid+=380;}
            else{spend(a,550);a.sour++;}
            return;
        }
        int drag=slide*18+excess*4;
        if(m.kind!=SHELL){
            m.wear=pos(m.wear+lo(190,pos(compress-62))-drag/16);
            if(speed<=61 && m.wear<329)return;
            a.fast+=speed>61; a.fresh+=speed>61&&m.coat==0&&m.film>0; a.speed_only+=speed>61&&m.wear<329;
            a.acid++;spend(a,POISON);a.burn+=BURN;
        }else{
            a.cracks++;a.force_sum+=compress;
            int work=lo(166,pos(compress-97));
            int loss=drag+excess*excess/250+slide*slide;
            if(drag){a.slips++;int cost=slip*excess/512;a.hurt+=cost;spend(a,cost);if(!a.e)return;}
            // Plastic opening and elastic compression of the exposed kernel.
            // Holding an opened valve closed traps the fluid. Releasing the
            // pressure before its brittle wall fails allows the fluid out.
            int yield=1060+int(m.line/3)*95;
            if(m.wear<yield){
                int seep=lo(m.nectar,10*pos(work-loss));
                m.nectar-=seep;a.e+=seep;a.paid+=seep;
                m.wear=pos(m.wear+work-loss);
                if(m.wear<yield)return;
                a.attempts++;
                // The damaged patch has a location on the mantle. Opening
                // one side cannot release fluid through the opposite side.
                m.aperture=scale(n,m.r,1024);
            }
            int traction=root(sq(compress)+sq(lo(shear,cone)));
            int excess_force=pos(traction-180);
            m.strain=pos(m.strain+excess_force+pos(speed-28)*14-pos(180-traction)/2);
            if(m.strain>850||load>1480){
                int kick=36+lo(66,m.strain/18);
                a.v=a.v+scale(n,kick,1024);a.force=a.force+scale(n,kick,1024);
                int wound=10300+sq(kick)/2;
                spend(a,wound);a.hurt+=wound;a.broken++;a.crushed+=m.strain;
            }else{
                V mouth=scale(n,m.r,1024);
                if(norm(u)>128||norm2(mouth-m.aperture)>sq(RAD/2))return;
                int flesh=calories-lo(calories,NECTAR)+m.nectar;a.e+=flesh;a.paid+=flesh;a.hard++;a.unloaded++;a.released+=compress;
            }
        }
    }
    m.rest=m.kind==SOFT?T+1:1+roll(rng)%32;
}
HD void advance(Scene& s,const V *u,const int *rent){
    s.photons+=0x9e3779b9U;int prev[4];
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i]; prev[i]=a.e;
        if(!a.e)continue;
        a.aliveTicks++;
        int burn=lo(a.burn,60);a.burn-=burn;a.scald+=burn;
        int mx=pos(dot(u[i],a.v-current(s,a.p)))/1640+norm2(u[i])/10480+sq(norm2(u[i])/1024)/14800;
        a.rent+=rent[i];a.motor+=mx;
        spend(a,BASE+mx+rent[i]+burn);
        if(!a.e)continue;
        a.force={};a.load={};a.spindle=u[i];
        V water=current(s,a.p);
        a.v=limit(water+scale(a.v-water,burn?221:222,256)+scale(u[i],1,58),114);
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
        // Independent geometric residence times for all organically bound
        // cysts. Same flow and detachment law across all wavelengths.
        // Uniform replacement uses the same clearance test as settlement.
        if(m.kind!=SOFT && (mix(s.photons+U(j)*0xe8e8b13u)&65535u)<815u){
            grow(s,j);
            continue;
        }
        m.coat=pos(m.coat-1);
        if(m.kind!=SHELL || m.wear<1060+int(m.line/3)*95)m.wear=pos(m.wear-18-m.wear/160);
        m.strain=pos(m.strain-m.strain/40);
        for(int k=0;k<s.n;k++){
            int i=(first+k)%s.n;
            if(s.a[i].e)eat(s.a[i],m,u[i],s.rnd,s.calories);
        }
        // Exposed liquid is swept away unless a mouth seals the local
        // opening. Any body touching the wetted patch can collect it.
        if(!m.rest&&m.kind==SHELL&&m.wear>=1060+int(m.line/3)*95){
            int bridged=0;
            for(int i=0;i<s.n;i++){
                V v=s.a[i].p-m.p;
                bridged+=s.a[i].e&&norm2(v)<=sq(RAD+m.r+28)&&
                         norm2(scale(v,m.r,hi(1,norm(v)))-m.aperture)<=sq(RAD/2);
            }
            if(!bridged)m.rest=1+roll(s.rnd)%32;
        }
    }
    for(int i=0;i<s.n;i++) s.a[i].flow=s.a[i].e-prev[i];
}
}
