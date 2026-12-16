#pragma once
#include "base.hpp"
namespace tide {
// Body radius 86. Shallow span 6400, deep span 8656. Momentum is measured per tick, mass is in 1/58 body units.
constexpr int BOX=8656,RAD=86,FOODS=72, ROCKS=9, HARD=12000, POISON=12000, BURN=1500;
enum {SOFT,SHELL,ACID};
struct Stone {V p; int r;};
struct Matter {V p; int r,kind,rest,wear,coat,film,lum,line,depth;};
struct Animal {
    V p,v,force;
    int mass,drag,ds,da,eye,limb,crushed,contacts,breach,core_J,acid_touch,shell_touch,last_id;
    int e,flow,soft,hard,acid,hits,hurt,motor,rent,cracks,failed,aliveTicks,taste,sour,slips,burn,scald,fast,fresh,speed_only;
};
struct Patch {V grad;};
struct Scene {
    Stone obs[ROCKS]; Matter m[FOODS]; Animal a[4];
    U rnd,photons; int span,n,nr,count,tint[6],mode,bands,quanta,flow_rate,calories,px,py,fragile;
};
struct Spec {int seed,mode,salt,cap,ecology;};
HD bool clear(const Scene &s,V p,int r,int skip){
    for(int j=0;j<s.nr;j++) if(norm2(s.obs[j].p-p)<sq(r+s.obs[j].r+36))return false;
    for(int j=0;j<s.n;j++) if(s.a[j].e && norm2(s.a[j].p-p)<sq(r+RAD+225))return false;
    for(int j=0;j<s.count;j++) if(j!=skip && !s.m[j].rest && norm2(s.m[j].p-p)<sq(s.m[j].r+r+42))return false;
    return true;
}
HD V point(U& r,int margin,int span){
    int w=span-2*margin;
    int x=margin+roll(r)%w;
    int y=margin+roll(r)%w;
    return {x,y};
}
HD void grow(Scene& s,int j){
    Matter& m=s.m[j];
    for(int l=0;l<16;l++){
        V v=point(s.rnd,m.r+135,s.span);
        if(clear(s,v,m.r,j)){m.p=v;m.depth=0;m.rest=0;m.wear=0;m.coat=0;m.film=3;m.lum=64+mix(s.photons+U(j)*0xb951943u)%193;return;}
    }
    m.rest=1;
}
// Substrate, water and illumination vary. Same integrator for all reefs.
HD void create(Scene& s,Spec k,int n){
    s.photons=mix(U(k.seed)^0x784ef2u);s.rnd=mix(U(k.seed)^0xbb1381U);
    s.span=k.mode>=3?BOX:6400;s.fragile=k.ecology;s.mode=k.mode; s.n=0;s.nr=0;s.count=0;
    for(int i=0;i<6;i++){
        int j=roll(s.rnd)%(i+1);
        s.tint[i]=i==j?i:s.tint[j];s.tint[j]=i;
    }
    s.bands=k.mode<2?1:(k.mode==2?3:6);
    s.quanta=k.mode<3?4:1;
    s.flow_rate=k.mode<3?0:(k.mode==3?2:2);
    s.px=roll(s.rnd)%s.span;s.py=roll(s.rnd)%s.span;
    s.calories=k.mode<2?6900:(k.mode==2?12000:(k.mode==3?13840:13840));
    int rocks=k.mode==4?9:(k.mode==3?8:(k.mode==2?5:1));
    for(int i=0;i<rocks;i++){
        int r=244+roll(s.rnd)%184;
        V p;
        do {p=point(s.rnd,500+r,s.span);}while(!clear(s,p,r+228,-1));
        s.obs[s.nr++]={p,r};
    }
    for(int i=0;i<n;i++){
        V p;
        do{p=point(s.rnd,415,s.span);}while(!clear(s,p,286,-1));
        Animal& a=s.a[s.n++];a=Animal{};a.p=p;a.e=BIRTH;
        U b=mix(U(k.salt)+U(i)*0xf7b36c1dU+0x1c6be5u);
        a.mass=k.ecology?(k.mode>=3?46+roll(b)%10:50+roll(b)%17):58;
        a.drag=k.ecology?(k.mode>=3?24+roll(b)%8:30+roll(b)%9):34;
        a.ds=k.ecology?1+roll(b)%3:0;
        a.da=k.ecology?1+roll(b)%3:0;
        // Independent random orientation and chirality of each anatomical root.
        a.eye=k.ecology?roll(b)&131071:0;
        a.limb=k.ecology?roll(b)&131071:0;
    }
    int micro=k.mode<2?3:9;
    int cysts=k.mode==0?0:(k.mode==1?16:(k.mode==2?51:60));
    s.count=micro+cysts;
    for(int j=0;j<s.count;j++){
        int line=j<micro?0:(j-micro)%s.bands;
        int kind=j<micro?SOFT:1+line%3;
        s.m[j]={{-4096,-4096},kind==SOFT?154:(k.mode>=3?83:119),kind,1,0,0,0,0,line};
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
           (s.mode>=3?(210000000/(70000+rr))*420000/(420000+rr):(150000000/(70000+rr))*270000/(270000+rr));
        if(!amp)continue;
        bool blocked=shadow(s,a.p,d,rr);
        if(m.kind==SOFT){
            if(!blocked)for(int k=0;k<6;k++)lobes(f.x[k],d,amp);
        }else{
            // A damped luminous oscillation. Frequency and compliance
            // covary with the material's elastic line and individual scatter.
            int lum=m.lum;
            if(s.mode>=3){
                U hz=12u+U(m.line)*2+U(m.lum%10);
                int a=int(((s.photons*0x144cbc89u*hz+U(j)*237u)&1023u));
                int tri=256-ab(a-512);
                lum=lum*(1024+tri)/1024;
            }
            amp=amp*lum/(s.mode==4?113:s.mode==3?105:s.mode==2?312:320);
            int diffuse=amp*(s.mode<2?6:32)/(100+rr/1500);
            if(!blocked||diffuse)lobes(f.x[s.tint[m.line]],d,blocked?0:amp,diffuse);
        }
    }
    // Advective memory of a plume sampled along the trajectory.
    film.grad=s.mode<3?scale(film.grad+gradient,1,2):scale(scale(film.grad,6,1)+gradient,1,7);
    for(int j=0;j<s.nr;j++){
        V d=s.obs[j].p-a.p; int r=s.obs[j].r+RAD;
        if(norm2(d)<sq(r+430))lobes(f.x[7],d,2*pos(430+r-norm(d)));
    }
    V slip=a.v-current(s,a.p);
    for(int j=0;j<8;j++){
        V dir=unit(j*2);
        int ex=dir.x>0?s.span-a.p.x:a.p.x,ey=dir.y>0?s.span-a.p.y:a.p.y;
        int wall=pos(420+RAD-ex)*ab(dir.x)+pos(420+RAD-ey)*ab(dir.y);
        f.x[6][j]=bound(dot(film.grad,dir)/(s.mode>=3?8192:256),1536);
        f.x[7][j]=-lo(1536,int(f.x[7][j])+wall/128);
        f.x[8][j]=-dot(slip,dir)/(s.mode>=3?40:32);
        f.x[9][j]=bound(dot(a.force,dir)/12,1536);
        // Finite spectral overlap. Diffuse and direct flux share the same transmission.
        int light=0;
        for(int k=0;k<6;k++)light+=f.x[k][j];
        for(int k=0;k<6;k++)f.x[k][j]=lo(1536,s.mode>=3?(5*f.x[k][j]+2*light)/17:(6*f.x[k][j]+2*light)/14);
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
    if(a.p.x>s.span-RAD)contact(a,{-1024,0},a.p.x-s.span+RAD,64,48);
    if(a.p.y<RAD)contact(a,{0,1024},RAD-a.p.y,64,48);
    if(a.p.y>s.span-RAD)contact(a,{0,-1024},a.p.y-s.span+RAD,64,48);
    for(int j=0;j<s.nr;j++){
        V d=a.p-s.obs[j].p;int rr=norm2(d),r=RAD+s.obs[j].r;
        if(rr<r*r){
            int l=hi(1,root(rr));
            contact(a,scale(d,1024,l),r-l,72,76);
        }
    }
}
// The outside wall compacts and exposes a recessed deformable core.
// Yield depends solely on incoming momentum. The solver has no command argument.
HD void eat(Animal& a,Matter& m,U& rng,int calories,int fragile,int material=0){
    V d=a.p-m.p;
    int rr=norm2(d),r=RAD+m.r-m.depth;
    if(m.rest || rr>sq(r))return;
    if(m.kind==SOFT){a.soft++;a.e+=UNIT;}
    else{
        int l=hi(root(rr),1); V n=scale(d,1024,l);
        
        int speed=pos(-dot(n,a.v)/1024);
        V tangent{-n.y,n.x};
        int slip=ab(dot(tangent,a.v))/1024;
        const bool thick=m.r>100;
        int compress=a.mass*speed, shear=a.mass*slip;
        a.contacts++;a.last_id=material;
        if(m.kind==SHELL)a.shell_touch++;else a.acid_touch++;
        if(m.depth){
            int J=compress;
            a.core_J+=J;
            // Perfectly inelastic pulp up to its failure impulse.
            int excess=pos(J-(thick?892:610));
            if(excess){
                contact(a,n,r-l,125,48);
                a.crushed++;
                int bruise=excess*excess/168+excess;
                spend(a,bruise);a.hurt+=bruise;
            }else{
                contact(a,n,r-l,0,96);
                if(a.e){a.e+=calories;a.hard++;}
            }
            m.rest=1+roll(rng)%32;
            return;
        }
        // Contact has a pressure-dependent stick region; only the unbalanced
        // tangential load and the measured sliding motion dissipate wear.
        const int cone= compress*(thick?43:38)/100+8;
        int excess=pos(shear-cone),slide=pos(slip-7);
        contact(a,n,r-l,thick?22:18+int(m.line)*3,thick?98:120);
        int hold=lo(slip,pos(cone-shear)/180);
        V arrest=scale(tangent,bound(-dot(tangent,a.v)/1024,hold),1024);
        a.v=a.v+arrest;a.force=a.force+arrest;
        if(!a.e)return;
        // Finite dissolving coat. An intact viscous film absorbs the first compressive pulse.
        bool sample=m.coat==0 && m.film>0 && speed<=56;
        if(sample){
            m.coat=16;--m.film;
            if(m.kind==SHELL){a.e+=380;a.taste++;}
            else{spend(a,550);a.sour++;}
            return;
        }
        int drag=slide*66+excess*6;
        if(m.kind!=SHELL){
            m.wear=pos(m.wear+lo(160,pos(compress-50))-drag/32);
            if(speed<=56 && m.wear<(thick?330:774))return;
            a.fast+=speed>56; a.fresh+=speed>56&&m.coat==0&&m.film>0; a.speed_only+=speed>56&&m.wear<(thick?330:774);
            a.acid++;spend(a,calories);a.burn+=BURN;
        }else{
            a.cracks++;
            int work=thick?lo(185,pos(compress-135)):lo(190,pos(compress-198)*4);
            int loss=thick?drag/4+excess*excess/1536+2*slide*slide:drag/3+excess*excess/2048+slide*slide+slip*28;
            m.wear=pos(m.wear+work-loss);
            if(drag){a.slips++;int cost=slip*excess/(thick?512:96);a.hurt+=cost;spend(a,cost);}
            if(speed>56)a.failed++; // incidence only, not a removal
            if(!a.e||m.wear<(thick?1380+int(m.line/3)*120:805+int(m.line/3)*100))return;
            a.breach++;
            if(fragile){m.depth=thick?19:9;m.wear=0;return;}
            a.e+=calories;a.hard++;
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
        int burn=lo(a.burn,100);a.burn-=burn;a.scald+=burn;
        V water=current(s,a.p);
        // Hydrodynamic loss and work entering the body, no utility of the command itself.
        V old=a.v;
        V drift=water+scale(old-water,256-a.drag-burn/2,256);
        V next=limit(drift+scale(u[i],1,a.mass),114);
        int mx=pos(norm2(next-water)-norm2(drift-water))*a.mass/(s.mode>=3?15500:6400)+norm2(next-drift)/(s.mode>=3?110:64);
        a.rent+=rent[i];a.motor+=mx;
        spend(a,BASE+mx+rent[i]+burn);
        if(!a.e)continue;
        a.force={};
        a.v=next;
        a.p=a.p+a.v;solids(s,a);
    }
    for(int i=0;i<s.n;i++)for(int j=0;j<i;j++){
        Animal &a=s.a[i],&b=s.a[j];
        V d=a.p-b.p; int rr=norm2(d);
        if(!a.e || !b.e || rr>=sq(2*RAD))continue;
        int l=hi(root(rr),1);V n=rr?scale(d,1024,l):V{1024,0};
        int J=pos(-dot(a.v-b.v,n)/1024)*5*a.mass*b.mass/(4*(a.mass+b.mass));
        V dp=scale(n,RAD-l/2+1,1024),dv=scale(n,J/a.mass,1024),dw=scale(n,J/b.mass,1024);
        a.p=a.p+dp;b.p=b.p-dp;a.v=a.v+dv;b.v=b.v-dw;
        a.force=a.force+dv;b.force=b.force-dw;
        impact(a,J/a.mass);impact(b,J/b.mass);solids(s,a);solids(s,b);
    }
    int first=roll(s.rnd)%s.n;
    for(int j=0;j<s.count;j++){
        Matter &m=s.m[j];
        if(m.rest){if(!--m.rest)grow(s,j);continue;}
        // Independent geometric residence times for all organically bound
        // cysts. Same flow and detachment law across all wavelengths.
        // Uniform replacement uses the same clearance test as settlement.
        if(m.kind!=SOFT && (mix(s.photons+U(j)*0xe8e8b13u)&65535u)<(s.mode>=3?304u:1260u)){
            grow(s,j);
            continue;
        }
        m.coat=pos(m.coat-1);m.wear=pos(m.wear-20-m.wear/65);
        for(int k=0;k<s.n;k++){
            int i=(first+k)%s.n;
            if(s.a[i].e)eat(s.a[i],m,s.rnd,s.calories,s.fragile,j);
        }

    }
    for(int i=0;i<s.n;i++) s.a[i].flow=s.a[i].e-prev[i];
}
}

namespace tide {
// Finite transmission in physical tissue. Only shift registers, no decoder,
// estimator or feedback law. Independent orientation and handedness. Angles are Q16 turns.
struct Transit { Sense sensed[3]; V fired[3]; };
// Interpolated circular rotation. 65536 distinct phases per turn.
HD int sine(int phase){
    int q=phase&32767;
    int z=q*(32768-q)/8192;
    return (phase&32768?-1:1)*(z*8192/((163840-z)/8));
}
HD V rotate(V v,int chart){
    if(chart&65536)v.y=-v.y;
    int c=sine(chart+16384),b=sine(chart);
    return {(v.x*c-v.y*b)/16384,(v.x*b+v.y*c)/16384};
}
HD void orient(Sense& f,int chart){
    if(!chart)return;
    int d=chart>>13,w=chart&8191,sign=chart&65536?-1:1;
    for(int b=0;b<D;b++){
        I a[8];for(int j=0;j<8;j++)a[j]=f.x[b][j];
        for(int j=0;j<8;j++){
            int k=(sign*(j-d))&7;
            f.x[b][j]=a[k]+(a[(k-sign)&7]-a[k])*w/8192;
        }
    }
}
HD const Sense& afferent(Transit& t, Sense& f, const Animal& a,int step){
    orient(f,a.eye);
    if(!a.ds)return f;
    int slot=step%a.ds;
    Sense before=t.sensed[slot];t.sensed[slot]=f;f=before;
    return f;
}
HD V efferent(Transit& t,V v,const Animal& a,int step){
    v=rotate(v,a.limb);
    if(!a.da)return v;
    int slot=step%a.da;
    V past=t.fired[slot];t.fired[slot]=v;
    return past;
}
}
