#pragma once
#include "world2d.hpp"
namespace tide {
// Equal-area finite volumes on a porous sheet. Right/up half-edges are
// stored once. One integer changes hands on each transfer, including outlets.
constexpr int NX=7,NY=5,NV=NX*NY,PITCH=960,HALF=PITCH/2,MID=NV/2;
struct Basin {
    int water,mass,dv,dm,c;
    V flux;
    I bed,rx,ry,ox,oy;
};
struct Lagoon {
    Basin b[NV];
    Animal a[4];
    int n,mode,clock,shift,phase1,phase2,rich,side,season;
    U photons;
    int boundaryV,boundaryM,extracted;
};
HD int boxof(V p){return p.y/PITCH*NX+p.x/PITCH;}
HD V centre(int j){return {(j%NX)*PITCH+HALF,(j/NX)*PITCH+HALF};}
HD int period(int phase,int amplitude){
    int q=phase&1023,z=q&511;
    return (q<512?1:-1)*(z*(512-z)*amplitude/65536);
}
HD int salt(const Basin& b){return int(L(b.mass)*1024/b.water);}
HD int inlet(const Lagoon& s,int sign){
    // A saline lens advected past each inlet. Phase and sign do not
    // enter the animal. Both boundaries obey the same constitutive law.
    if(s.mode==0)return 0;
    if(s.mode==1)return sign==s.side?s.rich:128;
    int phase=(s.clock*3)/4+s.shift;
    int swell=period(phase,540)+period(2*s.clock+s.season*4,385)+period(s.clock*5+s.season,98);
    return 156+s.rich*(1024+sign*s.side*swell)/1712;
}
HD void flood(Lagoon& s,Spec k,int n){
    s.n=n;s.mode=k.mode;s.clock=0;s.photons=mix(U(k.seed)^0x720bf80c);
    s.boundaryM=s.boundaryV=s.extracted=0;
    U r=mix(U(k.seed)^29877203);
    s.phase1=roll(r)&1023;s.phase2=roll(r)&1023;
    s.shift=int(roll(r)%1024);
    s.rich=k.mode==0?0:(k.mode==1?1710:(k.mode==2?2450:4150))+int(roll(r)%512);
    s.side=roll(r)&1?1:-1;s.season=roll(r)%256;
    // A connected central tideway, comb-shaped tributaries, lateral
    // pores with increasing numbers of loops. T1 is a wide flat sheet.
    for(int j=0;j<NV;j++){
        int x=j%NX,y=j/NX;
        Basin& b=s.b[j];b={};
        b.bed=I((int(roll(r)%11)-5)*(k.mode>1?98:12));
        b.water=16384-b.bed;
        b.mass=k.mode==0?0:b.water*(k.mode==1?240+80*(s.side>0?x:NX-1-x):420+int(roll(r)%320))/1024;
        int width=k.mode<2?452:(k.mode==2?314:212)+int(roll(r)%98);
        b.rx=x==NX-1?0:(y==NY/2||k.mode<2||int(roll(r)%10)<(k.mode-2)*4?width:0);
        b.ry=y==NY-1?0:width;
        b.c=salt(b);
    }
    for(int i=0;i<n;i++){
        Animal& a=s.a[i];a={};a.e=BIRTH;
        U q=mix(U(k.salt)+U(i)*0xf7b36c1dU+0x1c6be5u);
        a.mass=46+roll(q)%10;a.drag=24+roll(q)%8;
        a.ds=1+roll(q)%3;a.da=1+roll(q)%3;
        a.eye=roll(q)&131071;a.limb=roll(q)&131071;
        int j=(MID+int(roll(r)%7)-3);
        for(int it=0;it<i;it++)if(boxof(s.a[it].p)==j){j=(j+NX)%NV;it=-1;}
        a.p=centre(j)+V{int(roll(q)%361)-180,int(roll(q)%361)-180};
    }
}
HD void occlude(Lagoon& s,V p){
    int j=boxof(p),x=p.x%PITCH-HALF,y=p.y%PITCH-HALF;
    int horiz=pos(ab(x)-HALF+2*RAD)*pos(2*RAD-ab(y))/(2*RAD);
    int vert=pos(ab(y)-HALF+2*RAD)*pos(2*RAD-ab(x))/(2*RAD);
    int l=j-(x<0),d=j-(y<0)*NX;
    if(l>=0)s.b[l].ox+=horiz;
    if(d>=0)s.b[d].oy+=vert;
}
// A = 1 in volume/head units. Four internal faces and at most one
// open face per basin. V/6 and M/6 bound donor loss on each face.
HD void transfer(Basin& a,Basin& b,int aperture,int block,int dx,int resistance){
    if(!aperture)return;
    int g=pos(aperture-block);
    int q=(a.water+a.bed-b.water-b.bed)*g/resistance;
    q=lo(a.water/6,hi(-b.water/6,q));
    int diff=(a.c-b.c)*g/6;
    int f=(q*(q>=0?a.c:b.c)+diff)/1024;
    f=lo(a.mass/6,hi(-b.mass/6,f));
    a.dv-=q;b.dv+=q;a.dm-=f;b.dm+=f;
    a.flux.x+=dx*q;b.flux.x+=dx*q;
    a.flux.y+=(1-dx)*q;b.flux.y+=(1-dx)*q;
}
HD void coast(Lagoon& s,int j,int h,int c){
    Basin& b=s.b[j];
    int q=hi(-b.water/6,(h-b.water-b.bed)/8);
    int f=hi(-b.mass/6,q*(q>0?c:b.c)/1024);
    b.dv+=q;b.dm+=f;s.boundaryV+=q;s.boundaryM+=f;
}
HD void tide_step(Lagoon& s,bool open=true){
    for(int j=0;j<NV;j++){
        Basin& b=s.b[j];b.dv=b.dm=0;b.ox=b.oy=0;b.flux={};b.c=salt(b);
    }
    for(int i=0;i<s.n;i++)if(s.a[i].e)occlude(s,s.a[i].p);
    int res=3200+s.mode*485;
    for(int j=0;j<NV;j++){
        Basin& b=s.b[j];
        if(b.rx)transfer(b,s.b[j+1],b.rx,b.ox,1,res);
        if(b.ry)transfer(b,s.b[j+NX],b.ry,b.oy,0,res);
    }
    if(open){
        int rise=period(3*s.clock+s.phase1,2950)+period(7*s.clock+s.phase2,1370);
        int h=28672+rise;
        coast(s,MID-3,h,inlet(s,-1));coast(s,MID+3,h,inlet(s,1));
        coast(s,3,7424-rise/2,0);coast(s,NV-4,7424-rise/2,0);
    }
    for(int j=0;j<NV;j++){
        Basin& b=s.b[j];b.water+=b.dv;b.mass+=b.dm;b.c=salt(b);
    }
    ++s.clock;s.photons+=0x9e3779b9U;
}
HD V velocity(const Basin& b){return limit(scale(b.flux,1,18),32);}
HD int pore(const Lagoon& s,int j,int k){
    switch(k){
        case 0:return s.b[j].rx;
        case 1:return s.b[j].ry;
        case 2:return j%NX?s.b[j-1].rx:0;
        default:return j>=NX?s.b[j-NX].ry:0;
    }
}
HD int delta(int k){return k==0?1:k==1?NX:k==2?-1:-NX;}
HD void see(const Lagoon& s,int id,Patch&,Sense& f){
    f={};f.noise=mix(s.photons+U(id)*0x723a91u);f.quantum=s.mode>=3?7:4;
    const Animal& a=s.a[id];int j=boxof(a.p);
    const Basin& b=s.b[j];V loc=a.p-centre(j),water=velocity(b);
    for(int k=0;k<4;k++){
        V e=cardinal(k);int w=pore(s,j,k),along=dot(loc,e)/256;
        int lateral=ab(dot(loc,cardinal((k+1)%4)))/256;
        int open=pos(w-lateral);
        int c=w?s.b[j+delta(k)].c:b.c;
        int ray=open?c:b.c;
        int wall=pos(HALF+RAD-(HALF-along))*pos(RAD-open)/RAD;
        int flux=dot(water,e)/256;
        // Chemoreception, near-field extinction, scattered turbidity,
        // plume advection, pore geometry, wall whiskers, slip, contact.
        f.x[0][2*k]=lo(1500,(3*b.c+c)/10);
        f.x[1][2*k]=lo(1500,open*ray/(HALF+470));
        f.x[2][2*k]=lo(1250,180+ray/16);
        f.x[3][2*k]=lo(1500,pos((28-flux)*c/148));
        f.x[4][2*k]=lo(1200,open*2);
        f.x[5][2*k]=lo(1100,2*wall);
        f.x[8][2*k]=bound(-dot(a.v-water,e)/40,1536);
        f.x[9][2*k]=bound(dot(a.force,e)/12,1536);
    }
    for(int k=0;k<D;k++)for(int j0=1;j0<8;j0+=2)
        f.x[k][j0]=(f.x[k][j0-1]+f.x[k][(j0+1)&7])/2;
}
HD void confine(const Lagoon& s,Animal& a,int j){
    V origin=centre(j);
    for(int k=0;k<4;k++){
        V d=a.p-origin,e=cardinal(k);
        int dist=HALF-dot(d,e)/256;
        if(dist>=RAD)continue;
        int gap=pore(s,j,k)-ab(dot(d,cardinal((k+1)%4))/256);
        if(gap<RAD)contact(a,scale(e,-4,1),RAD-dist,64,48);
    }
}
// Equal shares for identical absorbers. Fractional remainder stays dissolved.
HD void uptake(Lagoon& s){
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];if(!a.e)continue;
        int j=boxof(a.p),count=0;
        for(int l=0;l<s.n;l++)count+=s.a[l].e&&boxof(s.a[l].p)==j;
        Basin& b=s.b[j];
        int amount=lo(b.mass/count,258*b.c/(840+b.c));
        // Debit a simultaneous group once at its lowest occupied index.
        int first=1;for(int l=0;l<i;l++)first&=!s.a[l].e||boxof(s.a[l].p)!=j;
        if(!first)continue;
        b.mass-=amount*count;s.extracted+=amount*count;
        for(int l=i;l<s.n;l++)if(s.a[l].e&&boxof(s.a[l].p)==j){
            s.a[l].e+=amount;s.a[l].soft+=amount;
        }
        b.c=salt(b);
    }
}
HD void advance(Lagoon& s,const V* u,const int* rent){
    tide_step(s);int before[4];
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];before[i]=a.e;if(!a.e)continue;
        a.aliveTicks++;int j=boxof(a.p);
        V w=velocity(s.b[j]),drift=w+scale(a.v-w,256-a.drag,256);
        V v=limit(drift+scale(u[i],1,a.mass),114);
        int mx=pos(norm2(v-w)-norm2(drift-w))*a.mass/15500+norm2(v-drift)/110;
        a.rent+=rent[i];a.motor+=mx;spend(a,BASE+mx+rent[i]);
        if(!a.e)continue;
        a.force={};a.v=v;a.p=a.p+v;confine(s,a,j);
    }
    for(int i=0;i<s.n;i++)for(int l=0;l<i;l++){
        Animal &a=s.a[i],&b=s.a[l];if(!a.e||!b.e)continue;
        V d=a.p-b.p;int rr=norm2(d);if(rr>=sq(2*RAD))continue;
        int ia=boxof(a.p),ib=boxof(b.p),r=hi(1,root(rr));V n=rr?scale(d,1024,r):V{1024,0};
        int z=pos(-dot(a.v-b.v,n)/1024)*5*a.mass*b.mass/(4*(a.mass+b.mass));
        V kick=scale(n,RAD-r/2+1,1024);
        a.p=a.p+kick;b.p=b.p-kick;
        a.v=a.v+scale(n,z/a.mass,1024);b.v=b.v-scale(n,z/b.mass,1024);
        a.force=a.force+scale(n,z/a.mass,1024);b.force=b.force-scale(n,z/b.mass,1024);
        impact(a,z/a.mass);impact(b,z/b.mass);confine(s,a,ia);confine(s,b,ib);
    }
    uptake(s);
    for(int i=0;i<s.n;i++)s.a[i].flow=s.a[i].e-before[i];
}
}
