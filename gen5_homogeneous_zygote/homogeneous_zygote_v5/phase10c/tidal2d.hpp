#pragma once
#include "world2d.hpp"
namespace tide {
// Equal-area finite volumes on a porous sheet. Right/up half-edges are
// stored once. One integer changes hands on each transfer, including outlets.
constexpr int NX=7,NY=5,NV=NX*NY,PITCH=3072,HALF=PITCH/2,MID=NV/2;
struct Basin {
    int water,mass,dv,dm,c;
    V flux;
    I bed,rx,ry,ox,oy;
};
struct Lagoon {
    Basin b[NV];
    Animal a[4];
    int n,mode,clock,shift,phase1,phase2,rich,season,chirp;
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
// Opposed incoming nutrient lenses. Phase-offset branches of a tidal wave.
// Frequencies are ~4 and ~6 cycles per lifetime, phase and modulation vary.
HD int inlet(const Lagoon& s,int dir,int tributary){
    if(!s.rich)return 0;
    int ph=(s.clock*s.chirp)/256+s.shift+(dir>0?0:512);
    int lens=period(ph+(tributary>0?0:324),860)+period(s.season+8*s.clock,130);
    int amp=pos(lens+84);
    return int(L(amp)*amp*s.rich/(tributary>0?900000:1040000));
}
constexpr int RIDGE=660, MOUTH=1010; // staggered headlands in the central basin
HD int bend(const Lagoon& s){return (s.season&1)?1:-1;}
HD void flood(Lagoon& s,Spec k,int n){
    s.n=n;s.mode=k.mode;s.clock=0;s.photons=mix(U(k.seed)^0x720bf80c);
    s.boundaryM=s.boundaryV=s.extracted=0;
    U r=mix(U(k.seed)^29877203);
    s.phase1=roll(r)&1023;s.phase2=roll(r)&1023;
    s.shift=int(roll(r)%1024);
    s.rich=k.mode==0?0:(k.mode==1?1550:(k.mode==2?6100:12700))+int(roll(r)%512);
    s.season=roll(r)&1023;s.chirp=1310+int(roll(r)%124);
    // Upstream cross channels feed two forks, each drains to the sea.
    // Lower-conductance transverse water paths form backwaters.
    for(int j=0;j<NV;j++){
        int x=j%NX,y=j/NX;
        Basin& b=s.b[j];b={};
        b.bed=I((int(roll(r)%11)-5)*(k.mode>1?53:12));
        b.water=16384-b.bed;
        b.mass=k.mode?int(roll(r)%12):0;
        int width=k.mode<2?440:(k.mode==2?690:1280)+int(roll(r)%180);
        b.rx=x==NX-1?0:width;
        b.ry=y==NY-1?0:width;
        if(k.mode>=2){
            int d=ab(x-3);
            if(x<NX-1){
                if(y==2)b.rx=(x==2||x==3)?520:0;
                else if(x==2||x==3)b.rx=610;
            }
            if(y<NY-1){
                if(y==1||y==2)b.ry=d==1?width:d==0?0:34;
                else b.ry=214;
            }
        }
        b.c=salt(b);
    }
    for(int i=0;i<n;i++){
        Animal& a=s.a[i];a={};a.e=BIRTH;
        U q=mix(U(k.salt)+U(i)*0xf7b36c1dU+0x1c6be5u);
        a.mass=46+roll(q)%10;a.drag=24+roll(q)%8;
        a.ds=1+roll(q)%3;a.da=1+roll(q)%3;
        a.eye=roll(q)&131071;a.limb=roll(q)&131071;
        int angle=(s.phase1+i*256)&1023;
        int rad=n==1?80:168;
        a.p=centre(MID)+V{period(angle,rad),period(angle+256,rad)};
    }
}
HD void occlude(Lagoon& s,V p){
    int j=boxof(p),x=p.x%PITCH-HALF,y=p.y%PITCH-HALF;
    int lateral=y;
    if(s.mode>=2&&j/NX==2&&ab(j%NX-3)<=1)lateral-=bend(s)*MOUTH;
    int horiz=pos(ab(x)-HALF+2*RAD)*pos(2*RAD-ab(lateral))/(2*RAD);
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
    int diff=(a.c-b.c)*g/52;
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
    int res=5000+s.mode*600;
    for(int j=0;j<NV;j++){
        Basin& b=s.b[j];
        if(b.rx)transfer(b,s.b[j+1],b.rx,b.ox,1,res);
        if(b.ry)transfer(b,s.b[j+NX],b.ry,b.oy,0,res);
    }
    if(open){
        int rise=period(3*s.clock+s.phase1,2950)+period(7*s.clock+s.phase2,1370);
        int h=37900+rise;
        if(s.mode<2){
            coast(s,MID-3,h,s.rich);coast(s,MID+3,5200,0);
        }else{
            for(int d=-1;d<=1;d+=2){
                for(int b=-1;b<=1;b+=2)
                    coast(s,MID+3*d+b*NX,h+period(s.shift+5*s.clock+256*d*b,4200),inlet(s,d,b));
                coast(s,MID+d,4500-rise/3,0);
            }
            coast(s,MID,27000+rise/2,0);
        }
    }
    for(int j=0;j<NV;j++){
        Basin& b=s.b[j];b.water+=b.dv;b.mass+=b.dm;b.c=salt(b);
    }
    ++s.clock;s.photons+=0x9e3779b9U;
}
HD V velocity(const Basin& b){return limit(scale(b.flux,1,76),12);}
HD int pore(const Lagoon& s,int j,int k){
    switch(k){
        case 0:return s.b[j].rx;
        case 1:return s.b[j].ry;
        case 2:return j%NX?s.b[j-1].rx:0;
        default:return j>=NX?s.b[j-NX].ry:0;
    }
}
HD int delta(int k){return k==0?1:k==1?NX:k==2?-1:-NX;}
// Short-range angular irradiance from the nearest intervening opening.
// Diffuse light around a bend, with signed transverse bearing; no global map.
HD V throat(const Lagoon& s,V p,int dir){
    V t=p-centre(MID);int ax=dir*t.x;
    int first=ax<RIDGE+RAD;
    return {(first?RIDGE+640:HALF+540)*dir-t.x,(first?-1:1)*bend(s)*MOUTH-t.y};
}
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
        // Light travels through apertures. Attenuate with intervening
        // water and partial occlusion. Only three local line-of-sight cells.
        int beam=0,hole=open,j0=j;
        for(int d=1;d<=3&&hole>0;d++){
            j0+=delta(k);
            beam+=(lo(12000,s.b[j0].c)*hole)/(3104*d);
            hole=lo(hole,pos(pore(s,j0,k)-lateral));
        }
        if(!w)beam+=b.c/2;
        f.x[0][2*k]=lo(1500,220+(b.c+3*c)/60);
        f.x[1][2*k]=lo(1500,220+beam*4/60);
        f.x[2][2*k]=lo(1500,220+(2*beam+ray)/60);
        f.x[3][2*k]=lo(1500,2+pos(-flux*b.c/480));
        f.x[4][2*k]=lo(1024,open/10);
        f.x[5][2*((k+2)&3)]=lo(170,wall/5);
        f.x[8][2*k]=bound(-dot(a.v-water,e)/40,1536);
        f.x[9][2*k]=bound(dot(a.force,e)/12,1536);
    }
    if(s.mode>=2&&j==MID){
        V ray{};
        for(int d=-1;d<=1;d+=2){
            V r=throat(s,a.p,d);
            int c=s.b[MID+d].c;
            int a0=lo(1400,c/(d*loc.x< -RIDGE?720:(d*loc.x>RIDGE?280:50)));
            ray=ray+scale(r,a0,hi(norm(r),240));
        }
        for(int k=0;k<4;k++){
            int x=dot(ray,cardinal(k))/256;
            f.x[0][2*k]=lo(1536,128+pos(x));
            f.x[1][2*k]=lo(1536,128+pos(x)/2);
            f.x[2][2*k]=lo(1536,128+pos(x));
        }
    }
    for(int k=0;k<D;k++)for(int j0=1;j0<8;j0+=2)
        f.x[k][j0]=(f.x[k][j0-1]+f.x[k][(j0+1)&7])/2;
}
HD void confine(const Lagoon& s,Animal& a,int j,V old){
    if(s.mode>=2&&j==MID){
        V x=a.p-centre(j);
        for(int d=-1;d<=1;d+=2){
            int sign=d*(old.x-centre(j).x)>RIDGE?1:-1;
            int gap=sign*(d*x.x-RIDGE);
            if(gap<RAD && x.y*bend(s)>-(MOUTH-520)+RAD)
                contact(a,{sign*d*1024,0},RAD-gap,64,48);
        }
    }
    V origin=centre(j);
    for(int k=0;k<4;k++){
        V d=a.p-origin,e=cardinal(k);
        int dist=HALF-dot(d,e)/256;
        if(dist>=RAD)continue;
        int gap=pore(s,j,k)-ab(dot(d,cardinal((k+1)%4))/256);
        if(s.mode>=2&&!(k&1)&&j/NX==2&&pore(s,j,k))gap=pore(s,j,k)-ab(d.y-bend(s)*MOUTH);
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
        int amount=lo(b.mass/count,int(L(7500)*b.c/(13400+b.c)));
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
        a.force={};a.v=v;V old=a.p;a.p=a.p+v;confine(s,a,j,old);
    }
    for(int i=0;i<s.n;i++)for(int l=0;l<i;l++){
        Animal &a=s.a[i],&b=s.a[l];if(!a.e||!b.e)continue;
        V d=a.p-b.p;int rr=norm2(d);if(rr>=sq(2*RAD))continue;
        int ia=boxof(a.p),ib=boxof(b.p),r=hi(1,root(rr));V n=rr?scale(d,1024,r):V{1024,0};
        int z=pos(-dot(a.v-b.v,n)/1024)*5*a.mass*b.mass/(4*(a.mass+b.mass));
        V kick=scale(n,RAD-r/2+1,1024);
        V pa=a.p,pb=b.p;a.p=a.p+kick;b.p=b.p-kick;
        a.v=a.v+scale(n,z/a.mass,1024);b.v=b.v-scale(n,z/b.mass,1024);
        a.force=a.force+scale(n,z/a.mass,1024);b.force=b.force-scale(n,z/b.mass,1024);
        impact(a,z/a.mass);impact(b,z/b.mass);confine(s,a,ia,pa);confine(s,b,ib,pb);
    }
    uptake(s);
    for(int i=0;i<s.n;i++)s.a[i].flow=s.a[i].e-before[i];
}
}
