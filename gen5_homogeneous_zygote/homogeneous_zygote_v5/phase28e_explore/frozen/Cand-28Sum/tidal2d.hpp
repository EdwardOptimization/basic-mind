#pragma once
#include "body.hpp"
#include <cassert>
namespace tide {
// Square finite volumes. Each undirected pore is stored on its low-index face.
// Opposing transport increments use the exact same integer. No split flux rounding.
constexpr int NX=7,NV=49,S=6;
struct Basin {
    int store;
    int water,dv,m[S],dm[S]; V flux;
    I c[S],bed,rx,ry,ox,oy,kind,phase,freq,band;
};
struct Lagoon {
    int sat[4][S],multi_pos_ticks[4];
    Basin b[NV]; Animal a[4];
    int n,nodes,pitch,res,clock,shift,season,phase1,phase2,rich,side;
    int species,env,umax,km,quantum;
    U photons;
    int eps[S],boundaryV,boundaryM[S],extracted[S];
    int water0,pool0[S],stock0[S],ventOut[S],drainOut[S];
};
HD int boxof(const Lagoon& s,V p){return p.y/s.pitch*NX+p.x/s.pitch;}
HD V centre(const Lagoon& s,int j){return {(j%NX)*s.pitch+s.pitch/2,(j/NX)*s.pitch+s.pitch/2};}
HD int period(int phase,int amplitude){
    int q=phase&1023,z=q&511;
    return (q<512?1:-1)*(z*(512-z)*amplitude/65536);
}
HD int delta(int k){return k==0?1:k==1?NX:k==2?-1:-NX;}
HD int pore(const Lagoon& s,int j,int k){
    if(k==0)return s.b[j].rx;
    if(k==1)return s.b[j].ry;
    if(k==2)return j%NX?s.b[j-1].rx:0;
    return j>=NX?s.b[j-NX].ry:0;
}
HD int density(int mass,int volume){return lo(32000,int(L(mass)*1024/volume));}
// Clean 10B control: mirrored comb and its original one-solute boundary heads.
// The inlet and drain types, once generated, are properties of the medium.
HD void old_bed(Lagoon& s,U& r,int mode){
    s.nodes=35;s.pitch=3104;s.species=1;s.eps[0]=1;s.res=3800+mode*1600;
    s.umax=3400;s.km=3700;s.quantum=7;
    s.phase1=roll(r)&1023;s.phase2=roll(r)&1023;s.shift=roll(r)&1023;
    s.rich=13400+int(roll(r)%512);s.side=roll(r)&1?1:-1;s.season=roll(r)%256;
    for(int j=0;j<35;j++){
        int x=j%7,y=j/7;Basin& b=s.b[j];
        b.bed=I((int(roll(r)%11)-5)*98);
        b.water=16384-b.bed;b.m[0]=b.water*(285+int(roll(r)%45))/1024;
        int width=1250+int(roll(r)%150);
        b.rx=x==6?0:(y==2||int(roll(r)%10)<(mode-2)*4?width:0);
        b.ry=y==4?0:180+int(roll(r)%120);
    }
    for(int j=0;j<35;j++){
        int x=j%7,y=j/7,xx=lo(x,6-x),yy=lo(y,4-y);
        Basin& b=s.b[j];const Basin& a=s.b[yy*7+xx];b.bed=a.bed;b.water=a.water;b.m[0]=a.m[0];
        if(x<6)b.rx=s.b[yy*7+lo(x,5-x)].rx;
        if(y<4)b.ry=s.b[lo(y,3-y)*7+xx].ry;
    }
    s.b[14].kind=3;s.b[20].kind=4;s.b[17].kind=5;
    for(int x=1;x<=5;x+=4){s.b[x].kind=6;s.b[x+28].kind=6;}
}
HD int transform_index(int j,int orient){
    int x=j%NX,y=j/NX;
    if(orient&4)x=6-x;
    for(int k=0;k<(orient&3);k++){int z=x;x=6-y;y=z;}
    return NX*y+x;
}
HD int outlet(int t){
    int n=t%24;
    return n<6?n:n<12?6+7*(n-6):n<18?48-(n-12):42-7*(n-18);
}
HD void coast_map(Lagoon& s,U& r,int load,bool novel){
    s.nodes=NV;s.pitch=1781;s.res=6000;s.umax=1850;s.km=3100;s.quantum=4;
    s.species=lo(6,1<<pos(load-1));
    int vents=load==0?0:s.species+2*int(novel);
    int basis[6];for(int k=0;k<S;k++){
        int q=roll(r)%(k+1);basis[k]=k;int t=basis[k];basis[k]=basis[q];basis[q]=t;
    }

    int orientation=roll(r)%8;
    // An iid aperture field on unoriented edges. Rotate the realization, not
    // the axes of the observer. The test family also has internal seepage.
    for(int j=0;j<NV;j++){
        int z=transform_index(j,orientation);Basin& b=s.b[z];
        b.bed=I((int(roll(r)%17)-8)*(30+load*24));b.water=16384-b.bed;
        for(int k=0;k<2;k++){
            if(k==0?j%7==6:j/7==6)continue;
            int dest=transform_index(j+delta(k),orientation),a=lo(z,dest);
            int rad=790-int(roll(r)%(70+150*load));
            if(ab(z-dest)==1)s.b[a].rx=rad;else s.b[a].ry=rad;
        }
    }
    int offset=roll(r)%24;
    for(int l=0;l<vents;l++){
        int j=outlet(offset+l*24/vents);
        // Use an inner ring with unique azimuths for new spring systems.
        if(novel){int h=l*2+(offset&1);j=h<4?8+h:h<8?12+7*(h-4):h<12?40-(h-8):36-7*(h-12);}
        Basin& b=s.b[transform_index(j,orientation)];b.kind=1;
        b.phase=roll(r)&1023;b.freq=vents==1?0:3+int(roll(r)%7);
        b.band=basis[l%s.species];
    }
    for(int l=0;l<4&&vents;l++){
        int j=outlet(offset+3+6*l);while(s.b[transform_index(j,orientation)].kind)j=outlet((++offset)+3+6*l);
        Basin& b=s.b[transform_index(j,orientation)];b.kind=2;
        b.phase=roll(r)&1023;b.freq=vents==1?0:4+int(roll(r)%6);
    }
    // Species in use occupy random physical bands, including in the
    // one-solute habitat. Inactive channels carry zero dissolved mass.
    s.species=S;
}

// Signed net boundary water. All outward dissolved mass, on either kind of
// face, is booked regardless of which solute originally occupied the vent.
HD void ledger13(Lagoon& s,bool initial){
    L water=0, pool[S]={}, reserve[S]={};
    for(int i=0;i<s.nodes;i++){
        const Basin& b=s.b[i];
        assert(b.water>0 && b.store>=0);
        water+=b.water;
        if(b.kind==1)reserve[b.band]+=b.store;
        for(int k=0;k<S;k++){
            assert(b.m[k]>=0);
            pool[k]+=b.m[k];
        }
    }
    if(initial)s.water0=int(water);
    assert(water==L(s.water0)+s.boundaryV);
    for(int k=0;k<S;k++){
        if(initial){s.pool0[k]=int(pool[k]);s.stock0[k]=int(reserve[k]);}
        L out=L(s.ventOut[k])+s.drainOut[k];
        assert(out>=0 && s.extracted[k]>=0);
        assert(pool[k]+reserve[k]+out+s.extracted[k]==L(s.pool0[k])+s.stock0[k]);
        assert(L(s.stock0[k])-reserve[k]-out==s.boundaryM[k]);
    }
}

HD void flood(Lagoon& s,Spec k,int n){
    assert(k.ecology==1 && k.mode==4);
    for(int l=0;l<4;l++){
        s.multi_pos_ticks[l]=0;
        for(int k=0;k<S;k++)s.sat[l][k]=0;
    }
    for(int m=0;m<S;m++)s.ventOut[m]=s.drainOut[m]=0;
    s.n=n;s.clock=0;s.photons=mix(U(k.seed)^0x720bf80c);s.env=k.ecology;
    s.boundaryV=0;s.shift=s.season=s.phase1=s.phase2=s.rich=s.side=0;
    for(int i=0;i<S;i++)s.eps[i]=s.boundaryM[i]=s.extracted[i]=0;
    for(int j=0;j<NV;j++)s.b[j]=Basin{};
    U r=mix(U(k.seed)^29877203);
    if(!k.ecology)old_bed(s,r,k.mode);
    else coast_map(s,r,k.mode,k.ecology==2);
    U signs=mix(U(k.seed)^0xc7eb3a4du), stock=mix(U(k.seed)^0xa19349b7u);
    for(int m=0;m<3;m++){
        int sgn=(roll(signs)&1)?1:-1;
        s.eps[2*m]=sgn;
        s.eps[2*m+1]=-sgn;
    }
    for(int j=0;j<s.nodes;j++)if(s.b[j].kind==1)
        s.b[j].store=700000+int(roll(stock)%1400001u);
    ledger13(s,true);
    for(int j=0;j<s.nodes;j++)for(int i=0;i<s.species;i++)
        s.b[j].c[i]=density(s.b[j].m[i],s.b[j].water);
    int place=!k.ecology?17:8+int(roll(r)%5)+7*int(roll(r)%5);
    int phi=roll(r)%1024;
    for(int i=0;i<n;i++){
        Animal& a=s.a[i];a={};a.e=BIRTH;
        U q=mix(U(k.salt)+U(i)*0xf7b36c1dU+0x1c6be5u);
        a.mass=46+roll(q)%10;a.drag=24+roll(q)%8;
        a.ds=1+roll(q)%3;a.da=1+roll(q)%3;
        a.eye=roll(q)&131071;a.limb=k.ecology==3?int(roll(q)&131071):a.eye;
        int angle=phi+i*256,rad=n==1?80:168;
        a.p=centre(s,place)+V{period(angle,rad),period(angle+256,rad)};
    }
}
HD void occlude(Lagoon& s,V p){
    int j=boxof(s,p),half=s.pitch/2;
    V d=p-centre(s,j);
    for(int k=0;k<4;k++){
        if(!pore(s,j,k))continue;
        int a=dot(d,cardinal(k))/256,h=ab(dot(d,cardinal((k+1)&3))/256);
        int blocked=pos(a-half+2*RAD)*pos(2*RAD-h)/(2*RAD);
        Basin& b=s.b[k<2?j:j+delta(k)];if(k&1)b.oy+=blocked;else b.ox+=blocked;
    }
}
HD void transfer(Basin& a,Basin& b,int g,int axis,int res,int species){
    int q=lo(a.water/6,hi(-b.water/6,(a.water+a.bed-b.water-b.bed)*pos(g)/res));
    a.dv-=q;b.dv+=q;
    if(axis){a.flux.y+=q;b.flux.y+=q;}else{a.flux.x+=q;b.flux.x+=q;}
    for(int i=0;i<species;i++){
        int diff=(a.c[i]-b.c[i])*pos(g)/512;
        int f=(q*(q>=0?a.c[i]:b.c[i])+diff)/1024;
        f=lo(a.m[i]/6,hi(-b.m[i]/6,f));
        a.dm[i]-=f;b.dm[i]+=f;
    }
}
HD void coast(Lagoon& s,Basin& b){
    int head=0,c=0;
    int phi=b.freq*s.clock+b.phase;
    int amp=b.freq?period(phi,9800)+period(2*phi+91,2000):0;
    if(b.kind<=2){
        head=b.kind==1?17600+(b.freq?period(phi,11000)+period(2*phi+91,2000):0):7000+amp;
        if(b.kind==1)c=b.freq?pos(period(phi+44,12000)-3600)*2:5900;
    }else{
        int rise=period(3*s.clock+s.phase1,2950)+period(7*s.clock+s.phase2,1370);
        head=b.kind<=4?37768+rise*2:(b.kind==5?31100+rise/2:6300-rise/2);
        if(b.kind<=4){
            int sign=2*(b.kind-3)-1,h=3*s.clock+s.shift+(sign==s.side?0:512);
            int lens=pos(period(h,900)+period(5*s.clock+s.season*4,260)-370);
            c=6+int(L(lens)*lens*s.rich/(sign==s.side?400000:8000000));
        }
    }
    int q=hi(-b.water/6,(head-b.water-b.bed)/8);
    b.dv+=q;s.boundaryV+=q;
    for(int k=0;k<s.species;k++){
        int f=hi(-b.m[k]/6,q*(q>0?(k==b.band?c:0):int(b.c[k]))/1024);
        if(f>0){
            assert(q>0 && b.kind==1 && k==b.band);
            // Finite stock with progressively slower release at low stock.
            f=lo(b.store,int(L(f)*b.store/(b.store+524288)));
            b.store-=f;
        }else if(f<0){
            assert(q<0 && (b.kind==1 || b.kind==2));
            if(b.kind==1)s.ventOut[k]-=f;
            else s.drainOut[k]-=f;
        }
        b.dm[k]+=f;s.boundaryM[k]+=f;
    }
}
HD void tide_step(Lagoon& s,bool open=true){
    for(int j=0;j<s.nodes;j++){
        Basin& b=s.b[j];b.dv=0;b.ox=b.oy=0;b.flux={};
        for(int k=0;k<s.species;k++)b.dm[k]=0;
    }
    for(int i=0;i<s.n;i++)if(s.a[i].e)occlude(s,s.a[i].p);
    for(int j=0;j<s.nodes;j++){
        Basin& b=s.b[j];
        if(b.rx)transfer(b,s.b[j+1],b.rx-b.ox,0,s.res,s.species);
        if(b.ry)transfer(b,s.b[j+7],b.ry-b.oy,1,s.res,s.species);
        if(open&&b.kind)coast(s,b);
    }
    for(int j=0;j<s.nodes;j++){
        Basin& b=s.b[j];b.water+=b.dv;
        for(int k=0;k<s.species;k++){b.m[k]+=b.dm[k];b.c[k]=density(b.m[k],b.water);}
    }
    s.clock++;s.photons+=0x9e3779b9U;
}
HD V velocity(const Basin& b){return limit(scale(b.flux,1,76),12);}
HD void see(const Lagoon& s,int id,Patch&,Sense& f){
    f={};f.noise=mix(s.photons+U(id)*0x723a91u);f.quantum=s.quantum;
    const Animal& a=s.a[id];int j=boxof(s,a.p),half=s.pitch/2;
    const Basin& b=s.b[j];V loc=a.p-centre(s,j),water=velocity(b);
    for(int k=0;k<4;k++){
        V e=cardinal(k);int w=pore(s,j,k),along=dot(loc,e)/256;
        int lateral=ab(dot(loc,cardinal((k+1)&3)))/256;
        int gap=pos(w-lateral),vis=lo(256,gap*256/half);
        int jj=gap?j+delta(k):j;
        int scatter=0;
        for(int i=0;i<S;i++){
            int m=i%3;
            int local=lo(32000,int(b.c[2*m])+b.c[2*m+1]),adj=lo(32000,int(s.b[jj].c[2*m])+s.b[jj].c[2*m+1]);
            int w_open=(vis*lo(256,pos(128+along*128/s.pitch)))/256;
            int flux=(local*(256-w_open)+adj*w_open)/256;
            int light=lo(1450,flux/6);
            f.x[i][2*k]=light;scatter+=light;
        }
        for(int i=0;i<S;i++)f.x[i][2*k]=(10*f.x[i][2*k]+scatter/2)/16;
        f.x[8][2*k]=bound(-dot(a.v-water,e)/40,1536);
        f.x[9][2*k]=bound(dot(a.force,e)/12-pos(along)*(256-vis)/256,1536);
    }
    for(int i=0;i<D;i++)for(int k=1;k<8;k+=2)f.x[i][k]=(f.x[i][k-1]+f.x[i][(k+1)&7])/2;
}
// Simultaneous normal impulses at corners. The two face contributions commute.
HD void confine(const Lagoon& s,Animal& a,int j){
    V d=a.p-centre(s,j),v=a.v;int half=s.pitch/2;
    for(int k=0;k<4;k++){
        V e=cardinal(k);int dist=half-dot(d,e)/256;
        if(dist>=RAD)continue;
        int gap=pore(s,j,k)-ab(dot(d,cardinal((k+1)&3))/256);
        if(gap>=RAD)continue;
        int J=pos(dot(v,e)/256)*320/256;V dv=scale(e,-J,256);
        a.p=a.p-scale(e,RAD-dist+1,256);a.v=a.v+dv;a.force=a.force+dv;
        impact(a,J);
    }
}
HD void uptake(Lagoon& s){
    // One relaxation per living seat, before forming any pool group.
    // Each species can add at most umax (1850) per tick: T*1850 fits int32.
    int active=0,site[4]={};
    for(int l=0;l<s.n;l++)if(s.a[l].e>0){
        active|=1<<l;
        site[l]=boxof(s,s.a[l].p);
        for(int k=0;k<S;k++)s.sat[l][k]=pos(s.sat[l][k]-48);
    }
    for(int i=0;i<s.n;i++){
        if(!(active&(1<<i)))continue;
        const int j=site[i];
        int members=0,count=0;
        for(int l=0;l<s.n;l++)if((active&(1<<l)) && site[l]==j){
            members|=1<<l;++count;
        }
        active&=~members;
        Basin& b=s.b[j];
        int total=0, gain[4]={},cost[4]={},mass[4]={},positive[4]={};
        for(int k=0;k<S;k++)total+=b.c[k];
        for(int k=0;k<S;k++){
            const int share=b.m[k]/count;
            int drawn=0;
            for(int l=0;l<s.n;l++)if(members&(1<<l)){
                const int take=lo(share,int(L(s.umax)*b.c[k]/(L(s.km)+total+s.sat[l][k])));
                s.sat[l][k]+=take;
                drawn+=take;mass[l]+=take;
                gain[l]+=take*pos(s.eps[k]);
                cost[l]+=take*pos(-s.eps[k]);
                positive[l]+=int(take>0 && s.eps[k]>0);
            }
            b.m[k]-=drawn;s.extracted[k]+=drawn;
            b.c[k]=density(b.m[k],b.water);
        }
        for(int l=0;l<s.n;l++)if(members&(1<<l)){
            Animal& z=s.a[l];
            z.e=pos(z.e+gain[l]-cost[l]);
            z.income+=gain[l];z.loss+=cost[l];z.absorbed+=mass[l];
            s.multi_pos_ticks[l]+=int(positive[l]>=2);
        }
    }
}
HD void advance(Lagoon& s,const V* u,const int* rent){
    tide_step(s);int before[4];
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];before[i]=a.e;if(!a.e)continue;
        a.aliveTicks++;int j=boxof(s,a.p);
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
        int ia=boxof(s,a.p),ib=boxof(s,b.p),r=hi(1,root(rr));V n=rr?scale(d,1024,r):V{};
        int z=pos(-dot(a.v-b.v,n)/1024)*5*a.mass*b.mass/(4*(a.mass+b.mass));
        V kick=scale(n,RAD-r/2+1,1024);
        a.p=a.p+kick;b.p=b.p-kick;
        a.v=a.v+scale(n,z/a.mass,1024);b.v=b.v-scale(n,z/b.mass,1024);
        a.force=a.force+scale(n,z/a.mass,1024);b.force=b.force-scale(n,z/b.mass,1024);
        impact(a,z/a.mass);impact(b,z/b.mass);confine(s,a,ia);confine(s,b,ib);
    }
    for(int i=0;i<s.n;i++)s.a[i].contacts=0;
    uptake(s);
    ledger13(s,false);
    for(int i=0;i<s.n;i++)s.a[i].flow=s.a[i].e-before[i];
}
}
