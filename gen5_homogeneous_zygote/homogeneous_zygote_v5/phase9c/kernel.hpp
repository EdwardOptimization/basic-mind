#pragma once
#include "base.hpp"
namespace tide {
// A common cell in each build. No state outside the cellular tissue.
#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,M=4,A=4,FAN=16,O=4,LENGTH=80,RADIX=512;
constexpr int M_UNITS=4,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT=1,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=10,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoAssoc,NoValue};
struct Edge{I src,w,mu,trace,rw,rm;
#if UNTIED
    I weight[16],elig[16],rem[16];
#endif
};
struct Cell{
    I s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no,ca_max,last_ca;
    Edge aff,out,in[FAN];
    int flow_ema,synthesis,net;
#if UNTIED
    I ac[4],bout[4],mus[4],recent[4],pre[4];
    U oscillator;
#endif
};
struct Pool{
    Cell z[CAP];Motor copy;U rng;int muscular;U sensory;
    int n,divisions,deaths,bonded,pruned,created,lost,frac,recycled;
};
HD int squash(int x){return bound(x,1024);}
HD int receptor(const Cell& c,int k){
    return (c.aff.src/16)*K+16*c.quad[k]+(c.aff.src&15);
}
HD int used_sites(unsigned n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
#if UNTIED
// Neurite azimuths are local anatomical addresses. No polar alignment
// exists at the muscle synapse, whose 16 contacts all start at zero.
HD void appose(Edge& e,const I* into,const I* from){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        // Signed dendritic overlap on independently shuffled local membranes.
        // The efferent plate never calls appose. No inherited sensory-motor map.
        V a=cardinal(into[i]), b=cardinal(from?from[j]:j);
        e.weight[4*i+j]=I(dot(a,b)/512);
    }
}
#endif
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};
    p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
// 10 primary roots and six independent repeated apertures. Physical root
// numbers are local addresses of the original 8C receptor transducer.
HD int slot(int ix){return ix/16+D*((ix&15)!=0);}
HD int aperture(int id){return id<D?id*16:(id-D)*16+8;}
HD void attach(Pool& p,Cell& c,int& bill,int stock,const Cell* mother=nullptr){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%D,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=j<D?(start+j)%D:D+(start+j-D)%(BUNDLES-D);
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
#if UNTIED
            appose(c.aff,c.quad,nullptr);
#endif
            if(mother&&mother->na&&c.aff.src/16==mother->aff.src/16){
                c.aff.w=mother->aff.w;c.aff.mu=mother->aff.mu;
            }
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(c.na&&!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
HD void germ(Pool& p,U key){
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; p.sensory=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.recycled=0;p.z[0].flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    #if UNTIED
    p.z[0].oscillator=mix(key^1737);
#endif
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit){
    int a=step+rest,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
#if UNTIED
// Each cell has homologous electrical and ligand-mediated currents.
// Local contact matrices are indexed post x pre. A signed, sub-LSB
// update includes a two-factor residual and a chemical eligibility term.
HD void contacts(Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int step=rate*1048576/(65536+total);
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        drive[i]+=a/256;ac[i]+=y/256;
        if(cut==Fixed)continue;
        int err=bound(int(post[i])-y/256,1024);
        for(int j=0;j<4;j++){
            int b=i*4+j;
            int corr=bound(x[j]*int(post[i])/1024,1024);
            int plastic=cut==NoValue?0:(int(e.elig[b])*chem)/256;
            int residual=cut==NoAssoc?0:int(L(err)*aff[j]*step/4096);
            e.weight[b]=accumulate(e.weight[b],residual+plastic,e.rem[b],352);
            e.elig[b]=bound((e.elig[b]*(208+g[26]/10)+corr*48)/256,2048);
        }
    }
}
// Somatic electrotonic integration of neighbouring signals only.
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net*ab(net)/128,1536);
    int chem=teacher*(128+g[15])/98304;
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],mn=4096,mx=-4096,dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            mn=lo(mn,v[j]);mx=hi(mx,v[j]);dc+=v[j];
        }
        dc/=4;
        int common=lo(1536,pos(dc)+pos(mn)/4);
        if(cut!=Fixed&&cut!=NoValue){
            int fraction=lo(1024,e.trace*1024/(c.last_ca+3));
            int square=fraction*fraction/1024;
            int use=square*square/1024;
            use=use*use/1024;use=use*use/1024;
            e.w=accumulate(e.w,teacher*use*(160+g[8])/115-e.w/512,e.rw,4096);
            e.trace=hi(common,e.trace*(180+g[26]/4)/256);
        }
        c.ca_max=hi(c.ca_max,e.trace);
        // Bipolar membrane conductances distinguish AC from common illumination.
        int bipolar=lo(pos(-mn),pos(mx));
        int val=lo(480,hi(-196,44+g[0]/4+e.w/5));
        int contrast=(common+16)*256/(c.last_ca+17);
        val=int((L(val)*lo(330,contrast)*lo(330,contrast))/65536);
        
        int bright=lo(1536,pos(mx)+common);
        int response=lo(512,(bright+224)*(142+g[3]/2)/224);
        for(int j=0;j<4;j++){
            int h=(v[j]-v[(j+2)&3])/2;
            r[j]=bound((-h)*bipolar/(bipolar+22),700);
            x[j]=bound(int((L(h)*val*response/26700)*5/(5+bipolar)),16000);
        }
        contacts(e,x,r,c.s,a,ac,g,chem,1,cut);
    }
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        contacts(e,x,r,c.s,z,ac,g,chem,1,cut);
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=113+g[30]/2+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+h*h/128;
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
// Motor re-afference: the post trace belongs to this same neuromuscular
// junction. It is not broadcast. Spontaneous currents subside with shunting.
HD void contract(Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){
        r[i]=c.ac[i];x[i]=c.s[i];
    }
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024; int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    contacts(c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16])/245760,rate,cut);
    if(!c.bout[0]&&!c.bout[1]){
        U u=roll(c.oscillator);c.bout[0]=I(int(u%511)-255);c.bout[1]=I(int((u>>10)%511)-255);
    }
    int b=24+g[10]/16;
    int xx=c.bout[0]*256-c.bout[1]*b,yy=c.bout[1]*256+c.bout[0]*b;
    int rr=hi(1,root(sq(xx/8)+sq(yy/8)));
    c.bout[0]=xx*32/rr;c.bout[1]=yy*32/rr;
    c.bout[2]=-c.bout[0];c.bout[3]=-c.bout[1];
    int shunt=64*1024/(64+sq(lo(scale,1000)));
    for(int k=0;k<4;k++){
        int v=c.bout[k]*shunt/512+int(L(a[k])*(1150+4*g[77])*sq(lo(scale,1000))/(98*(1600+sq(lo(scale,1000)))));
        c.mus[k]=bound(v,26000);
    }
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k;
        int v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}

#else
// A joint presynaptic coincidence and a local signed eligibility. Drive,
// modulation and the delayed three-factor update are shared by all cables.
HD void send(Edge& e,const int8_t *g,const int* x,int post,int echo,int net,int local,int cut,int* a,int& m,int supply,const I* membrane){
    int common=lo(lo(x[0],x[1]),lo(x[2],x[3]));
    int mean=(x[0]+x[1]+x[2]+x[3])/4;
    if(cut!=Fixed){
        int teacher=bound(net+net*ab(net)/256,1536);
        int gate=(g[9]*local+g[10]*post+g[11]*echo)/2048;
        int factor=bound(((133+g[8]+gate)*teacher)/64,1536);
        int quiet=128+bound(g[12]+g[13]*ab(local)/1024,127);
        // Finite, diffusible teaching pulse: stronger traces capture a
        // greater fraction. Competition uses yesterday's ion pool only.
        int r=lo(1024,int(e.trace)*supply/1024);
        int share=r*r/1024;
        int eligible=share*share/1024;
        // Both signs share a signed residual. No activity-dependent motor ceiling.
        int pulse_weight=factor*eligible*(182+g[14]);
        int dw=pos(pulse_weight)/105-pos(-pulse_weight)/68-quiet*e.w/32768;
        int dm=(g[15]*e.trace+g[16]*post)*teacher/64-quiet*e.mu/32768;
        e.w=accumulate(e.w,dw,e.rw,2950);
        e.mu=accumulate(e.mu,dm,e.rm,8192);
        // Rectification of AC activity keeps bipolar, mean-centred cables eligible.
        int rect=ab(x[0])+ab(x[1])+ab(x[2])+ab(x[3]);
        int co=lo(1024,pos(common/3+mean/3-pos(g[20])/4)+rect/512);
        // Modulators scale local calcium sensitivity. They cannot add
        // activity to a silent receptor or cancel the coincidence factor.
        int sens=128+bound(g[21]+(g[22]*mean+g[23]*post+
                         g[24]*echo+g[25]*local)/4096,127);
        int ca=lo(1024,co);
        int pulse=lo(1024,ca*sens/128+rect/384);
        int keep=131+bound(g[26],48);
        e.trace=ab(pulse)>=ab(e.trace)*keep/256?pulse:e.trace*keep/256;
    }
    int gain=bound(35+g[0]/6+e.w/16+(g[1]*mean+g[2]*post+g[3]*echo+
          g[4]*local+g[5]*ab(mean)+g[7]*common)/16384,144);
    gain-=lo(0,gain)/5;
    int mod=g[17]+e.mu/32+(g[18]*mean+g[19]*local)/1024;
    for(int k=0;k<M;k++)a[k]+=gain*x[k];
    m+=(mod*mean+g[27]*post+g[28]*echo+g[29]*local)*(cut!=NoMod);
}
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},m=0;
    if(c.na){
        int v[M],x[M];
        for(int j=0;j<M;j++){
            v[c.quad[j]]=channel(f,receptor(c,j),wire);
        }
        int mn=lo(lo(v[0],v[1]),lo(v[2],v[3]));
        int shunt=128+bound((g[63]-110)*pos(-mn)/16,127);
        for(int j=0;j<M;j++){
            int q=c.quad[j];
            int input=v[q];
            x[j]=input*shunt/128; x[j]=x[j]*(128+lo(256,pos(mn)))/187;
        }
        send(c.aff,g,x,c.activity,echo,net,c.dend,cut,a,m,(1<<20)/(c.last_ca+17),c.s);c.ca_max=hi(c.ca_max,c.aff.trace);
        int off=c.aff.src&7;
        if(off){
            int q[M];for(int k=0;k<M;k++)q[c.quad[k]]=a[k];
            for(int k=0;k<M;k++)a[k]=(a[k]*(20-off)+q[(c.quad[k]+3)%4]*2*off)/20;
        }
    }
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge &e=c.in[j];int x[M];
        const Cell& pre=p.z[e.src];
        // Differential voltage across neurites rejects the resting common mode.
        int ref=(pre.s[0]+pre.s[1]+pre.s[2]+pre.s[3])/4;
        for(int k=0;k<M;k++)x[k]=pre.s[k]-ref;
        send(e,g,x,c.activity,echo,net,c.dend,cut,a,m,(1<<20)/(c.last_ca+17),c.s);c.ca_max=hi(c.ca_max,e.trace);
    }
    int exc=0,mean=(c.s[0]+c.s[1]+c.s[2]+c.s[3])/4;
    int div=45+((132+g[62])*degree)/68;
    int y=bound(m/div,2048);
    for(int k=0;k<M;k++){
        int z=c.s[k],x=bound((a[k]-(a[0]+a[1]+a[2]+a[3])/4)/div,4096);
        int raw=85+g[30]+(g[31]*z+g[32]*x+g[33]*y+g[34]*c.noise+
                g[35]*net+g[36]*c.dend+g[37]*ab(x-z)+g[64]*level)/128;
        int u=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+u*u/128;
        int r=((201+g[38])*x+g[39]*z+g[40]*y+g[41]*net+g[42]*c.noise+
               g[43]*ab(x)+g[44]*mean+g[65]*level)/128;
        int cand=bound(r+g[45]*bound(x*y/1024,4096)/128+g[46]*pos(r)/128+g[47]*2,2048);
        int dx=(cand-z)*c.alpha[k]+c.carry[k];
        next[k]=z+dx/RADIX;c.carry[k]=dx%RADIX;
        exc+=ab(next[k]);
    }
    c.dend=y;c.activity=exc/M;
}
#endif
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory&=~(1u<<slot(a.aff.src));
    if(a.no)--p.muscular;
    int top=--p.n;p.deaths++;p.pruned+=a.degree;p.lost+=a.na+a.no;
    if(i!=top)a=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.in[l].src==i){
                --c.degree;c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.in[l].src==top)c.in[l].src=i;
        }
    }
}
HD int peripheral(const Pool& p){return 8+p.created-p.lost;}
HD int upkeep(const Pool& p){
    return p.frac+CELL_RENT*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*4*(p.bonded-p.pruned);
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};t.flow_ema=c.flow_ema;p.divisions++;bill+=SPLIT;
    int dv=1+ab(int(g[60]));
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
    #if UNTIED
    t.oscillator=mix(p.rng);
    U w=t.oscillator;
    for(int k=0;k<M;k++){
        int j=roll(w)%(k+1);t.quad[k]=t.quad[j];t.quad[j]=I(k);
    }
#endif
    attach(p,t,bill,stock,&c);
    // Membrane apposition competes with axonal attraction to a free
    // dendrite at a peripheral neuromuscular junction.
    // Mechanical tension on terminal dendrites recruits another
    // endplate probabilistically. Free endplates are a finite resource.
    int h=i,low=FAN,choice=i,best=FAN*FAN+FAN+1;
    // Like afferents compete for dendritic membrane in the local fan.
    for(int l=0;l<j;l++)if(p.z[l].no){
        const Cell& f=p.z[l];low=lo(low,f.degree);
        if(f.degree<FAN){
            int share=f.na&&t.na&&f.aff.src/16==t.aff.src/16;
            for(int k=0;k<f.degree;k++){
                const Cell& d=p.z[f.in[k].src];
                share+=d.na&&t.na&&d.aff.src/16==t.aff.src/16;
            }
            int cost=f.degree+5*share;
            if(cost<best){choice=l;best=cost;}
        }
    }
    U draw=roll(p.rng);
    int q=sq(low);
    if(t.na && p.muscular<M_UNITS && int(draw>>16)<q*q*q/(UNTIED?16384:128))
        terminal(p,t,bill);
    if(int(draw&127)<(UNTIED?129:124)+g[66]/4)h=choice;
    if(p.z[h].degree<FAN){
        Cell& b=p.z[h];b.in[b.degree++]={I(j)};
#if UNTIED
        appose(b.in[b.degree-1],b.quad,t.quad);
#endif
        p.bonded++;bill+=AXON;
    }
    if((h!=i&&g[67]>56)||g[67]>52||p.z[h].degree==FAN){
        t.in[t.degree++]={I(i)};
#if UNTIED
        appose(t.in[t.degree-1],t.quad,c.quad);
#endif
        p.bonded++;bill+=AXON;
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];int net=c.net;U draw=roll(p.rng);
#if UNTIED
        // Usable chemical potential per unit of membrane and translation
        // machinery. Demand is intensive; no preferred number of cells.
        int energy=pos(stock-bill);
        int energy_density=pos(energy-BIRTH)/(1+(upkeep(p)-p.frac)/4);
        int strain=pos(BIRTH-energy)/32;
        int enzyme=lo(96,40+g[48]/6+g[51]*c.last_ca/4096);
        int basal=lo(1024,pos(energy-BIRTH+1130)+lo(600,3*c.last_ca)*10/(10+strain));
        int fuel=lo(1024,basal+lo(1620,energy_density)*(148+g[52])/128);
        int divide=lo(92,pos(enzyme+g[49]/8+g[50]*c.activity/4096))*fuel/256;
        int deficit=lo(1024,strain);
        int die=lo(8000,pos(deficit-50)*(245+g[54])/(17+c.last_ca*440))+pos(g[55]*c.activity+g[56]*c.dend+g[57]*net)/8192;
#else
        // Synthesis competes for finite cytoplasmic substrate. Density
        // acts continuously, independently of socket inventory and capacity.
        int pressure=(15+g[49]/46)*root(64*p.n)/8;
        int enzyme=g[48]/24+49;
        int drive=enzyme-pressure-pos(-level)/26+(295+g[51]/6)*sq(c.last_ca)/(sq(271)+sq(c.last_ca))+(154+g[52]/5)*pos(level)/1024+(g[50]*c.activity+g[51]*net+
                g[52]*level+g[53]*c.noise)/4096;
        int energy=pos(stock-bill);
        constexpr int FLOOR=BIRTH*39/100;
        int anabolic=lo(1024,pos(energy-FLOOR)/4);
        int fuel=pos(drive)*anabolic/1024;
        int divide=7*fuel/(7+fuel);
        int die=g[54]/25+(g[55]*c.activity+g[56]*c.dend+g[57]*net+g[58]*level+g[59]*c.noise)/4096;
        // Stored biomass can be reclaimed once, at a loss. A deficit raises
        // the smooth catabolic hazard without looking at external habitat.
        int deficit=pos((FLOOR-energy)/32)+pos(BIRTH-energy)*2/(256+c.last_ca*16);
        die=pos(die)/4+deficit*deficit/10*(256+g[54])/256*root(p.n)*128/(768+c.activity);
#endif
        if(p.n>1 && int(draw&65535u)<die){
            if(!c.no){bill-=SPLIT/2;p.recycled++;}
            remove_cell(p,i);continue;
        }
        if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<
#if UNTIED
            131*divide
#else
            (232+pos(enzyme)*5)*divide
#endif
        )
            divide_cell(p,c,i,bill,stock,g);
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=roll(p.rng)%c.degree;--c.degree;c.in[l]=c.in[c.degree];p.pruned++;
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&c.degree<FAN&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok){c.in[c.degree++]={I(j)};
#if UNTIED
                appose(c.in[c.degree-1],c.quad,p.z[j].quad);
#endif
                p.bonded++;bill+=AXON;}
        }
    }
    if((p.deaths!=prior_deaths||!p.muscular)&&peripheral(p)<ROOTS)
        for(int j=0;j<p.n&&peripheral(p)<ROOTS;j++)
            if(p.z[j].na<A||p.z[j].no<O)attach(p,p.z[j],bill,stock);
}
HD void synchronize(Pool& p){
    if(p.n>1){
        int total=0,local=0,coord[M]={},rate[M]={},fraction[M]={};
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            coord[k]+=p.z[i].s[k];rate[k]+=p.z[i].alpha[k];fraction[k]+=p.z[i].carry[k];
        }
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            c.s[k]=coord[k]/p.n;c.alpha[k]=rate[k]/p.n;c.carry[k]=fraction[k]/p.n;
        }
    }
}
// Two synchronous electrotonic hops on the existing contacts only.
// A directed dendrite carries chemical drive and an adjacent reciprocal
// electrical junction. No network aggregate, no persistent recycled peak.
HD void exchange(Pool& p,int cut){
    for(int i=0;i<p.n;i++)p.z[i].last_ca=p.z[i].ca_max;
    if(cut!=Isolate && p.n>1){
        for(int i=0;i<p.n;i++){
            Cell& c=p.z[i];
            for(int j=0;j<c.degree;j++){
                Cell& d=p.z[c.in[j].src];
                c.last_ca=hi(c.last_ca,d.ca_max);
                d.last_ca=hi(d.last_ca,c.ca_max);
            }
        }
        for(int i=0;i<p.n;i++){
            Cell& c=p.z[i];
            for(int j=0;j<c.degree;j++){
                Cell& d=p.z[c.in[j].src];
                c.ca_max=hi(c.ca_max,d.last_ca);
                d.ca_max=hi(d.ca_max,c.last_ca);
            }
        }
    }
    for(int i=0;i<p.n;i++){
        Cell& c=p.z[i];c.last_ca=c.ca_max;c.ca_max=0;
    }
}
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    exchange(p,cut);
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,128);
        integrate(p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];int x[M];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
            x[k]=c.s[k];
        }
        if(c.no){
#if UNTIED
            contract(c,g,cut,sum,wire);
#else
            int a[M]={},m=0;
            int ref=(x[0]+x[1]+x[2]+x[3])/4;
            for(int k=0;k<M;k++)x[k]-=ref;
            send(c.out,g,x,c.activity,echo,c.net,c.dend,cut,a,m,(1<<20)/(c.last_ca+17),c.s);c.ca_max=hi(c.ca_max,c.out.trace);
            for(int k=0;k<M;k++){
                int j=c.quad[k];j=wire?wire->out[j]:j;
                sum[j]+=a[k]+m*g[78]/128;
            }
#endif
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        #if UNTIED
        sum[k]=sum[k]/hi(1,p.muscular);
#else
        sum[k]=(sum[k]/hi(1,p.muscular))*(224+g[77])/3072+p.copy.lane[k]*g[79]/256;
#endif
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    #if UNTIED
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
#else
    const int lim=lo(416,405+g[6]/3);
    // An instantaneous vector transfer, with a lifelong genetic force limit.
    const int scale0=hi(lim,root(s2+sq(780)));
#endif
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}
