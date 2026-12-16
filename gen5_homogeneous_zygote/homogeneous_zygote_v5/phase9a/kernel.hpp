#pragma once
#include "terminal.hpp"
namespace tide {
// Four membrane compartments with individually signed synaptic contacts.
constexpr int CAP=256,M=4,A=4,FAN=16,O=4,LENGTH=96,RADIX=512;
constexpr int M_UNITS=16,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT_Q1=3,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=320,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoPrediction,NoLearnLoad,NoSignedEdges,StillCortex,FixedRoot};
struct Edge{I src,w,mu,trace,rw,rm; I sign[M],credit[M];};
struct Cell{
    I charge,next[M],s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no,ca_max,last_ca;
    Edge aff,out,in[FAN];
};
struct Pool{
    Junction root; U noise; V muscle_flicker;
    int stress,last,relief,approach;
    Cell z[CAP];Motor copy;U rng;int muscular;uint64_t sensory[3];
    int n,divisions,deaths,bonded,pruned,created,lost,frac,flow_ema,internal_cost,recycled;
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
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
HD void attach(Pool& p,Cell& c,int& bill,int stock,const Cell* mother=nullptr){
    if(!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
    if(!c.na&&stock>bill+4*TERMINAL){
        // Branches compete for free physical roots, not a colour or a cell ID.
        int start=roll(p.rng)%BUNDLES,id=-1,best=96;
        // Shorter roots have lower outgrowth cost. Most branches bud
        // alongside a parent unless crowded out by another afferent.
        int nearby=mother&&mother->na?mother->aff.src/16:-1;
        for(int i=0;i<D;i++){
            int family=(start/16+i)%D;
            U mask=(p.sensory[family/4]>>(16*(family%4)))&65535;
            int used=used_sites(mask);
            used=used*(family==nearby?2:5)+(family==nearby?0:1);
            if(mask!=65535u&&used<best){
                id=16*family+(start%16);best=used;
                if(!used)break;
            }
        }
        if(id>=0){
            while((p.sensory[id/64]>>(id%64))&1u)id=(id&~15)+((id+1)&15);
            c.aff={I(id)};c.na=4;
            if(id/16==nearby){
                c.aff.w=mother->aff.w;c.aff.mu=mother->aff.mu;
            }
            p.sensory[id/64]|=uint64_t(1)<<(id%64);
            p.created+=4;bill+=4*TERMINAL;
        }
    }
}
HD void germ(Pool& p,U key){
    innervate(p.root,key);p.noise=mix(key+93401u);p.muscle_flicker={};p.stress=p.last=p.relief=p.approach=0;
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; for(auto& bits:p.sensory)bits=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.internal_cost=p.recycled=0;p.flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit){
    int a=step+rest,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
// A joint presynaptic coincidence and a local signed eligibility. Drive,
// modulation and the delayed three-factor update are shared by all cables.
HD void send(Edge& e,const int8_t *g,const int* x,int post,int echo,int net,int local,int cut,int* a,int& m,int supply,const I* membrane){
    int common=lo(lo(x[0],x[1]),lo(x[2],x[3]));
    int mean=(x[0]+x[1]+x[2]+x[3])/4;
    if(cut!=Fixed){
        int teacher=bound(net+net*ab(net)/256,1536);
        int gate=(g[9]*local+g[10]*post+g[11]*echo)/2048;
        int factor=bound(((139+g[8]*3/5+gate)*teacher)/64,1536);
        int quiet=128+bound(g[12]+g[13]*ab(local)/1024,127);
        // Finite, diffusible teaching pulse: stronger traces capture a
        // greater fraction. Competition uses yesterday's ion pool only.
        int r=lo(1024,int(e.trace)*supply/1100);
        int share=r*r/1024;
        int eligible=share*share/1024;
        eligible=eligible*share/1024;
        // Both signs share a signed residual. No activity-dependent motor ceiling.
        int pulse_weight=factor*eligible*(163+g[14]/2);
        int dw=pos(pulse_weight)/100-pos(-pulse_weight)/32-quiet*e.w/32768;
        int dm=(g[15]*e.trace+g[16]*post)*teacher/64-quiet*e.mu/32768;
        e.w=accumulate(e.w,dw,e.rw,2950);
        e.mu=accumulate(e.mu,dm,e.rm,8192);
        // Rectification of AC activity keeps bipolar, mean-centred cables eligible.
        int rect=ab(x[0])+ab(x[1])+ab(x[2])+ab(x[3]);
        int co=lo(1024,pos(common/3+mean/3-pos(g[20])/4)+rect/512);
        // Modulators scale local calcium sensitivity. They cannot add
        // activity to a silent receptor or cancel the coincidence factor.
        int sens=69+bound(g[21]/6+(g[22]*mean+g[23]*post+
                         g[24]*echo+g[25]*local)/12288,39);
        int ca=lo(1024,co);
        int pulse=lo(1024,ca*sens/128+rect/784);
        int keep=142+bound(g[26],46);
        e.trace=ab(pulse)>=ab(e.trace)*keep/256?pulse:e.trace*keep/256;
    }
    int gain=bound(35+g[0]/6+e.w/16+(g[1]*mean+g[2]*post+g[3]*echo+
          g[4]*local+g[5]*ab(mean)+g[7]*common)/16384,144);
    gain-=lo(0,gain)/5;
    int mod=g[17]+e.mu/32+(g[18]*mean+g[19]*local)/1024;
    // Signed contact-specific sensitivity supplements the shared local
    // calcium pool. Opposing fibres can polarize independently.
    for(int k=0;k<M;k++){
        if(cut!=Fixed&&cut!=NoSignedEdges){
            int err=bound(net,1024);
            int delta=e.credit[k]*err*(128+g[82])/2097152;
            e.sign[k]=bound(e.sign[k]*511/512+delta,3072);
            int pre=bound(x[k],2048);
            int d=bound(int(membrane[k])-mean+local/4,2048);
            int z=pre*d/4096;
            e.credit[k]=bound((e.credit[k]*(80+g[83]/4)+z*64)/128,2048);
        }
        a[k]+=(gain+e.sign[k]/28)*x[k];
    }
    m+=(mod*mean+g[27]*post+g[28]*echo+g[29]*local)*(cut!=NoMod);
}
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    c.charge=bound(c.charge*(96+g[90]/8)/256+net,2048);
    net=c.charge;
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
        send(c.aff,g,x,c.activity,echo,net,c.dend,cut,a,m,(1<<20)/(c.last_ca+40),c.s);c.ca_max=hi(c.ca_max,c.aff.trace);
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
        int post=(c.s[0]+c.s[1]+c.s[2]+c.s[3])/4;
        for(int k=0;k<M;k++){
            int driving=pre.s[k]-ref;
            int junction=driving-(c.s[k]-post);
            int sensitive=lo(172,ab(junction)*(134+g[91]/8)/(103+ab(junction)));
            x[k]=driving*(21+sensitive)/114;
        }
        send(e,g,x,c.activity,echo,net,c.dend,cut,a,m,(1<<20)/(c.last_ca+40),c.s);c.ca_max=hi(c.ca_max,e.trace);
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
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory[a.aff.src/64]&=~(uint64_t(1)<<(a.aff.src%64));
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
    return p.frac+8*CELL_RENT_Q1*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*(p.bonded-p.pruned);
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};p.divisions++;bill+=SPLIT;
    int dv=1+ab(int(g[60]));
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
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
    if(p.muscular<M_UNITS && int(draw>>16)<q*q*q/256)
        terminal(p,t,bill);
    if(int(draw&127)<124+g[66]/4)h=choice;
    if(p.z[h].degree<FAN){
        Cell& b=p.z[h];b.in[b.degree++]={I(j)};p.bonded++;bill+=AXON;
    }
    if((h!=i&&g[67]>56)||g[67]>52||p.z[h].degree==FAN){
        t.in[t.degree++]={I(i)};p.bonded++;bill+=AXON;
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int net,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];U draw=roll(p.rng);
        // Synthesis competes for finite cytoplasmic substrate. Density
        // acts continuously, independently of socket inventory and capacity.
        int pressure=(14+g[49]/110)*root(64*p.n)/8+sq(p.n)/133;
        int enzyme=g[48]/92+24;
        int ca=sq(c.last_ca)/1024;
        int drive=enzyme-pressure-pos(-level)/42+(420+g[51]/9)*sq(ca)/(sq(10)+sq(ca))+(404+g[52]/10)*pos(level)/1024+(g[50]*c.activity+g[51]*net+
                g[52]*level+g[53]*c.noise)/16384;
        int energy=pos(stock-bill);
        constexpr int FLOOR=BIRTH*18/100;
        int anabolic=lo(1024,pos(energy-FLOOR)/4);
        int fuel=pos(drive)*anabolic/1024;
        int divide=34*fuel/(34+fuel);
        int die=g[54]/25+(g[55]*c.activity+g[56]*c.dend+g[57]*net+g[58]*level+g[59]*c.noise)/4096;
        // Stored biomass can be reclaimed once, at a loss. A deficit raises
        // the smooth catabolic hazard without looking at external habitat.
        int deficit=lo(1350,pos((FLOOR-energy)/132)+pos(BIRTH-energy)/(770+lo(c.last_ca,1000)*125));
        die=pos(die)/4+lo(65535,deficit*deficit/5)*(256+g[54])/256*root(p.n)*2/(4+c.activity/480);
        if(p.n>1 && int(draw&65535u)<die){
            if(!c.no){bill-=SPLIT/2;p.recycled++;}
            remove_cell(p,i);continue;
        }
        if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<(232+pos(enzyme)*5)*divide)
            divide_cell(p,c,i,bill,stock,g);
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=roll(p.rng)%c.degree;--c.degree;c.in[l]=c.in[c.degree];p.pruned++;
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&c.degree<FAN&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok){c.in[c.degree++]={I(j)};p.bonded++;bill+=AXON;}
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
    int event=bound(de+p.internal_cost-p.flow_ema/32,2048),n=p.n,echo=0;
    int net=event*64/(64+sq(sq(lo(p.stress,1200))/5700));
    p.flow_ema+=bound(event,36);
    int level=lo(1250,root(lo(6000000,pos(stock-BIRTH))*2))-lo(1024,pos(BIRTH-stock)/115);
    int sum[M]={},avg[M]={},rates[M]={};
        for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/16;p.frac=cost%16;
    // All voltage differences are evaluated on the same presynaptic snapshot.
    for(int i=n-1;i>=0;i--){
        integrate(p.z[i],g,p,f,net,cut==StillCortex?Fixed:cut,p.z[i].next,echo,level,wire);
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=p.z[i].next[k];rates[k]+=p.z[i].alpha[k];}
    }
    U release=roll(p.noise);
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];int x[M];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.next[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
            x[k]=c.s[k];
        }
        if(c.no){
            int a[M]={},m=0;
            int ref=(x[0]+x[1]+x[2]+x[3])/4;
            for(int k=0;k<M;k++)x[k]-=ref;
            send(c.out,g,x,c.activity,echo,net,c.dend,cut==StillCortex?Fixed:cut,a,m,(1<<20)/(c.last_ca+40),c.s);c.ca_max=hi(c.ca_max,c.out.trace);
            for(int k=0;k<M;k++){
                int j=c.quad[k];j=wire?wire->out[j]:j;
                // Stochastic vesicle release is independent at each live endplate.
                // Vesicle count is Poisson with mean 3/8 and mean-field gain one.
                int packet=sample_flux(48,mix(release+41u*i+U(k)),7)*8/3;
                sum[j]+=int(L(a[k])*packet/128)+m*g[78]/128;
            }
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=(sum[k]/hi(1,p.muscular))*(224+g[77])/3072+p.copy.lane[k]*g[79]/256;
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,405+g[6]/3);
    // An instantaneous vector transfer, with a lifelong genetic force limit.
    const int scale0=hi(lim,root(s2+sq(780)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes tissue drain from the external teaching flux.
    
    develop(p,g,cap,net,stock,level,bill);
    p.internal_cost=bill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}
