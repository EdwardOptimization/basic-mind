#pragma once
// Integer-only shared developmental operator. No simulator headers.
// Every sampled value is in [-1024,1024]. Edge components are Q18 and Q16.
#ifdef __CUDACC__
#define ZF __host__ __device__ __forceinline__
#else
#define ZF inline
#endif
namespace germ {
using U = unsigned int;
using B = unsigned char;
constexpr int K=16, CAP=8, ONE=1024;
enum Cut {Intact=0, Single=1, Pooled=2, Fixed=3};
struct DNA {
    B byte[16];
    ZF int operator[](int j) const { return int((byte[j/2] >> (4*(j&1))) & 15)-8; }
};
static_assert(sizeof(DNA)==16);
ZF U mix(U a) {
    a ^= a >> 16; a *= 0x7feb352du; a ^= a >> 15;
    a *= 0x846ca68bu; return a ^ (a >> 16);
}
ZF int absq(int x){return x<0?-x:x;}
ZF int clip(int x,int lo,int hi){return x<lo?lo:(x>hi?hi:x);}
ZF int unit(int x){return clip(x,-ONE,ONE);}
ZF int dev(U r){return int(r>>21)-1024;}
struct Port {
    U key;
    int polarity;
};
struct Cell {
    int s[K];
    U key;
    int activity;
    int mean;
};
struct Bundle {
    int w[K], e[K];
    int on;
    ZF void clear() {
        on=0;
        for(int d=0;d<K;++d) w[d]=e[d]=0;
    }
    ZF void birth(U seed,int flip,const DNA &g) {
        on=1;
        for (int d=0;d<K;++d){
            w[d]=flip*dev(mix(seed+0xb5297a4du*(d+1)))*(g[17]+8)*3;
            e[d]=0;
        }
    }
    // One topology process for every ordered pair, including peripheral edges.
    ZF int edit(U src,U dst,int flip,int a,int b,int newborn,U step,const DNA &g){
        U key=mix(src+0xe7037ed1u*dst+step);
        int evidence=(a+b-512)*g[27]/32;
        if(!on){
            int drive=clip((g[26]+8)*17+evidence,0,256);
            if(int(key&255)<drive && (newborn || int(key>>24)<(g[29]+8)*12)){
                birth(key,flip,g); return 1;
            }
        } else if(int(key&1023)<clip(g[28]*9-evidence,0,240)){
            on=0; return -1;
        }
        return 0;
    }
    ZF int send(int x,int d) const {return x*(w[d]/256)/1024;}
    // All scalar contacts see the same signed pre, post, innovation, and interoception.
    ZF void local(int d,int pre,int post,int noise,int benefit,const DNA &g){
        int v=w[d], q=v/256;
        int drive=clip(noise+post*g[14]/8-q*pre/1024*(g[15]+8)/16,-1024,1024);
        int h=e[d]*((g[13]+8)*16)/256+pre*drive/16;
        e[d]=h;
        int mod=clip(benefit*2-g[19]*4,-256,256);
        int update=h*mod/16384*g[16];
        w[d]=clip(v+update-v*((g[18]+8)*(g[18]+8))/32768,-262144,262144);
    }
};
struct Work {
    int msg[CAP][K], next[CAP][K], rate[CAP][K], shock[CAP][K];
};
struct Bill {
    int born, lost, wired, shed;
    ZF int tax(int n,int edges) const {
        // Q8 calories. Scalar receptor rent is summed over each bundle.
        return 3*n+edges+born*320+wired*20;
    }
};
template<int NS,int NA> struct Body {
    Cell cells[CAP];
    Bundle input[CAP][NS], inner[CAP][CAP], output[CAP][NA];
    Port receptor[NS], terminal[NA];
    int command[NA], pulse[NA];
    U clock, nonce;
    int n, ns, na, edges, feeling;
    ZF void birth(int sensors,int actions,U random) {
        ns=sensors; na=actions; n=1; clock=0; nonce=random; edges=0; feeling=0;
        for(int i=0;i<CAP;++i) {
            cells[i].key=0; cells[i].mean=cells[i].activity=0;
            for(int j=0;j<K;++j) cells[i].s[j]=0;
            for(int j=0;j<CAP;++j) inner[i][j].clear();
            for(int j=0;j<ns;++j) input[i][j].clear();
            for(int j=0;j<na;++j) output[i][j].clear();
        }
        cells[0].key=mix(random)|1u;
        for(int j=0;j<ns;++j) receptor[j]={mix(random+0x93984du*(1+j)),1};
        for(int j=0;j<na;++j){
            terminal[j]={mix(random+0x2613f13u*(1+j)),1};
            command[j]=pulse[j]=0;
        }
    }
    ZF void remove(int i,Bill &bill){
        for(int j=0;j<ns;++j){ bill.shed+=input[i][j].on; input[i][j].on=0; }
        for(int j=0;j<na;++j){ bill.shed+=output[i][j].on; output[i][j].on=0; }
        for(int j=0;j<CAP;++j){
            bill.shed+=inner[i][j].on+inner[j][i].on;
            inner[i][j].on=inner[j][i].on=0;
        }
        cells[i].key=0; --n; ++bill.lost;
    }
    ZF void cycle(const DNA &g,Cut cut,const int *signal,U moment,Bill &bill){
        U fresh=clock==0 ? 1u : 0u;
        U mature=0;
        for(int i=0;i<CAP;++i) mature|=U(cells[i].key!=0)<<i;
        for(int i=0;i<CAP;++i) if((mature>>i & 1u) && !(fresh>>i & 1u)){
            Cell &q=cells[i]; U r=mix(q.key+moment);
            int pressure=g[20]*12+g[21]*q.activity/32+g[22]*feeling/16+g[23]*q.mean/32;
            int withdrawal=g[24]*6+g[25]*(q.activity-256)/48-g[31]*feeling/24;
            if(n>1 && int(r>>19)<withdrawal){ remove(i,bill); continue; }
            if(cut!=Single && n<CAP && int(r&4095)<pressure){
                int j=0; while(cells[j].key) ++j;
                Cell &kid=cells[j];
                kid.key=mix(r+0xb62f1f5du)|1u;
                kid.activity=q.activity; kid.mean=q.mean;
                for(int d=0;d<K;++d){
                    int h=dev(mix(kid.key+d))*(g[30]+9)/256;
                    kid.s[d]=unit(q.s[d]+h); q.s[d]=unit(q.s[d]-h);
                }
                fresh|=1u<<j; ++n; ++bill.born;
            }
        }
        for(int i=0;i<CAP;++i) if(cells[i].key){
            Cell &q=cells[i]; int start=(fresh>>i)&1;
            int turn=int(mix(moment^q.key)&15)==0;
            if(start || turn){
                for(int j=0;j<ns;++j){
                    Port p=receptor[j];
                    int m=input[i][j].edit(p.key,q.key,p.polarity,absq(signal[j]),q.activity,start,moment,g);
                    bill.wired+=int(m>0); bill.shed+=int(m<0);
                }
                for(int j=0;j<na;++j){
                    Port p=terminal[j];
                    int m=output[i][j].edit(q.key,p.key,p.polarity,q.activity,absq(command[j]),start,moment,g);
                    bill.wired+=int(m>0); bill.shed+=int(m<0);
                }
            }
            for(int j=0;j<CAP;++j) if(j!=i && cells[j].key){
                int birthpair=start|((fresh>>j)&1);
                if(birthpair || turn){
                    int m=inner[i][j].edit(cells[j].key,q.key,1,cells[j].activity,q.activity,birthpair,moment,g);
                    bill.wired+=int(m>0); bill.shed+=int(m<0);
                }
            }
        }
        edges+=bill.wired-bill.shed;
    }
    ZF void pool(Work &w,int gate){
        for(int d=0;d<K;++d){
            int t=0;
            for(int i=0;i<CAP;++i) if(cells[i].key) t+=gate?w.rate[i][d]:w.next[i][d];
            for(int i=0;i<CAP;++i) if(cells[i].key) (gate?w.rate[i][d]:w.next[i][d])=t/n;
        }
    }
    ZF Bill act(const DNA &g,Cut cut,const int *signal,Work &w){
        U moment=mix(nonce+clock*0x8193e55du);
        Bill bill={0,0,0,0};
        cycle(g,cut,signal,moment,bill);
        int scale=(g[10]+8)*42;
        for(int i=0;i<CAP;++i) if(cells[i].key){
            Cell &q=cells[i];
            for(int d=0;d<K;++d) w.msg[i][d]=0;
            for(int j=0;j<ns;++j) if(input[i][j].on)
                for(int d=0;d<K;++d) w.msg[i][d]+=input[i][j].send(signal[j],d);
            for(int j=0;j<CAP;++j) if(inner[i][j].on)
                for(int d=0;d<K;++d) w.msg[i][d]+=inner[i][j].send(cells[j].s[d],d);
            for(int d=0;d<K;++d){
                int x=q.s[d], m=unit(w.msg[i][d]);
                int h=128+15*g[0]+(g[1]*x+g[2]*absq(m)+g[3]*feeling*3+g[4]*m)/96;
                w.rate[i][d]=clip(h,1,255);
                int noise=dev(mix(moment+q.key+0x481b3du*d))*scale/4096;
                int a=(8+g[5])*m/6+g[6]*x/4+g[7]*102+g[8]*feeling/3+g[9]*m*x/4096;
                w.next[i][d]=unit(a+noise);
                w.shock[i][d]=unit(a);
            }
        }
        if(cut==Pooled) pool(w,1);
        for(int i=0;i<CAP;++i) if(cells[i].key){
            for(int d=0;d<K;++d){
                int x=cells[i].s[d], r=w.rate[i][d];
                int target=x+r*(w.next[i][d]-x)/256;
                w.shock[i][d]=target-(x+r*(w.shock[i][d]-x)/256);
                w.next[i][d]=target;
            }
        }
        if(cut==Pooled) pool(w,0);
        for(int j=0;j<na;++j){
            int out=0;
            for(int i=0;i<CAP;++i) if(output[i][j].on)
                for(int d=0;d<K;++d) out+=output[i][j].send(w.next[i][d],d);
            int mean=(out*(g[11]+8))/8+command[j]*g[12]/10;
            int noise=terminal[j].polarity*dev(mix(moment+terminal[j].key))*scale/1024;
            command[j]=unit(mean+noise); pulse[j]=command[j]-unit(mean);
        }
        return bill;
    }
    // The only feedback is the scalar interoceptive energy change.
    ZF void feedback(const DNA &g,Cut cut,const int *signal,Work &w,int net){
        feeling=clip(net,-256,256);
        if(cut!=Fixed) for(int i=0;i<CAP;++i) if(cells[i].key){
            for(int j=0;j<ns;++j) if(input[i][j].on)
                for(int d=0;d<K;++d) input[i][j].local(d,signal[j],w.next[i][d],w.shock[i][d],feeling,g);
            for(int j=0;j<CAP;++j) if(inner[i][j].on)
                for(int d=0;d<K;++d) inner[i][j].local(d,cells[j].s[d],w.next[i][d],w.shock[i][d],feeling,g);
            for(int j=0;j<na;++j) if(output[i][j].on)
                for(int d=0;d<K;++d) output[i][j].local(d,w.next[i][d],command[j],pulse[j],feeling,g);
        }
        for(int i=0;i<CAP;++i) if(cells[i].key){
            Cell &q=cells[i]; int magnitude=0,total=0;
            for(int d=0;d<K;++d){
                int h=w.next[i][d]; q.s[d]=h; magnitude+=absq(h); total+=h;
            }
            q.activity=magnitude/K; q.mean=total/K;
        }
        ++clock;
    }
};
} // namespace germ
