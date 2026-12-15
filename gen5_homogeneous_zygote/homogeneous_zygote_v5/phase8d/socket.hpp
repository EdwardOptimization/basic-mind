#pragma once
#include "tap.hpp"
namespace anonymous_bus {
using namespace tide;
constexpr int FULL=131072, Q=16384, PINS=32;
struct Marks {
    int index[PINS],pol[PINS];
    void fill(int n,U& key){
        for(int i=0;i<n;i++){
            int j=roll(key)%(i+1);
            index[i]=index[j];index[j]=i;
            pol[i]=2*int(roll(key)&1)-1;
        }
    }
};
struct Frame {int x,y;};
struct Socket {
    Pool p;
    Wiring w;
    Marks sense_map,fan[M_UNITS];
    Frame projection[M_UNITS][PINS];
    int ns,na,cap,cut,flux,stock;
    // Fixed unit conversion, rounding symmetrically towards zero.
    static int units(int a){return int(L(a)*BIRTH/FULL);}
    void birth(int s,int a,U key,int ceiling,int intervention){
        *this=Socket{};
        ns=s;na=a;cap=ceiling;cut=intervention;stock=BIRTH;
        tide::germ(p,key);
        U seed=mix(key^0x9197a765u);
        sense_map.fill(ns,seed);
        for(int k=0;k<D*K;k++)w.in[k]=k;
        for(int k=0;k<M;k++)w.out[k]=k;
        for(int m=0;m<M_UNITS;m++){
            fan[m].fill(na,seed);
            double offset=double(roll(seed))/4294967296.;
            for(int k=0;k<na;k++){
                double angle_rad=3.14159265358979323846*(k+offset)/na;
                projection[m][k]={int(__builtin_lrint(Q*__builtin_cos(angle_rad))),
                                  int(__builtin_lrint(Q*__builtin_sin(angle_rad)))};
            }
        }
    }
    // Two independent bipolar afferents per bundle, half-wave rectified.
    void encode(const int* seen){
        int z[PINS];
        for(int j=0;j<ns;j++)z[j]=sense_map.pol[j]*seen[sense_map.index[j]];
        for(int b=0;b<BUNDLES;b++){
            int x=z[b%ns],y=z[(b+1+b/ns)%ns];
            int common=(ab(x)+ab(y))/4;
            int base=(b/16)*K+(b&15);
            w.ports[base]=common+pos(x);
            w.ports[base+16]=common+pos(y);
            w.ports[base+32]=common+pos(-x);
            w.ports[base+48]=common+pos(-y);
        }
    }
    // The read-only taps never feed the private recurrent state. Each
    // endplate projects its push-pull pair onto an equal-norm frame.
    void decode(const DNA& dna,const Terminals& t,const Motor& prev,int* command) const {
        L sum[PINS]={};
        int lim=lo(416,405+dna.x[6]/3);
        for(int i=0;i<t.count;i++){
            int v[M];
            for(int j=0;j<M;j++)
                v[j]=t.volts[i][j]*(224+dna.x[77])/3072+prev.lane[j]*dna.x[79]/256;
            int x=bound(v[0]-v[2],16000),y=bound(v[1]-v[3],16000);
            int scale=hi(lim,root(sq(x)+sq(y)+sq(780)));
            for(int j=0;j<na;j++){
                Frame axis=projection[i][j];
                sum[fan[i].index[j]]+=L(fan[i].pol[j])*lim*(axis.x*x+axis.y*y)/scale;
            }
        }
        for(int j=0;j<na;j++)command[j]=bound(int(sum[j]*1024/(Q*416*hi(1,t.count))),1024);
    }
    int act(const DNA& dna,const int* seen,int* command){
        encode(seen);
        Terminals t{};Sense unused{};int bill=0;
        Motor prev=p.copy;
        observed(t,p,dna,unused,flux,stock,cap,cut,bill,&w);
        decode(dna,t,prev,command);
        return bill;
    }
    void feedback(int net){
        // Carry the exact external budget, not a sum of rounded deltas.
        balance+=net;
        int after=units(balance);
        flux=after-stock;
        stock=after;
    }
    int balance=FULL;
};
}
