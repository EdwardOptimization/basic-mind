#pragma once
#include "cell.hpp"
enum Model {CompRef, ReplayMem, LastOnly, SingleItemOnly, CopyDir, NoMem, Lin1CellRef, Tissue};
struct Record {double w[4];int64_t context;};
static inline int polarity(double p){return (p>0)-(p<0);}
static inline double product4(const double* x,const double* y){
    double s=0;
    for(int j=0;j<4;++j)s+=x[j]*y[j];
    return s;
}
struct Match {
    double distance=100.;
    int sign=0;
    void try_item(const double* x,const double* w) {
        double plus=0,minus=0;
        for(int j=0;j<4;++j){plus+=std::abs(x[j]-w[j]);minus+=std::abs(x[j]+w[j]);}
        if(plus<=.45&&plus<distance){sign=1;distance=plus;}
        if(minus<=.45&&minus<distance){sign=-1;distance=minus;}
    }
};
// The only input to a reference is the two public sensory ports and delayed body feedback.
struct Reference {
    double W[4]{};
    int64_t first=0,r=0,avert=0,copied=0,count=0;
    Record memory[1200]{};
    double step(int model,const Public& in) {
        int context=polarity(in.ctx[0]-in.ctx[1]);
        if(!context)avert=0;
        int q=in.contact[0]?0:in.contact[1]?1:-1;
        int sign=(in.f>.5)-(in.f<-.5);
        if(q>=0 && sign) {
            if(sign<0)avert=1-2*q;
            if(model==CopyDir)copied=2*q-1;
            else if(model==Lin1CellRef) {
                if(!first)first=context;
                if(first==context)
                    for(int j=0;j<4;++j)W[j]+=sign*in.s[q][j];
                else r=polarity(product4(W,in.s[q])*sign);
            } else if(model<=SingleItemOnly) {
                if(model==LastOnly)count=0;
                CHECK(count<1200);
                Record& add=memory[count];
                add.context=context;
                for(int j=0;j<4;++j)add.w[j]=sign*in.s[q][j];
                if(model==CompRef) {
                    Match anchor;
                    for(int i=0;i<count;++i)if(memory[i].context!=context)
                        anchor.try_item(add.w,memory[i].w);
                    if(anchor.sign)r=anchor.sign;
                }
                ++count;
            }
        }
        if(avert)return avert;
        int direction=0;
        if(model==CopyDir)direction=copied;
        else if(model==Lin1CellRef) {
            const double z=product4(W,in.s[1])-product4(W,in.s[0]);
            direction=polarity(z)*(context==first?1:r);
        } else if(model<=SingleItemOnly) {
            Match same,cross;
            for(int i=0;i<count;++i) {
                bool direct=memory[i].context==context||model==SingleItemOnly;
                if(!direct&&model!=CompRef)continue;
                Match& best=direct?same:cross;
                best.try_item(in.s[1],memory[i].w);
                double inv[4];
                for(int j=0;j<4;++j)inv[j]=-in.s[0][j];
                best.try_item(inv,memory[i].w);
            }
            direction=same.sign?same.sign:r*cross.sign;
        }
        return .125+direction;
    }
};
struct Brain {
    CellState tissue;
    Reference ref;
};
struct Controller {
    int model;
    Grid grid;
    const Program* net;
    Work& work;
    double step(Brain& x,const Public& input) const {
        return model==Tissue ? local(x.tissue,grid,*net,work,input):x.ref.step(model,input);
    }
};

