#pragma once
// Included inside d117. All values are local to one co-active (parent,parent,child)
// triple and one motor. Nothing below has access to the environment or the clock.
struct Triple {
    int x,y,z;
    MC int dot(Triple d) const { return x*d.x+y*d.y+z*d.z; }
    MC int power() const { return dot(*this); }
    MC U pack(int w) const { return quart(x,y,z,w); }
    MC Triple minus(Triple d) const { return {x-d.x,y-d.y,z-d.z}; }
    MC bool reverses(Triple d) const {return (x*d.x<0)|(y*d.y<0)|(z*d.z<0);}
};
struct LocalHistory {
    int success,shock;
    MC int state() const {
        return success>shock+4?1:shock>success+4?2:3;
    }
    MC void paid(int y,int expected) {
        success=success*3/4+clip(y-4,0,16);
        shock=shock*3/4+clip(expected-y,0,16);
    }
};
MC Triple direction(int h){return {1+(h==1),1+(h==2),1};}
MC int floor_div(int x,int positive){return x/positive-int((x%positive)<0);}
MC int nearest_low(int x,int positive){return floor_div(2*x+positive-1,2*positive);}
MC int sq(int x){return x*x;}
struct Residual {
    Triple delta,numerator;
    int trials;
};
// A single reward-gated negative outer-product imprint, factored by v. The
// diagonal and lateral terms act together. No inverse matrix is constructed.
MC Residual inhibited(Triple q,Triple d,Triple v){
    const int a=v.x,b=v.y,n=v.power();
    // P = n*d - v*(v.d), expanded to expose the cross-synapse currents.
    const Triple p={(n-a*a)*d.x-a*b*d.y-a*d.z,
                    (n-b*b)*d.y-a*b*d.x-b*d.z,
                    (n-1)*d.z-a*d.x-b*d.y};
    Residual out{{0,0,0},p,0};
    int best=0x7fffffff;
    // Bound the actual integer change. For each admissible x, the remaining
    // one-dimensional restricted quadratic has a closed-form minimum.
    #ifdef __CUDACC__
    #pragma unroll 1
    #endif
    for(int sx=-8;sx<=24;++sx){
        int x=sx-q.x;
        int low=hi(-8-q.y,-floor_div(24-q.z+a*x,b));
        int high=lo(24-q.y,floor_div(q.z+8-a*x,b));
        int pivot=nearest_low(p.y-b*(p.z+n*a*x),n*(1+b*b));
        int y=clip(pivot,low,high);
        int z=-a*x-b*y;
        int error=sq(n*x-p.x)+sq(n*y-p.y)+sq(n*z-p.z);
        if((low<=high)&(error<best)){
            best=error;
            out.delta=Triple{x,y,z};
        }
        ++out.trials;
    }
    assert(best!=0x7fffffff && v.dot(out.delta)==0);
    return out;
}
MC int code_at(uint16_t tag,int motor){
    return motor?int((unsigned(tag)>>(3*(motor-1)))&7u):0;
}
// Not agent state. Delivered to the write-only observer after both actions.
struct Write {
    Triple old,raw,stiff,ortho,applied,v;
    int target,alpha,h,prior,flags,tries,scan,valid;
    U tags,keys;
};
MC void write_log(U* row,const Write& t) {
    if(!row)return;
    row[20]=t.old.pack(t.target);
    row[21]=t.raw.pack(t.alpha);
    row[22]=t.stiff.pack(t.prior);
    row[23]=t.ortho.pack(t.h);
    row[24]=t.applied.pack(t.flags);
    row[25]=t.v.pack(t.tries);
    row[26]=U(t.v.dot(t.raw));
    row[27]=U(t.v.dot(t.applied));
    row[28]=t.tags;
    row[29]=t.keys;
    row[30]=U(t.scan);
    row[31]=U(t.valid);
}
