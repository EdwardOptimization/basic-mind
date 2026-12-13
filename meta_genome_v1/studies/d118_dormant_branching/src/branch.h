#pragma once
// The old context readout is enabled only in the frozen stiffness control.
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
MC int code_at(uint16_t tag,int motor){return motor?int(tag>>(3*(motor-1)))&7:0;}
// Arms 2 and 3 reuse the same slot words that hold the threshold codes in Arm 1.
enum Local { SLEEP=256,TRIED=512,STRIKE=1024,SPENT=2048 };
enum Cue { CHECK=4,PROBE=8,LINKED=16 };
enum WriteFlag { QUALIFIED=1,PAUSED=2,FIRST=4,SECOND=8,RETURNED=16,FAILED=32,PAID=64,RESCUED=128 };
enum Path { SHIELD=1,COMPACT=2,PARALLEL=4,RETIRED_WIN=8,RETIRED_SLEEP=16,
            BLOCKED=32,RETRY_SPENT=64,RETAINED_LINK=128 };
MC int winner(int s){return s&7;}
MC int partner(int s){return ((s>>3)&31)-1;}
MC int unlink(int s){return s&~248;}
MC int pair_with(int s,int id){return unlink(s)|((id+1)<<3);}
MC bool folded(Node n){return n.visits>=4&&!n.tail;}
MC bool confident(Node n,int s){return folded(n)&&winner(s)>0&&n.q[winner(s)]>=12;}
// Observer only. The controller has no pointer to the recorded event stream.
struct Write {
    Triple old,raw,stiff,actual;
    int target,alpha,flags,scan,valid;
    U keys,tag,source;
};
MC void write_log(U* row,const Write& x,int sweeps,U final_digest){
    if(!row)return;
    row[20]=x.old.pack(x.target);
    row[21]=x.raw.pack(x.alpha);
    row[22]=x.stiff.pack((x.flags&PAUSED)?0:x.alpha);
    row[23]=x.actual.pack(x.flags);
    row[24]=x.tag;row[25]=x.keys;row[26]=x.source;
    row[27]=quart(x.scan,sweeps,x.valid,0);
    row[35]=final_digest;
}
