#pragma once
// D122 independent field encoder reused unchanged for v2.
#include "witness.h"
namespace check2 {
struct Document{
    I reached;
    uint8_t value[964];
    void integer(int index,int v){
        for(int j=0;j<4;j++)value[index+j]=uint8_t(I(v)>>(j*8));
    }
    void half(int index,int v){
        value[index]=uint8_t(v);value[index+1]=uint8_t(I(v)>>8);
    }
};
static_assert(sizeof(Document)==968&&sizeof(Frame)==120&&sizeof(Book)==144);
// Observation-only metadata. Trust, ticket formation flags and previous address
// are absent from the independent actor because they cannot alter its policy.
struct Documented:Individual{
    Document* target;
    int from,successes[16],formed[2],previous_surface;
    Intention think(const DNA& g,Sense x,I toss,int cut){
        auto note=Individual::think(g,x,toss,cut);
        if(note.birth)successes[note.idx]=0;
        formed[note.prior]=note.birth;
        previous_surface=note.position;
        return note;
    }
    Payment collect(const DNA& g,int y,int cut){
        const int n=count;
        auto bill=Individual::collect(g,y,cut);
        if(y>=12)for(int k=0;k<n;k++){
            int idx=queue[k].i;
            if(idx>=0&&queue[k].cmd&&!cells[idx].sleeping)successes[idx]=min(successes[idx]+1,16);
        }
        if(clock==from)save();
        return bill;
    }
    void save()const{
        auto& d=*target;
        assert(!d.reached&&count==0&&energy>0);
        d.reached=1;
        uint8_t* m=d.value;
        for(int j=0;j<4;j++)d.integer(4*j,int(bad[j]));
        for(int j=0;j<8;j++)d.integer(16+4*j,int(altered[j]));
        d.integer(48,int(last));d.integer(52,clock);
        for(int h=0;h<2;h++){
            int offset=56+100*h;
            d.integer(offset+96,area[h].used);
            for(int j=0;j<area[h].used;j++){
                int where=offset+12*j;
                const auto& p=area[h].area[j];
                d.half(where,p.centroid);d.half(where+2,p.prior);
                for(int k=0;k<6;k++){
                    m[where+4+k]=p.weight[k];
                    if(p.known[k])m[where+10]|=1u<<k;
                }
            }
        }
        for(int j=0;j<number;j++){
            int offset=256+28*j;
            const auto& p=cells[j];
            d.half(offset,p.stamp);m[offset+2]=p.address;m[offset+3]=p.hit+8*p.sleeping;
            for(int k=0;k<6;k++){
                m[offset+4+k]=p.reward[k];m[offset+10+k/2]|=p.use[k]<<(k%2*4);
                if(p.damaged[k])m[offset+13]|=1u<<k;
                if(k){
                    m[offset+15+k]=p.forecast(k);m[offset+20+k]=p.threat[k];
                }
                if(p.slot)m[720-6*p.slot+k]=p.rem[k];
            }
            m[offset+14]=p.age;m[offset+15]=p.slot;m[offset+26]=p.pressure;m[offset+27]=successes[j];
        }
        d.integer(720,number);d.integer(724,underway);d.integer(728,number-awake());
        for(int i=0;i<64;i++){
            int raw=context[i]<<10;
            for(int k=1;k<6;k++)raw+=risk[i][k]<<(2*k-2);
            d.half(732+i*2,raw);
            m[860+i]=expected[i];
        }
        for(int j=0;j<2;j++){
            auto q=queue[j];int pos=924+8*j;
            m[pos]=q.i;m[pos+1]=q.state;m[pos+2]=q.cmd;m[pos+3]=q.rise;m[pos+4]=q.fall;
            m[pos+5]=q.q;m[pos+6]=formed[j];
        }
        m[940]=previous;m[941]=previous_surface;m[942]=chosen;m[943]=missing;
        d.integer(944,count);d.integer(948,energy);d.integer(952,impulse);
        d.integer(956,shock);d.integer(960,hurt);
    }
};
} // namespace check2
