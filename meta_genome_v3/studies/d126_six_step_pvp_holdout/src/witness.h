#pragma once
// Integer scalar model. Only the byte-layout of observations, genotypes and
// outputs is shared by contract. No code or includes from the CUDA body.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cassert>
#include <cstdlib>
namespace check2 {
using I=uint32_t;using std::max;using std::min;
using DNA=std::array<int8_t,304>;
struct Scene{I seed,mode,total,flips,loss,fixed,rng,offset;};
struct Sense{I v[3];};
struct Book{int z[36];};
struct Frame{I z[30];};
inline I join(int a,int b=0,int c=0,int d=0){
    return I(uint8_t(a))+I(uint8_t(b))*256u+I(uint8_t(c))*65536u+I(uint8_t(d))*16777216u;
}
inline int bound(int n,int l=-16,int u=16){return min(u,max(n,l));}
inline int average(int n,int k){int m=(std::abs(n)+k/2)/k;return n<0?-m:m;}
inline I perm(I state){
    state=(state^(state>>16))*2146121005u;
    state=(state^(state>>15))*2221713035u;
    return state^(state>>16);
}
inline I random(I x,int step,int line){
    return perm(I(uint64_t(x)+uint64_t(2654435769u)*step+uint64_t(1821285621u)*line));
}
inline I damaged(const Scene& w,int change){
    I z=0;
    for(int half=0;half<2;half++){
        I start=random(w.seed,0,120+half)+I(change*6);
        for(I i=0;i<w.loss;i++)z|=1u<<(half*12+int((start%12+i)%12));
    }
    return z;
}
inline Sense read_surface(const Scene& w,int step,int a,int b,I damage){
    Sense out{};
    I target=random(w.seed,a,101)%4096+4096*(random(w.seed,b,102)%4096);
    I stuck=w.seed%3==0?0:w.seed%3==1?16777215:5592405;
    for(int k=0;k<3;k++){
        int col=16+8*k;
        I e=w.flips?16777215:0;
        if(w.flips)for(int j=0;j<3+int(w.flips>=4)+int(w.flips>=5);j++)e&=random(w.seed,step,col+j);
        I frozen=stuck&random(w.seed,0,106);
        I loose=(~stuck)&random(w.seed,step,col+5);
        out.v[k]=(((target^e)&~damage)|((frozen|loose)&damage))%16777216;
    }
    return out;
}
struct Feature{
    int k[20];
    inline int eval(const DNA& gene,int start,int n)const{
        int ans=0;for(int j=0;j<n;j++)ans+=gene[start+j]*k[j];return ans;
    }
    inline void prepare(const DNA& g){
        for(int j=0;j<4;j++)k[16+j]=bound(eval(g,16*j,16)/16);
    }
    inline int apply(const DNA& g,int h)const{return eval(g,64+h*20,20);}
};
struct Code{
    I centroid,prior;
    std::array<int,6> weight;
    bool known[6];
    int learn(int j,int target){
        int distance=target-weight[j];
        if(known[j])distance=average(distance,4);
        weight[j]+=distance;known[j]=true;return distance;
    }
};
struct Map{
    Code area[8];int used;
    int find(I data,I mask,int& lost){
        int best=0;
        int dev=100;
        for(int j=0;j<used;j++){
            int x=__builtin_popcount((area[j].centroid^data)&mask);
            if(dev>x)dev=x,best=j;
        }
        if(used<8&&dev>max(1,__builtin_popcount(mask)/6)){
            area[used].centroid=data;area[used].prior=data;return used++;
        }
        auto& s=area[best];
        lost+=dev;s.centroid=(s.centroid&s.prior)|((s.prior|s.centroid)&data);s.prior=data;
        return best;
    }
};
struct Channel{
    int address,hit,stamp,age,slot,pressure;
    bool sleeping,damaged[6];
    int reward[6],use[6],rem[6],threat[6],direction[6],cert[6];
    int forecast(int j)const{return cert[j]*64+direction[j];}
};
struct Receipt{int i,state,cmd,rise,fall,q;};
struct Intention{
    I code,mask,record,predict,selection,auxiliary,alpha,rollup;
    int position,idx,older,prior,candidate,runnerup,selected,bits,proposal,reject;
    int swapped,birth,replace,woke,parallel,transferred,available,aligned;
};
struct Payment {I change[2];int paid,asleep,folded;};
struct Option{
    int motor,score,gen,protection,up,down,record;
    I left;
};
struct Individual{
    Map area[2];
    I bad[4],altered[8],last;
    int clock,number,underway;
    Channel cells[16];
    Receipt queue[2];
    int risk[64][6],context[64],expected[64];
    int count,previous,chosen,missing;
    int energy,impulse,shock,hurt;
    int volume()const{return 28*number+6*underway;}
    int awake()const{
        int v=0;for(int j=0;j<number;j++)v+=!cells[j].sleeping;
        return v;
    }
    int banks()const{return area[0].used+area[1].used;}
    int sensation(int cut)const{return cut==3||cut==5?0:bound(energy/4096-8);}
    int occupancy(int cut)const{return cut==3?8:volume()*16/464;}
    void release(Channel& e){
        if(!e.slot)return;
        if(e.slot<underway)for(int k=0;k<number;k++)if(cells[k].slot==underway)cells[k].slot=e.slot;
        --underway;e.slot=0;
        for(int& x:e.rem)x=0;
    }
    int surface(const Sense& x,Intention& y){
        I a=x.v[0],b=x.v[1],c=x.v[2];
        I seen=(a&b)|((a|b)&c);
        bad[clock%4]=(a|b|c)^(a&b&c);
        altered[clock%8]=clock?seen^last:0;
        ++clock;last=seen;
        I multiple=0,temporary=0,moving=0;
        for(I s:bad){multiple|=temporary&s;temporary|=s;}
        for(I s:altered)moving|=s;
        I good=16777215^multiple;
        I mask=clock<=8?good:(good&moving);
        int loss=0;
        for(int j=0;j<2;j++){
            I half=4095u<<(12*j);
            if(__builtin_popcount(mask&half)<4)mask|=half&good;
            if(__builtin_popcount(mask&half)<4)mask|=half;
            int index=area[j].find((seen>>(12*j))%4096,(mask>>(12*j))%4096,loss);
            y.position+=index*(j?8:1);
        }
        y.mask=mask;y.code=seen;
        if(clock>1&&chosen&&previous>=0){
            auto& x0=cells[previous];
            auto& confidence=x0.cert[chosen];auto& location=x0.direction[chosen];
            int was=x0.forecast(chosen);
            y.available=confidence!=0;y.aligned=y.available&&location==y.position;
            if(confidence&&location==y.position)confidence=min(3,confidence+1);
            else if(confidence>1)--confidence;
            else confidence=1,location=y.position;
            y.record=join(was,x0.forecast(chosen),previous+1,chosen+8*missing);
        }
        return min(16,loss*4);
    }
    int control(const DNA& g,int output,const Channel& c,int contrast,int err,int mode,int companion)const{
        int traces=0;
        for(int m=1;m<=5;m++)traces+=c.damaged[m];
        Feature v{{8,8*int(c.sleeping),c.hit?8:0,min(16,c.age),
                   min(16,(clock+1-c.stamp)/3),bound(c.reward[c.hit]),c.pressure,4*traces,
                   bound(err),shock,hurt,bound(impulse),sensation(mode),occupancy(mode),companion,contrast}};
        v.prepare(g);return v.apply(g,output);
    }
    int locate(const DNA& g,Intention& r,int loss,int cut){
        int a=r.position,active=-1,n=0,preserved=count?queue[0].i:-1;
        for(int k=0;k<number;k++){
            if(cells[k].address!=a)continue;
            if(preserved==k)return -1;
            if(cells[k].sleeping)n++;else active=k;
        }
        int id=active;
        int sleeper=-1,trigger=0;
        if(cut!=2)for(int k=0;k<number;k++){
            auto& c=cells[k];
            if(c.sleeping&&c.address==a){
                int v=control(g,9,c,loss,c.pressure,cut,active>=0?cells[active].pressure:16);
                if(v>trigger)sleeper=k,trigger=v;
            }
        }
        if(sleeper!=-1){
            if(active>=0){cells[active].sleeping=true;cells[active].stamp=clock;r.swapped++;}
            cells[sleeper].sleeping=false;r.woke=1;
            id=sleeper;
        }else if(active<0&&(cut!=2||!n)&&control(g,11,Channel{},loss,shock,cut,min(n*8,16))>0){
            if(volume()<=436&&number<16)id=number++;
            else{
                int priority=-2000000;
                for(int k=0;k<number;k++){
                    if(k==preserved)continue;
                    auto& e=cells[k];
                    int v=control(g,10,e,loss,e.pressure,cut,e.address==a?8:0);
                    if(v>priority)id=k,priority=v;
                }
                if(id>=0){release(cells[id]);r.replace=1;}
            }
            if(id>=0){
                cells[id]=Channel{};
                auto& e=cells[id];
                e.address=a;
                if(volume()<=458)e.slot=++underway;
                r.birth=1;r.parallel=n!=0;
            }
        }
        r.selection=join(active+1,sleeper+1,n,id+1);
        return id;
    }
    Intention think(const DNA& g,Sense raw,I toss,int cut){
        Intention r{};
        int loss=surface(raw,r),a=r.position;
        int ef=sensation(cut),fill=occupancy(cut);
        int idx=locate(g,r,loss,cut);
        r.idx=idx;r.prior=count;
        Channel empty{};
        Channel& c=idx<0?empty:cells[idx];
        c.stamp=clock;r.older=c.age;
        Option options[6]{};
        options[0].score=33791;options[0].up=8;options[0].down=8;
        for(int j=1;j<6;j++){
            auto& motor=options[j];
            motor.motor=j;
            int q=c.reward[j],left=area[0].area[a%8].weight[j],right=area[1].area[a/8].weight[j];
            int risk0=cut==6?0:risk[a][j]*5;
            Feature f{{8,bound(q),c.use[j],c.use[j]==0?8:0,bound(left),bound(right),c.threat[j],risk0,
                     c.pressure,hurt,shock,bound(impulse),ef,fill,min(16,c.age),loss}};
            f.prepare(g);
            int scale=bound(f.apply(g,0)/12,0,48),pain=bound(f.apply(g,1)/12,0,32);
            int access=cut==6?0:bound(f.apply(g,2)/10,0,16);
            int parent=bound(f.apply(g,3)/24,0,6);
            int uncertainty=c.use[j]>=4?1:c.use[j]>=2?2:c.use[j]?4:8;
            int body=average(parent*(left+right),2)+q*(8-parent);
            int mark=risk0*access/16;
            int score=body+scale*uncertainty-pain*max(c.threat[j],mark);
            motor.score=1024*score+int(perm(toss+31u*j)%1024);
            motor.gen=access;motor.protection=mark;
            motor.up=bound(8+f.apply(g,4)/16,1,16);
            motor.down=bound(8+f.apply(g,5)/16,1,16);
            motor.left=join(left,right,risk0,access);
            motor.record=f.apply(g,6);
            r.rollup=r.rollup*33u+I(motor.score);
        }
        int best=0,backup=-1;
        for(int i=1;i<6;i++)if(options[i].score>options[best].score)best=i;
        for(int i=0;i<6;i++)if(i!=best&&(backup<0||options[i].score>options[backup].score))backup=i;
        r.candidate=best;r.runnerup=backup;
        r.proposal=options[best].record;
        r.selected=best;
        if(best>0&&cut!=1&&r.proposal>0){
            r.bits=1;
            int strength=options[best].gen,mark=options[best].protection;
            int address=c.direction[best],trust=c.cert[best];
            if(cut!=2&&strength>=8)for(int i=0;i<number;i++){
                auto& q=cells[i];
                if(q.address==a&&q.cert[best]>trust){
                    trust=q.cert[best];address=q.direction[best];
                }
            }
            int danger=trust&&cut!=6?min(16,context[address])*strength/16:0;
            int yield=trust?expected[address]:0;
            Feature preview{{8,5*trust,danger,bound(yield),c.threat[best],mark,bound(c.reward[best]),
                     bound((options[best].score-options[backup].score)/8192),c.pressure,hurt,shock,
                     bound(impulse),ef,fill,min(16,c.age),loss}};
            preview.prepare(g);r.reject=preview.apply(g,7);
            r.predict=join(address+trust*64,danger,yield,mark);
            if(cut!=4&&r.reject>0)r.bits+=2,r.selected=backup;
        }
        int m=r.selected;
        auto& selected=options[m];
        int price=m?c.reward[m]:4;
        r.transferred=selected.protection>0;
        r.auxiliary=selected.left;
        r.alpha=join(selected.up,selected.down,price,c.hit);
        assert(count<2);
        queue[count++]={idx,a,m,selected.up,selected.down,price};
        chosen=m;previous=idx;missing=1;
        return r;
    }
    Payment collect(const DNA& g,int y,int cut){
        Payment p{};
        int val=bound(y,-8,24);
        int lastEstimate=queue[count-1].q;
        for(int t=0;t<count;t++){
            auto memo=queue[t];int a=memo.state,m=memo.cmd;
            int dl=0,dr=0,dw=0;
            bool held=false;
            if(m){
                risk[a][m]=y<0?3:max(0,risk[a][m]-1);
                context[a]=average(3*context[a]+(y<0?16:0),4);
                expected[a]=average(3*expected[a]+val,4);
            }
            if(memo.i!=-1){
                auto& s=cells[memo.i];
                int dev=bound(memo.q-y);
                if(cut!=2)held=control(g,8,s,m?8:0,dev,cut,max(0,dev))>0;
                s.pressure=average(s.pressure+max(0,dev),2);
                if(m){
                    s.damaged[m]=y<0;s.threat[m]=y<0?16:3*s.threat[m]/4;
                }
                if(held)s.sleeping=true,p.asleep++;
                else{
                    if(m){
                        int q0=s.reward[m],rate=val>=q0?memo.rise:memo.fall;
                        int prior=16*q0+s.rem[m];
                        int next=!s.use[m]?16*val:prior+average(rate*(16*val-prior),16);
                        s.reward[m]=average(next,16);dw=s.reward[m]-q0;
                        if(s.slot)s.rem[m]=next-16*s.reward[m];
                        if(y>=12)s.hit=m;
                    }
                    s.use[m]=min(s.use[m]+1,15);s.age=min(s.age+1,255);
                    if(s.slot&&s.age>3)release(s),++p.folded;
                }
            }
            if(!held&&m){
                dl=area[0].area[a%8].learn(m,val);
                dr=area[1].area[a/8].learn(m,val);
            }
            p.change[t]=join(dl,dr,dw,4*m+int(held)+2*int(memo.i>=0));
            ++p.paid;
        }
        shock=min(16,average(shock+max(0,lastEstimate-y),2));
        hurt=min(16,(hurt*3+(y<0?24:0))/4);
        impulse=bound(y);count=0;missing=!y;
        return p;
    }
};
struct Outcome{int value;bool present;};
template<class Actor,class Process>
inline void follow(Actor& animal,Process& f,const DNA& g,int horizon,int intervention,int from,Book& account,Frame* frames){
    int* sum=account.z;
    I digest=123;
    int ended=0;
    animal.energy=32768;
    for(int t=0;t<horizon;t++){
        int charge=t>=from?intervention:0;
        int units=animal.awake(),cortex=animal.banks(),volume=animal.volume();
        int life=cortex+units*2;
        int e0=animal.energy;
        animal.energy-=life+40;
        sum[2]++;sum[4]+=40;sum[5]+=life;sum[21]+=units;sum[22]+=volume;
        Sense in{};I roll=0;
        Intention act{};Payment credit{};Outcome y{};
        int e1=animal.energy,e2=e1,e3=e1;
        int order=0;
        if(e1<=0)ended=1;
        if(!ended){
            in=f.observation(t,charge);roll=random(f.data.rng,t,130);
            act=animal.think(g,in,roll,charge);
            const bool spent=act.bits&1;
            sum[12]+=spent;sum[13]+=int(bool(act.bits&2));
            sum[14]+=act.swapped;sum[15]+=act.woke;sum[16]+=act.replace;sum[17]+=act.birth;
            sum[18]+=act.record!=0;sum[19]+=act.record>=134217728u;
            sum[20]+=act.transferred;sum[29]+=act.parallel;
            sum[30]+=act.available;sum[31]+=act.aligned;
            if(spent){sum[6]+=6;animal.energy-=6;}
            e2=e3=animal.energy;
            if(e2<=0)ended=2;
        }
        if(!ended){
            order=act.selected+1;
            int fee=act.selected?80:24;
            sum[7]+=fee;animal.energy-=fee;e3=animal.energy;
            if(e3<=0)ended=3;
        }
        if(!ended){
            ++sum[3];
            y=f.step(t,act.selected,charge);
            animal.energy+=y.value*64;
            if(y.value<0){
                sum[9]-=64*y.value;sum[11]++;
                if(y.value<=-192)sum[34]++;
            }else{
                sum[8]+=64*y.value;if(y.value>=12)sum[10]++;
            }
            sum[23]+=y.present;
            if(animal.energy<=0)ended=4;
            else if(y.present){
                credit=animal.collect(g,y.value,charge);
                sum[14]+=credit.asleep;sum[32]+=credit.folded;sum[33]+=credit.paid;
            }
        }
        sum[24]=max(sum[24],animal.volume());sum[25]=max(sum[25],animal.awake());
        digest=perm(digest+I(t)+I(order)*65536u+I(y.value)*59u+I(animal.energy)*101u+I(ended)*17u);
        if(frames){
            auto& z=frames[t].z;
            z[0]=t+1;z[1]=in.v[0];z[2]=in.v[1];z[3]=in.v[2];z[4]=roll;
            z[5]=e0;z[6]=join(cortex,units,life,ended);z[7]=e1;
            z[8]=act.code;z[9]=act.mask;z[10]=join(act.position,act.idx+1,act.older,act.prior);
            z[11]=act.record;z[12]=join(act.candidate,act.runnerup,act.selected,act.bits);
            z[13]=act.predict;
            z[14]=I(uint16_t(act.proposal))+65536u*uint16_t(act.reject);
            z[15]=e2;z[16]=e3;z[17]=I(order)+256u*I(y.present)+65536u*uint16_t(y.value);
            z[18]=animal.energy;z[19]=volume+animal.volume()*65536;
            z[20]=join(act.birth,act.replace,act.woke,act.swapped);
            z[21]=credit.change[0];z[22]=credit.change[1];z[23]=join(credit.paid,credit.asleep,credit.folded,act.transferred);
            z[24]=act.selection;z[25]=act.auxiliary;z[26]=act.alpha;z[27]=act.rollup;
            z[28]=join(act.parallel,act.available,act.aligned,animal.awake());
            z[29]=digest;
        }
        if(ended)break;
    }
    sum[0]=animal.energy;sum[1]=max(animal.energy-32768,0);
    sum[26]=ended;sum[27]=!ended;sum[28]=int(digest);
    assert((animal.energy<=0)==bool(ended));
    assert(32768-sum[4]-sum[5]-sum[6]-sum[7]+sum[8]-sum[9]==sum[0]);
    assert(animal.volume()<=464&&animal.awake()<=16);
}
} // check2
