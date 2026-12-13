// Independent audit. No packed-operator, simulator or CUDA headers are shared.
// Integer arrays, explicit per-arm counts, per-channel histories and uncompressed records.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <cassert>
namespace audit {
using std::min;using std::max;
using I=std::uint32_t;
using Arr=std::array<int,6>;
struct Recipe{std::int8_t edge[200];I cut;};
struct Scene{I r,type,rows,columns,flips,lost,hold,miss,dice;};
using Sample=std::array<I,3>;
inline int bound(int a,int low=-16,int high=16){return min(high,max(a,low));}
inline int nearest(int x,int d){return (x+(x<0?-d/2:d/2))/d;}
inline int size_of(I w){return __builtin_popcount(w);}
inline I scramble(I v){
    v^=v>>16;v*=I(0x7feb352d);v^=v>>15;v*=I(0x846ca68b);return v^(v>>16);
}
inline I generate(I id,I time,I source){
    return scramble(I(uint64_t(time)*2654435769ULL+uint64_t(source)*0x6c8e9cf5ULL+id));
}
inline I concat(int a,int b,int c,int d){
    return uint8_t(a)+I(256)*uint8_t(b)+I(65536)*uint8_t(c)+I(16777216)*uint8_t(d);
}
inline I faultset(const Scene& world,int swap){
    I result=0;
    for(int j=0;j<2;j++){
        int offset=int(generate(world.r,0,120+j)%12)+6*swap;
        for(int n=0;n<int(world.lost);n++)result|=1u<<(12*j+(n+offset)%12);
    }
    return result;
}
inline Sample emit(const Scene& w,int time,int axis,int part,I lost){
    I label=(generate(w.r,axis,101)%4096)+4096*(generate(w.r,part,102)%4096);
    I fixed=w.r%3==2?0x555555u:w.r%3==1?0xffffffu:0;
    Sample raw{};
    for(int j=0;j<3;j++){
        I errors=w.flips?0xffffffu:0;
        int span=w.flips>=5?5:w.flips==4?4:3;
        int stream=16+j*8;
        for(int k=0;k<span;k++)errors&=generate(w.r,time,stream+k);
        I fault=generate(w.r,time,stream+5);
        fault^=(fault^generate(w.r,0,106))&fixed;
        raw[j]=((lost&fault)|((errors^label)&~lost))%16777216u;
    }
    return raw;
}
struct Cell{
    int center,recent;
    Arr preference;
    int trained;
    void change(int j,int value){
        int old=preference[j];
        preference[j]=((trained>>j)&1)?old+nearest(value-old,4):value;
        trained|=1<<j;
    }
};
struct Link{
    int l,r,stamp;
    Arr d,frequency,part;
    int pain,hits,index;
};
struct Event{
    int link,left,right,arm,good,bad,prior;
    int plain,attempt,blocked,birth,loss,amount,safety,a,b,read;
    I code,keep;
};
struct Result{int writes,shrinks,updates,substeps;};
struct Machine{
    std::array<int,24> disagreement,variation;
    I previous;
    int age;
    int length[2];
    Cell column[2][8];
    Link link[16];
    int total,full;
    int most_recent,residual,danger;
    Event pending[2];int depth;
    int bytes()const{return total*16+full*6;}
    void encode(Sample raw,Event& e,I flags){
        I usable=0,moving=0,now=0;
        for(int i=0;i!=24;i++){
            int s=int(((raw[0]>>i)&1)+((raw[1]>>i)&1)+((raw[2]>>i)&1));
            int bit=s>1;
            disagreement[i]=((disagreement[i]<<1)+int(s==1||s==2))%16;
            variation[i]=((variation[i]<<1)+(bit^int((previous>>i)&1)))%256;
            if(size_of(disagreement[i])<2)usable|=1u<<i;
            if(variation[i])moving|=1u<<i;
            now+=I(bit)<<i;
        }
        age++;
        previous=now;
        e.code=now;e.keep=age<9?usable:usable&moving;
        for(int section:{0,12}){
            I band=4095u<<section;
            if(size_of(band&e.keep)<4)e.keep|=(band&usable);
            if(size_of(band&e.keep)<4)e.keep|=band;
        }
        if(flags&2)e.keep=16777215u;
    }
    int lookup(int bank,const Event& e,int& total_error){
        int x=(e.code>>(bank*12))%4096,m=(e.keep>>(bank*12))%4096;
        int chosen=0,quality=-1;
        for(int i=0;i<length[bank];i++){
            int s=12-size_of((column[bank][i].center^x)&m);
            if(s>quality)quality=s,chosen=i;
        }
        if(length[bank]!=8&&12-quality>max(1,size_of(m)/6)){
            chosen=length[bank]++;
            column[bank][chosen].center=x;
        }else{
            total_error+=12-quality;
            Cell& cell=column[bank][chosen];
            cell.center^=((x^cell.center)&(cell.recent^cell.center));
        }
        column[bank][chosen].recent=x;
        return chosen;
    }
    static int product(const Recipe& p,const int* features,int start,int n){
        int out=0;
        for(int i=0;i<n;i++)out+=features[i]*int(p.edge[start+i]);
        return out;
    }
    void detach(int id){
        int slot=link[id].index;
        if(slot){
            if(slot<full){
                for(int j=0;j<total;j++)if(link[j].index==full){link[j].index=slot;break;}
            }
            --full;link[id].index=0;link[id].part.fill(0);
        }
    }
    int bind(const Recipe& p,I f,Event& e,int err){
        int best_pair=-1,best_vote=-1,best=-1,preference=0;
        int swap=-1,weak=-1000000;
        int extra=f&1048576?0:6;
        int limit=f&512?1:f&16?12:16;
        e.read=total;
        for(int j=0;j<total;j++){
            const auto& l=link[j];
            int pair=(l.l==e.left)+(l.r==e.right);
            int features[8]={8,pair*8,min(16,(age-l.stamp)/4),min(16,l.hits),size_of(l.pain)*4,
                             l.index?8:0,err,total};
            if(pair>best_pair||(pair==best_pair&&features[3]>best_vote)){
                best=j;best_pair=pair;best_vote=features[3];preference=product(p,features,184,8);
            }
            if(depth&&j==pending[0].link)continue;
            if(bytes()+extra-(l.index?6:0)>264)continue;
            int v=f&16384?features[2]:product(p,features,192,8);
            if(v>weak){weak=v;swap=j;}
        }
        if(best_pair==2||((f&32768)==0&&total&&preference<=0))return best;
        int id;
        if(total<limit&&bytes()+16+extra<=264){id=total++;e.birth=1;}
        else if(!(f&64)&&swap>=0){id=swap;detach(id);e.loss=1;}
        else return best;
        link[id]=Link{};link[id].l=e.left;link[id].r=e.right;
        if(extra)link[id].index=++full;
        return id;
    }
    Event choose(const Recipe& p,I f,Sample raw,I coin){
        Event e{};encode(raw,e,f);
        int dev=0;
        e.left=lookup(0,e,dev);e.right=lookup(1,e,dev);
        dev=min(dev*4,16);
        int pos=e.link=bind(p,f,e,dev);
        Link& l=link[pos];
        int dt=min(16,age-l.stamp);l.stamp=age;
        int peak=max(4,*std::max_element(l.d.begin()+1,l.d.end()));
        int high[3]={32,32,32},wins[3]={0,0,0},low[3]={1023,1023,1023};
        e.good=e.bad=8;e.prior=4;
        for(int j=1;j<=5;j++){
            int q=l.d[j],n=l.frequency[j]%(f&1024?8:16);
            int a=f&1?0:column[0][l.l].preference[j];
            int b=f&1?0:column[1][l.r].preference[j];
            bool hurt=!(f&256)&&((l.pain>>j)&1);
            int u[20]={8,q,peak,n,int(n==0)*8,min(l.hits,16),a,b,most_recent,residual,f&256?0:danger,
                       hurt?8:0,dev,dt,min(16,total),bound(a-b)};
            if(!(f&262144))for(int i=0;i<4;i++)u[16+i]=bound(product(p,u,i*16,16)/16);
            int resp[6];for(int i=0;i<6;i++)resp[i]=product(p,u,64+20*i,20);
            int am=f&65536?0:bound(resp[2]/16,0,4),bm=f&65536?0:bound(resp[3]/16,0,4);
            int price=hurt?8*bound(resp[1]/8,0,48):0;
            constexpr int curve[16]={8,5,3,3,2,2,2,2,1,1,1,1,1,1,1,1};
            int bonus=f&128?0:curve[n]*bound(resp[0]/8,0,48);
            if(f&4096)bonus=scramble(coin+17*j)<(1u<<29)?128:0;
            int value=q*8+(a-q)*am+(b-q)*bm;
            int scores[3]={value-price+bonus,value-price,value+bonus};
            e.attempt|=int(bonus>0);
            int tie=int(scramble(coin+31*j)%1024);
            for(int k=0;k<3;k++)if(scores[k]>high[k]||(scores[k]==high[k]&&tie>low[k])){
                high[k]=scores[k];low[k]=tie;wins[k]=j;
                if(k==0){
                    e.amount=bonus;e.safety=price;e.a=a;e.b=b;e.prior=q;
                    e.good=bound(8+resp[4]/16,1,16);e.bad=bound(8+resp[5]/16,1,16);
                }
            }
        }
        e.arm=wins[0];e.plain=wins[1];e.blocked=wins[0]!=wins[2];
        assert(depth<2);pending[depth++]=e;
        return e;
    }
    void idle(I mode){if(mode&4)depth=0;}
    Result pay(int y,I f){
        Result r{};
        if(y&&(f&2048)==0){
            int proposed=depth?pending[depth-1].prior:0;
            for(int k=0;k!=depth;k++){
                const auto& t=pending[k];int j=t.arm;
                auto& l=link[t.link];
                int goal=bound(y,-8,24);
                int old=l.d[j],n=l.frequency[j];
                int rate=n?(f&131072?8:old<=goal?t.good:t.bad):16;
                l.frequency[j]=min(15,n+1);
                if(f&1024){
                    int skip=old>=12&&goal<8&&y>-24&&n<8;
                    if(skip)rate=0;
                    l.frequency[j]=min(7,n%8+1)+8*skip;
                }
                int initial=old*16+l.part[j];
                int end=initial+nearest((goal*16-initial)*rate,16);
                int val=l.d[j]=nearest(end,16);
                if(l.index)l.part[j]=end-16*val;
                r.substeps+=(l.part[j]!=0);
                r.updates+=(old!=val);
                l.hits=min(255,l.hits+1);
                if(y< -23)l.pain|=1<<j;else l.pain&=~(1<<j);
                column[0][t.left].change(j,goal);
                column[1][t.right].change(j,goal);
                if(l.index&&!(f&8)&&l.hits>=(f&32?1:4))detach(t.link),r.shrinks++;
                r.writes++;
            }
            most_recent=bound(y);residual=bound(y-proposed);
            danger=min(16,danger*3/4+12*int(y< -23));
        }
        depth=0;
        return r;
    }
};
} // namespace audit

namespace audit {
inline void record(I* dst,const Machine& m,const Event& e,Sample sensors,I dice){
    if(!dst)return;
    std::copy(sensors.begin(),sensors.end(),dst);
    dst[3]=e.code;dst[4]=e.keep;dst[5]=concat(e.arm,e.plain,e.plain!=e.arm,e.blocked);
    dst[6]=concat(e.link,e.left,e.right,e.birth+2*e.loss+4*e.attempt);
    dst[7]=concat(e.good,e.bad,e.a,e.b);dst[8]=concat(e.prior,m.total,m.full,m.depth);
    dst[9]=e.amount+1024*e.safety;dst[10]=dice;dst[11]=m.age;dst[12]=m.bytes();
    dst[13]=dst[14]=dst[15]=0;
}
inline void logged(I* dst,const Machine& m,int y,int feedback,int wait,const Result& r){
    if(!dst)return;
    dst[13]=concat(y,feedback,wait,r.writes);
    dst[14]=concat(r.shrinks,r.updates,r.shrinks*6+r.substeps*64,m.full);
    dst[15]=m.bytes();
}
inline void audit_step(int *x,const Machine& m,const Event& e,bool after){
    const auto& c=m.link[e.link];
    x[3]+=e.arm==0;x[4]++;x[5]+=e.arm!=e.plain;x[6]+=e.attempt;x[7]+=e.blocked;
    x[8]+=e.birth;x[9]+=e.loss;x[16]+=size_of(e.keep);x[17]+=e.read;
    x[18]=max(x[18],m.bytes());x[19]=max(x[19],m.total);
    if(after){x[27]+=e.arm!=e.plain;x[28]++;}
    if(e.a||e.b)x[33]++;
    if(e.birth&&m.total>=13)x[36]++;
    x[37]+=m.bytes();x[38]+=m.total;
    if(e.arm&&!c.frequency[e.arm])x[39]++;
    if(c.frequency[e.arm])x[40]++;
    x[41]+=c.l==e.left&&c.r==e.right;
    x[42]=max(x[42],c.hits);
    x[53+e.arm]++;
    assert(m.bytes()<=264&&m.total<=16);
}
inline void outcome(int *x,int step,int steps,int y,int actual,int wait,int prize,const Result& r,
                    int after,int dt,int back,int width){
    x[0]+=y;x[1]+=y< -23;x[2]+=prize;
    x[10]+=r.shrinks;x[11]+=r.shrinks*6;x[12]+=r.writes;x[13]+=r.updates;
    x[14]+=actual!=0;x[15]+=wait;
    if(after){
        x[25]+=y;x[26]+=y< -23;x[29]+=prize;
        if(prize)x[30]=min(dt,x[30]);
    }
    if(back){x[31]+=y;x[32]+=prize;x[60]++;}
    x[34]+=r.substeps;x[35]+=actual==0;
    x[45+step*8/steps]+=y;
    x[62]+=width;
    if(y< -23)x[63]-=y;
}
inline void finish(int *x,const Machine& m){
    x[20]=m.total;x[21]=m.bytes();x[22]=m.full;x[23]=m.length[0];x[24]=m.length[1];
    x[61]=m.age;
    assert(!m.depth);
    I row=1,up=7;int tags=0;
    for(int i=0;i<m.total;i++){
        const Link& c=m.link[i];
        int bytes[16]={c.l,c.r,c.stamp%256,c.stamp/256};
        for(int j=0;j<6;j++){
            bytes[4+j]=uint8_t(c.d[j]);
            bytes[10+j/2]+=c.frequency[j]*(j%2?16:1);
        }
        bytes[13]=c.pain;bytes[14]=c.hits;bytes[15]=c.index;
        if(c.index){assert(c.index<=m.full&&!(tags&(1<<c.index)));tags+=1<<c.index;}
        for(int value:bytes)row=scramble(row+value);
        for(int rem:c.part)row=scramble(row+rem);
    }
    assert(size_of(tags)==m.full);
    for(int j=0;j<2;j++)for(int i=0;i<m.length[j];i++){
        auto& c=m.column[j][i];
        up=scramble(up+c.center+4096u*c.recent+0x2020201u*c.trained);
        for(int score:c.preference)up=scramble(up+score);
    }
    x[43]=int(row);x[44]=int(up);
}
} // namespace audit
