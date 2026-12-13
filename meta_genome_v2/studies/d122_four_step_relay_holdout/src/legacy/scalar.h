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
using Vec=std::array<int,3>;
inline Vec pattern(int k){
    if(k==1)return Vec{2,1,1};
    if(k==2)return Vec{1,2,1};
    return Vec{1,1,1};
}
inline int mul(Vec a,Vec b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline I bundle(const Vec& v,int extra){
    return concat(v[0],v[1],v[2],extra);
}
inline I imprint(const Arr& c){
    I k=0;
    for(int i=5;i>0;i--)k=8*k+c[i];
    return k;
}
struct Link{
    int l,r,stamp;
    Arr d,frequency,part,memory;
    int pain,hits,index;
    int best,other; // one-based partner or zero
    bool sleeping,used,fault,exhausted;
    bool ready()const{return !index&&hits>3;}
    bool trusted()const{return ready()&&best&&d[best]>=12;}
    I bits()const{
        return imprint(memory)+best+8*other+256*sleeping+512*used+1024*fault+2048*exhausted;
    }
};
struct Event{
    int link,left,right,arm,good,bad,prior;
    int plain,attempt,blocked,birth,loss,amount,safety,a,b,read;
    I code,keep,signature,information;
    int context,reason;
    I note[7];
};
struct Result{int writes,shrinks,updates,substeps; std::array<I,8> check[2]; I digest;};
struct Machine{
    std::array<int,24> disagreement,variation;
    I previous;
    int age;
    int length[2];
    Cell column[2][8];
    Link link[16];
    int total,full;
    int most_recent,residual,danger,satiety,surprise;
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
    I digest(I id)const{
        for(auto& l:link)id=scramble(id+l.bits());
        return id;
    }
    void separate(int i){
        if(link[i].other)link[link[i].other-1].other=0;
        link[i].other=0;
    }
    int bind(const Recipe& p,Event& e,int err){
        const bool split=p.cut>=2;
        e.read=total;
        int pos=-1,keep=-1,desire=-1;
        int kick=-1,weight=-100000,stage=99;
        int wait=0,oldest=-1,most_recent_time=-1,disabled=0,carry=0;
        bool failed=false;
        const int held=depth?pending[0].link:-1;
        if(split&&depth){
            auto prev=pending[0];
            auto& from=link[prev.link];
            if((prev.reason&12)&&prev.arm==from.best)carry=from.other;
        }
        for(int j=0;j<total;j++){
            auto& c=link[j];
            int same=(e.left==c.l)+(e.right==c.r);
            int f[8]={8,same*8,min(16,(age-c.stamp)/4),min(16,c.hits),size_of(c.pain)*4,
                      int(c.index!=0)*8,err,total};
            if(split&&j==held)continue;
            if(!c.sleeping){
                int fit=same*256+f[3]+(c.best?32:0)+(c.fault?64:0);
                if(fit>keep){pos=j;keep=fit;desire=product(p,f,184,8);}
            }else if(same==2){
                ++wait;
                if(c.used)disabled|=1<<c.best;
                if(c.exhausted)failed=true;
                if(c.trusted()&&!c.used&&most_recent_time<c.stamp){oldest=j;most_recent_time=c.stamp;}
            }
            if(j==held||(!split&&!c.index&&bytes()+6>264))continue;
            int category=0;
            if(c.best){
                category=1;
                if(c.ready()){
                    category=2;
                    if(c.other&&link[c.other-1].sleeping)category=3;
                    if(c.sleeping)category=same==2?4:3;
                }
            }
            int value=product(p,f,192,8);
            if(category<stage||(category==stage&&value>weight)){
                kick=j;stage=category;weight=value;
            }
        }
        bool match=false;
        if(carry&&carry-1!=held){
            const Link& partner=link[carry-1];
            if(partner.l==e.left&&partner.r==e.right&&partner.best&&
               (!partner.sleeping||(!partner.used&&!failed))){
                pos=carry-1;match=true;
            }
        }
        e.note[1]=concat(disabled,wait,oldest+1,carry);
        e.note[2]=64*failed+128*match;
        bool add=false;
        if(!match&&keep<512){
            if(oldest>=0&&!failed)pos=oldest;
            else if(pos==-1||desire>0||wait||link[pos].best)add=true;
        }
        I prior=0;
        if(add){
            bool newborn=(total<16&&bytes()+(split?16:22)<=264);
            if(kick!=-1||newborn){
                if(newborn){
                    pos=total++;
                    e.birth=1;
                }else{
                    pos=kick;
                    prior=link[pos].bits();
                    if(link[pos].best)e.note[2]+=8;
                    if(link[pos].sleeping)e.note[2]+=16;
                    e.loss=1;
                    separate(pos);detach(pos);
                }
                link[pos]=Link{};
                link[pos].l=e.left;link[pos].r=e.right;
                if(bytes()+6<=264)link[pos].index=++full;
                else e.note[2]+=2;
                if(wait)e.note[2]+=4;
            }
        }
        assert(pos>=0&&pos<16&&bytes()<=264);
        e.note[0]=link[pos].bits()+(prior<<16);
        e.note[5]=concat(link[pos].hits,link[pos].index,16,e.read);
        e.note[6]=digest(1);
        return pos;
    }
    Event choose(const Recipe& p,I f,Sample raw,I coin){
        Event e{};encode(raw,e,f);
        int dev=0;
        e.left=lookup(0,e,dev);e.right=lookup(1,e,dev);
        dev=min(dev*4,16);
        int pos=e.link=bind(p,e,dev);
        Link& l=link[pos];
        int dt=min(16,age-l.stamp);l.stamp=age;
        int peak=max(4,*std::max_element(l.d.begin()+1,l.d.end()));
        int high[3]={32,32,32},wins[3]={0,0,0},low[3]={1023,1023,1023};
        e.good=e.bad=8;e.prior=4;
        e.context=(satiety-surprise>4)?1:(satiety-surprise< -4)?2:3;
        Vec signal=pattern(e.context);
        bool same=e.left==l.l&&e.right==l.r;
        e.information=concat(l.d[0],4,same,l.ready());
        bool self=p.cut==3&&l.trusted()&&same;
        bool mute=p.cut>=2&&same&&!l.best&&l.hits<4&&(e.note[1]%256!=0);
        e.note[2]+=self+32*mute;
        e.reason=4*l.fault+8*l.sleeping+16*((e.note[2]/128)%2);
        assert(!l.sleeping||(!l.used&&same&&!(e.note[2]&64)));
        int lead=l.best;
        e.note[4]=concat(lead,l.d[lead],column[0][l.l].preference[lead],column[1][l.r].preference[lead]);
        for(int j=1;j<=5;j++){
            int q=l.d[j],n=l.frequency[j]%(f&1024?8:16);
            int a=f&1?0:column[0][l.l].preference[j];
            int b=f&1?0:column[1][l.r].preference[j];
            int alternate=nearest(mul(signal,Vec{a,b,q}),signal[0]+signal[1]+1);
            if(p.cut==1&&same&&l.memory[j])q=alternate;
            I data=concat(a,b,self?q:a,self?q:b);
            if(self)a=b=q;
            bool hurt=!(f&256)&&((l.pain>>j)&1);
            int u[20]={8,q,peak,n,int(n==0)*8,min(l.hits,16),a,b,most_recent,residual,f&256?0:danger,
                       hurt?8:0,dev,dt,min(16,total),bound(a-b)};
            if(!(f&262144))for(int i=0;i<4;i++)u[16+i]=bound(product(p,u,i*16,16)/16);
            int resp[6];for(int i=0;i<6;i++)resp[i]=product(p,u,64+20*i,20);
            I check=e.signature+I(alternate);
            constexpr I primes[6]={3,5,7,11,13,17};
            for(int i=0;i<6;i++)check+=primes[i]*I(resp[i]);
            e.signature=scramble(check);
            int am=f&65536?0:bound(resp[2]/16,0,4),bm=f&65536?0:bound(resp[3]/16,0,4);
            int price=hurt?8*bound(resp[1]/8,0,48):0;
            constexpr int curve[16]={8,5,3,3,2,2,2,2,1,1,1,1,1,1,1,1};
            int bonus=f&128?0:curve[n]*bound(resp[0]/8,0,48);
            if(f&4096)bonus=scramble(coin+17*j)<(1u<<29)?128:0;
            int value=q*8+(a-q)*am+(b-q)*bm;
            int scores[3]={value-price+bonus,value-price,value+bonus};
            e.attempt|=int(bonus>0);
            if(e.reason){
                if(j!=lead)continue;
                scores[0]=scores[1]=scores[2]=1000000;
            }else if(mute&&((e.note[1]>>j)&1))continue;
            int tie=int(scramble(coin+31*j)%1024);
            for(int k=0;k<3;k++)if(scores[k]>high[k]||(scores[k]==high[k]&&tie>low[k])){
                high[k]=scores[k];low[k]=tie;wins[k]=j;
                if(k==0){
                    e.information=concat(l.d[j],q,same,l.ready());e.note[3]=data;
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
    Result pay(int y,I program,int* numbers){
        assert(y&&depth==2);
        Result r{};
        const bool branch=program>=2;
        const int goal=bound(y,-8,24);
        bool earns[2]{};
        for(int k=0;k<2;k++){
            const Event& e=pending[k];
            Link& cell=link[e.link];
            int m=e.arm;
            auto& u=column[0][e.left];
            auto& v=column[1][e.right];
            const bool same=e.left==cell.l&&e.right==cell.r;
            const bool protect=m&&same&&(branch?(cell.trusted()&&cell.best==m):(!cell.index&&cell.memory[m]));
            const bool probe=e.reason&8;
            const bool success=earns[k]=y>=12&&m&&same;
            const I before=cell.bits();
            const I evidence=concat(cell.hits,cell.index,cell.d[cell.best],same);
            int flags=protect+64*success;
            bool stop=false;
            if(!branch){
                if(success&&!cell.memory[m])cell.memory[m]=e.context;
            }else if(success){
                if(probe)flags+=16;
                if(cell.fault)flags+=128;
                cell.best=m;cell.fault=false;cell.used=false;cell.sleeping=false;cell.exhausted=false;
            }else if(probe){
                assert(protect&&cell.sleeping);
                cell.exhausted=true;cell.used=true;
                stop=true;flags+=34;
            }else if(protect&&y<=4){
                stop=true;
                if(cell.fault){
                    flags+=10;
                    cell.fault=false;cell.sleeping=cell.used=true;
                }else{
                    flags+=6;cell.fault=true;
                }
            }
            int rate=cell.frequency[m]?(goal<cell.d[m]?e.bad:e.good):16;
            int initial=cell.d[m]*16+cell.part[m];
            int revised=initial+nearest((goal*16-initial)*rate,16);
            int approx=nearest(revised,16);
            Vec q={u.preference[m],v.preference[m],cell.d[m]};
            Vec answer={0,0,approx-q[2]};
            answer[0]=(u.trained&(1<<m))?nearest(goal-q[0],4):goal-q[0];
            answer[1]=(v.trained&(1<<m))?nearest(goal-q[1],4):goal-q[1];
            Vec shrink{};
            for(int f=0;f<3;f++)shrink[f]=nearest(answer[f],8);
            if(!stop){
                if(program==1&&protect){
                    u.preference[m]+=shrink[0];v.preference[m]+=shrink[1];cell.d[m]+=shrink[2];
                    u.trained|=1<<m;v.trained|=1<<m;
                }else{
                    u.change(m,goal);v.change(m,goal);cell.d[m]=approx;
                }
                if(cell.index)cell.part[m]=revised-16*approx;
                r.substeps+=cell.part[m]!=0;r.updates+=cell.d[m]!=q[2];
                cell.hits=min(cell.hits+1,255);
                cell.frequency[m]=min(cell.frequency[m]+1,15);
                if(y<=-24)cell.pain|=1<<m;else cell.pain&=~(1<<m);
                if(cell.index&&cell.hits>=4){detach(e.link);r.shrinks++;}
            }
            r.writes++;
            Vec applied={u.preference[m]-q[0],v.preference[m]-q[1],cell.d[m]-q[2]};
            for(int z=0;z<3;z++)assert(applied[z]+q[z]>=-8&&applied[z]+q[z]<=24&&(!stop||applied[z]==0));
            r.check[k]={bundle(q,goal),bundle(answer,rate),bundle(shrink,stop?0:rate),bundle(applied,flags),
                        before,I(u.center)+I(v.center)*65536u,evidence,concat(16,32,1,0)};
            for(int j=0;j<8;j++)numbers[71+j]+=(flags>>j)&1;
            numbers[69]+=16;
        }
        if(branch){
            for(int k=0;k<2;k++)if(earns[k]){
                const Event& sample=pending[k];
                for(int i=0;i<total;i++){
                    Link& c=link[i];
                    if(sample.left==c.l&&sample.right==c.r){
                        c.used=c.exhausted=false;
                        if(c.other){
                            Link& mate=link[c.other-1];
                            mate.used=mate.exhausted=false;
                        }
                    }
                }
            }
            const int first=pending[0].link,last=pending[1].link;
            if(earns[0])separate(first);
            if(earns[1])separate(last);
            if(earns[0]&&earns[1]&&first!=last){
                link[first].other=last+1;link[last].other=first+1;
            }
        }
        numbers[70]+=32;
        for(int k=0;k<2;k++)r.check[k][4]+=link[pending[k].link].bits()<<16;
        r.digest=digest(31);
        depth=0;
        most_recent=bound(y);residual=bound(y-pending[1].prior);
        danger=min(16,danger*3/4+12*int(y< -23));
        satiety=(3*satiety)/4+max(0,min(16,y-4));
        surprise=(3*surprise)/4+max(0,min(16,pending[1].prior-y));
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
    dst[16]=concat(e.context,e.reason,m.satiety,m.surprise);
    dst[17]=e.information;dst[18]=e.signature;dst[19]=concat(16,16,5,16);
    std::copy(e.note,e.note+7,dst+28);
}
inline void logged(I* dst,const Machine& m,int y,int feedback,int wait,const Result& r){
    if(!dst)return;
    dst[13]=concat(y,feedback,wait,r.writes);
    dst[14]=concat(r.shrinks,r.updates,r.shrinks*6+r.substeps*64,m.full);
    dst[15]=m.bytes();
}
inline void audit_step(int *x,const Machine& m,const Event& e,bool after){
    const auto& c=m.link[e.link];
    x[64]+=16;x[65]+=16;x[66]+=5;x[67]+=20;x[68]+=30;x[69]+=16;
    x[70]+=16;
    for(int j=0;j<8;j++)x[80+j]+=(e.note[2]>>j)&1;
    x[88]+=(e.reason&8)!=0;x[89]+=(e.reason&4)!=0;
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
    x[90]=int(m.digest(31));x[91]=m.satiety;x[92]=m.surprise;
    for(int i=0;i<m.total;i++){
        const auto& l=m.link[i];
        x[93]+=l.sleeping;x[94]+=l.other!=0;x[95]+=l.fault;
        if(l.other)assert(m.link[l.other-1].other==i+1&&l.other!=i+1);
        if(l.sleeping)assert(l.trusted()&&!l.fault);
    }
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
