// Independent scalar interpreter, decisions, payment and physical process.
// No GPU headers, energy.h, mg2.h or field implementation.
#include "witness.h"
#include "legacy/scalar.h"
#include <cstring>
namespace check2 {
struct Block {
    int table[3][6][6];
    void build(I seed,int h){
        const int thorn=int(random(seed,h,410)%5)+1;
        int available[4]{},picked[3]{};
        int here=thorn;
        for(int& card:available){
            here=here==5?1:here+1;card=here;
        }
        for(int p=0;p<3;p++){
            int rank=int(random(seed,h,411+p)%(4-p));
            for(int& card:available){
                if(!card)continue;
                if(rank--==0){picked[p]=card;card=0;break;}
            }
            assert(picked[p]&&picked[p]!=thorn);
        }
        assert(picked[0]!=picked[1]&&picked[1]!=picked[2]&&picked[2]!=picked[0]);
        int bad=int(random(seed,h,414)%5)+1;
        const int stride=int(random(seed,h,415)%4)+1;
        for(int u=1;u<=5;u++){
            int good1=(bad==5)?1:bad+1;
            int good2=good1%5+1;
            for(int state=0;state<3;state++){
                bool right=h<2?u==picked[state]:(u==picked[0]||u==picked[1]);
                for(int v=1;v<=5;v++){
                    int label=0;
                    if(v==bad||u==thorn)label=-1;
                    else if(right&&(v==good1||v==good2))label=1;
                    table[state][u][v]=label;
                }
            }
            bad+=stride;if(bad>5)bad-=5;
        }
    }
};
struct Circuit{
    Scene data;
    Block table[5];
    I failure;
    int borders[6],epoch=0,space=0,texture=0,first=0,lane=0,rule=0,rest=0;
    bool open=false;
    Circuit(const Scene& w,bool windfall,int horizon):data(w){
        for(int area=0;area<5;area++)table[area].build(w.seed,area);
        failure=damaged(w,0);
        for(int i=1;i<7;i++)borders[i-1]=192*i+int(random(w.seed,i,405)&31);
        assert(borders[0]==int(w.offset)&&horizon==int(w.total)*4);
        rest=windfall?borders[0]:horizon;
    }
    Sense observation(int t,int){
        const int j=t/4;
        if(t%4==0){
            if(data.mode!=3&&epoch<(data.mode==1?6:2)&&j==borders[epoch])++epoch;
            rule=data.mode==2?epoch:epoch%2;
            space=int(random(data.seed,j,403)%2);
            lane=0;open=false;
        }
        int a=(t%4<2)?space:lane;
        int b=(t%2)?first+1:0;
        if(data.mode==3)a=b=0;
        return read_surface(data,t,a,b,failure);
    }
    Outcome step(int t,int m,int){
        if(!(t%2)){first=m;return Outcome{};}
        bool end=t%4==3;int j=t/4;
        bool easy=data.mode==3||j>=rest;
        int award=0;
        if(!first||!m)award=1;
        else{
            int code=table[end?lane:space].table[rule][first][m];
            if(easy)award=end?40:28;
            else if(code<0)award=(random(data.seed,j,end?421:420)&31)?-48:-192;
            else if(code&&(!end||open))award=end?(rule?24:40):(rule?16:28);
            else award=2;
        }
        if(!end){
            open=award==28||award==16;
            int r=(first-m+6)+int(random(data.seed,space,418)%3);
            lane=2+(r%3);
        }
        return {award,true};
    }
};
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
struct Historical {
    audit::Recipe recipe;
    audit::Machine actor;
    int energy;
    int awake()const{
        int count=0;
        for(int j=0;j<actor.total;j++)count+=!actor.link[j].sleeping;
        return count;
    }
    int banks()const{return actor.length[0]+actor.length[1];}
    int volume()const{return actor.bytes();}
    Intention think(const DNA&,Sense s,I coin,int){
        Intention r{};
        auto d=actor.choose(recipe,0,{{s.v[0],s.v[1],s.v[2]}},coin);
        r.code=d.code;r.mask=d.keep;r.candidate=d.arm;r.selected=d.arm;r.runnerup=d.plain;
        r.position=d.left+8*d.right;r.idx=d.link;r.older=actor.link[d.link].hits;r.prior=actor.depth-1;
        r.birth=d.birth+d.loss;r.replace=d.loss;r.woke=(d.reason>>3)&1;
        r.parallel=(d.note[2]>>2)&1;
        r.selection=d.note[2];r.auxiliary=d.note[3];r.rollup=d.signature;
        r.alpha=join(d.good,d.bad,d.prior,d.reason+d.context);
        return r;
    }
    Payment collect(const DNA&,int value,int){
        int stats[96]{};
        auto receipt=actor.pay(value,recipe.cut,stats);
        Payment res{};res.paid=receipt.writes;res.folded=receipt.shrinks;
        for(int k=0;k<2;k++){
            res.change[k]=receipt.check[k][3];
            res.asleep+=(res.change[k]>>27)&1;
        }
        return res;
    }
};
struct Assignment {int previous,omission,after;};
extern "C" int relay(const DNA* genes,const Assignment* map,const Scene* records,int width,int n,int length,
                     Book* result,Frame* trace,Document* snap){
    #pragma omp parallel for schedule(dynamic,4)
    for(int i=0;i<n*width;i++){
        int a=i/n;
        Circuit arena(records[i%n],map[a].after,length);
        Book stats{};
        if(map[a].previous){
            Historical b{};
            b.recipe.cut=map[a].previous==1?0:3;
            std::copy_n(genes[a].data(),200,b.recipe.edge);
            follow(b,arena,genes[a],length,0,arena.borders[0]*4,stats,trace+size_t(i)*length);
        }else{
            Documented b{};b.target=&snap[i];b.from=arena.borders[0]*4;
            follow(b,arena,genes[a],length,map[a].omission,b.from,stats,trace+size_t(i)*length);
        }
        result[i]=stats;
    }
    return 0;
}
} // check2

