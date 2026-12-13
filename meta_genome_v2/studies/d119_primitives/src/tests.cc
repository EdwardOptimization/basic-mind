#include "pasture.h"
#include "witness.h"
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
using namespace v2;
static void direct(Gene& g,int head,int pos,int val){
    auto* raw=reinterpret_cast<S*>(&g);raw[64+head*20+pos]=S(val);
}
static Gene curious(){
    Gene g{};direct(g,0,0,12);direct(g,11,0,8);return g;
}
struct Piece{
    Setting w{};
    int seen=0,acted=0,loss=0;
    Contact sense(int i,int){assert(i==seen++);return {0,0,0};}
    Result touch(int t,int m,int){
        assert(t==acted++);assert(m==0||t>0);return {t?2000:loss,1};
    }
};
struct Stub{
    int fuel,young,internal=0,committed=0,issued=0;
    int parents()const{return 0;} int active()const{return issued?0:young;}
    int load()const{return 0;}
    Decision act(const Gene&,Contact,U,int){
        Decision x{};if(issued)x.motor=1,x.flags=internal;
        issued++;return x;
    }
    Changes pay(const Gene&,int,int){committed++;return {};}
};
static void edges(){
    Gene g{};
    for(int k=1;k<=4;k++){
        Piece world{};world.loss=k==4?-511:-510;
        Stub b{};b.young=k==1?12:k==2?9:0;
        b.internal=k==2;
        Stats s{};Event f[4]{};
        run<true>(g,b,world,4,0,0,s,f);
        assert(s.v[DEATH]==k&&s.v[ALIVE]==0&&s.v[SURPLUS]==0&&s.v[ENERGY]<=0);
        assert(s.v[ENERGY]==(k==3?-56:0)&&s.v[MOVES]==1);
        assert(world.acted==1&&world.seen==(k==2||k==3?2:1));
        assert(b.committed==(k==4?0:1));
        assert(!s.v[INVALID]&&s.v[THINK]==(k==2?6:0));
        for(int t=s.v[TICKS];t<4;t++)for(U n:f[t].w)assert(n==0);
    }
    Piece world{};world.loss=-4;
    Stub b{};Stats count{};Event e[3]{};
    run<true>(g,b,world,1,0,0,count,e);
    assert(count.v[ALIVE]&&count.v[ENERGY]==START-320&&!count.v[SURPLUS]);
    count=Stats{};Stub second{};world=Piece{};world.loss=24;
    run<true>(g,second,world,1,0,0,count,e);
    assert(count.v[SURPLUS]==23*64);
    puts("ledger exact zero at living, planning and injury boundaries; unaffordable motor, no resurrection or posthumous food; reserve OK");
}
static void branches(){
    Brain b{};b.fuel=START;
    Gene g=curious();direct(g,8,8,12);direct(g,9,0,-8);direct(g,9,4,16);
    Contact x{1,1,1};
    auto first=b.act(g,x,121,0);int a=first.motor;assert(a&&first.formed);
    b.pay(g,24,0);auto last=b.act(g,x,122,0);assert(last.motor==a);
    auto shock=b.pay(g,-48,0);assert(shock.sleep==1);
    Slot h=b.pool.read(0);assert(h.off()&&h.q[a]==24&&h.pain[a-1]==16);
    auto next=b.act(g,x,551,0);
    assert(next.parallel&&next.slot==1&&b.pool.n==2);b.pay(g,0,0);
    bool woke=false;
    for(int i=0;i<24;i++){
        auto o=b.act(g,x,i+640,0);
        if(o.slot==0){assert(o.wake&&o.motor==a);woke=true;break;}
        b.pay(g,0,0);
    }
    assert(woke&&b.pool.read(0).q[a]==24);
    b.pay(g,24,0);
    auto frozen=b;
    direct(g,8,0,32);
    b.act(g,x,718,NO_BRANCH);b.pay(g,0,NO_BRANCH);
    frozen.act(g,x,718,NORMAL);frozen.pay(g,0,NORMAL);
    assert(b.active()>frozen.active());
    Brain z{};z.fuel=START;
    auto p=z.act(g,x,1,0);auto r=z.act(g,x,2,0);
    assert(r.slot==-1&&z.depth==2&&p.slot==0);
    auto back=z.pay(g,24,NORMAL);assert(back.paid==2&&!z.depth);
    puts("sleep preserves learned value; same touch admits sibling; old resident can wake without intervening food; split control and dual eligibility OK");
}
static Brain conditioned(){
    Brain b{};b.fuel=START;b.l.n=b.r.n=1;b.pool.create(0,0);
    Slot c=b.pool.read(0);c.q[1]=20;c.q[2]=10;c.mark=1;
    c.counts[0]=16;c.counts[1]=1;b.pool.put(0,c);return b;
}
static void mental(){
    Gene g{};direct(g,2,0,24);direct(g,6,0,8);direct(g,7,2,12);
    auto b=conditioned();Contact x{0,0,0},y{4095,4095,4095};
    assert(b.act(g,x,22,0).motor==1);
    b.pay(g,0,0);
    auto m=b.act(g,y,29,0);assert(m.signal>>27==1&&m.at==1);
    auto n=b.pool.read(0);assert(n.next[0]==65);
    b.pay(g,0,0);n.q[1]=20;b.pool.put(0,n);
    b.trace[1]=15<<10;
    auto c=b,d=b,e=b;
    auto o=b.act(g,x,88,NORMAL);
    auto p=c.act(g,x,88,NO_PLAN);
    auto q=d.act(g,x,88,BILL);
    e.trace[1]=0;
    auto changed=e.act(g,x,88,NORMAL);
    assert(o.before==1&&o.next==2&&o.motor==2&&o.flags==3);
    assert(p.before==o.before&&p.motor==1&&p.flags==0);
    assert(q.before==o.before&&q.motor==1&&q.flags==1&&q.options==o.options);
    assert(changed.motor==1&&changed.flags==1);
    Brain u=conditioned();u.trace[0]=3;
    auto v=u;g=Gene{};direct(g,1,0,32);direct(g,2,0,24);
    assert(u.act(g,x,222,0).motor==2&&v.act(g,x,222,NO_SHARE).motor==1);
    g=Gene{};direct(g,11,12,5);Brain rich{},poor{};
    rich.fuel=2*START;poor.fuel=START/2;Brain flat=rich;
    assert(rich.act(g,x,23,0).formed&&!poor.act(g,x,23,0).formed&&!flat.act(g,x,23,NO_FUEL).formed);
    g=Gene{};direct(g,11,13,-8);direct(g,11,0,5);auto load=conditioned();auto blocked=load;
    assert(load.act(g,y,78,0).formed&&!blocked.act(g,y,78,BLIND).formed);
    puts("neutral contact trains successor; predicted risk flips veto; paid rollback, danger sharing, energy and occupancy interventions OK");
}
static void stacktest(){
    Pool p{};
    for(int i=0;i<13;i++)p.create(i,i);
    assert(p.n==13&&p.extra==13&&p.occupied()==442);
    auto q=p.read(12);p.data[SPACE-q.tail*6+2]=7;
    for(int i=0;i<12;i++){
        auto s=p.read(i);p.unload(s);p.put(i,s);
        assert(p.fine(p.read(12),2)==7);
    }
    for(int i=13;i<15;i++)p.create(i,i);
    assert(p.n==15&&p.occupied()==438&&p.occupied()+28>SPACE);
    Brain full{};full.fuel=START;full.pool=p;
    full.l.n=full.r.n=8;
    full.l.p[7].key=full.r.p[7].key=4095;
    auto d=full.act(curious(),{0xffffff,0xffffff,0xffffff},38,0);
    assert(d.evicted&&full.pool.n==15&&full.load()<=464);
    auto tail=p.read(12);p.unload(tail);p.put(12,tail);
    p.create(15,15);
    assert(p.n==16&&p.occupied()==460);
    for(int i=0;i<1024;i++){
        p.create(i%16,i%64);
        assert(p.occupied()<=464&&p.n<=16);
    }
    puts("dense precision tail moved and released, 13 to 16 circuits, replacements OK");
}
static void mirror(){
    std::mt19937 r(119);
    unsigned moves=0,doubles=0,pauses=0;
    for(int i=0;i<192;i++){
        Brain b{};check2::Individual model{};
        Gene g{};check2::DNA dna{};
        for(auto& k:dna)k=int(r()%49)-24;
        memcpy(&g,dna.data(),304);
        for(int j=0;j<512;j++){
            int inbound=1000+r()%180000;
            b.fuel=model.energy=inbound;
            U a=mix(r()%30)&0xffffff,word=r();
            Contact touch{a,a^U(r()%16),a};
            int cut=i%7;
            auto p=b.act(g,touch,word,cut);
            auto q=model.think(dna,{{touch.x,touch.y,touch.z}},word,cut);
            assert(p.motor==q.selected&&p.slot==q.idx&&p.signal==q.record&&p.route==q.selection);
            assert(p.options==q.predict&&p.refuse==q.reject&&p.gate==q.proposal);
            assert(b.load()==model.volume()&&b.active()==model.awake());
            ++moves;
            bool delay=b.depth==1&&r()%3==1&&j<511;
            if(delay){++doubles;continue;}
            int results[]={0,1,2,24,-48,-192,40,16,0};
            int y=results[r()%9];
            auto paid=b.pay(g,y,cut);auto receipt=model.collect(dna,y,cut);
            pauses+=paid.sleep;
            assert(paid.paid==receipt.paid&&paid.delta[0]==receipt.change[0]&&paid.delta[1]==receipt.change[1]);
            assert(b.load()==model.volume()&&b.active()==model.awake()&&b.pool.extra==model.underway);
            for(int pos=0;pos<b.pool.n;pos++){
                auto s=b.pool.read(pos);auto& v=model.cells[pos];
                assert(s.at==v.address&&s.off()==v.sleeping&&s.tail==v.slot&&s.stress==v.pressure&&s.lead()==v.hit);
                for(int a=0;a<6;a++){
                    assert(s.count(a)==v.use[a]&&s.q[a]==v.reward[a]&&b.pool.fine(s,a)==v.rem[a]);
                    if(a)assert(s.next[a-1]==v.forecast(a)&&s.pain[a-1]==v.threat[a]);
                }
            }
        }
    }
    printf("synthetic scalar parity %u moves %u pending across next contact %u demotions on payment\n",moves,doubles,pauses);
}
int main(){
    edges();stacktest();branches();mental();mirror();
    printf("sizeof Brain %zu Gene %zu Pool payload %d\n",sizeof(Brain),sizeof(Gene),SPACE);
}
