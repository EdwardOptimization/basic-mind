// No world generator: hand-built contacts, local state transitions and arbitrary rewards.
#include "field.h"
#include "scalar.h"
#include <iostream>
#include <cstring>
#include <random>
using namespace d118;
constexpr U C1=4095u<<12,C2=63u<<12;
static void add(Brain& b,int i,int a,int c,int motor,int value,int flags){
    b.heap.assign(i,a,c,true,false,false);
    Node n=b.heap.get(i);
    b.heap.release(n,true);
    n.visits=5;n.q[motor]=S(value);n.mark(motor,4);n.when=1;
    b.heap.put(i,n);b.tags[i]=uint16_t(motor|flags);
}
static Brain example(){
    Brain b{};
    b.left.used=1;b.right.used=3;
    b.right.cells[1].key=b.right.cells[1].previous=4095;
    b.right.cells[2].key=b.right.cells[2].previous=63;
    add(b,0,0,0,1,19,SLEEP);
    add(b,1,0,1,2,22,SLEEP);
    add(b,2,0,0,3,20,0);
    add(b,3,0,2,4,21,0);
    for(int i=0;i<4;i++)b.tags[i]=uint16_t(pair_with(b.tags[i],i^1));
    return b;
}
static Action touch(Brain& b,int mode,U input){
    Policy p{};p.mode=mode;
    return b.act(p,{input,input,input},77);
}
static void assess(bool cond,const char *label){
    if(!cond){std::cerr<<label<<" failed\n";std::abort();}
}
static void contract(int mode){
    auto b=example();
    for(int i=0;i<4;i++){
        auto a=touch(b,mode,0),c=touch(b,mode,C2);
        assert(a.ticket.id==2&&a.ticket.motor==3&&c.ticket.id==3&&c.ticket.motor==4);
        if(i==1||i==3){
            assert(a.ticket.h&CHECK);assert(c.ticket.h&LINKED);
        }
        auto r=b.settle(i==1?24:2,mode);
        for(int k=0;k<2;k++){
            auto w=r.log[k];
            if(i==1){assert((w.flags&RESCUED)&&!(w.flags&PAUSED));}
            else{
                assert(w.actual.power()==0&&(w.flags&PAUSED));
                if(i==3)assert(w.flags&SECOND);else assert(w.flags&FIRST);
            }
        }
    }
    assert((b.tags[2]&(SLEEP|TRIED))==(SLEEP|TRIED));
    assert((b.tags[3]&(SLEEP|TRIED))==(SLEEP|TRIED));
    for(int y:{24,2}){
        auto t=b;
        Action primary=touch(t,mode,0);Action rear=touch(t,mode,C1);
        assert(primary.ticket.id==0&&primary.ticket.motor==1&&primary.ticket.h&PROBE);
        assert(rear.ticket.id==1&&rear.ticket.motor==2&&(rear.ticket.h&LINKED)&&(rear.ticket.h&PROBE));
        auto reply=t.settle(y,mode);
        if(y==24){
            assert(reply.log[0].flags&RETURNED);assert(reply.log[1].flags&RETURNED);
            assert(!(t.tags[0]&SLEEP)&&!(t.tags[1]&SLEEP));
            assert((t.tags[2]&(TRIED|SPENT|SLEEP))==SLEEP);
            assert((t.tags[3]&(TRIED|SPENT|SLEEP))==SLEEP);
            assert(t.heap.used==4);
        }else{
            for(int q=0;q<2;q++)assert(reply.log[q].flags&FAILED&&!reply.log[q].actual.power());
            assert((t.tags[0]&SPENT)&&(t.tags[1]&SPENT));
            auto fresh=touch(t,mode,0);
            assert(fresh.formed&&fresh.ticket.id==4&&fresh.path&PARALLEL&&fresh.path&RETRY_SPENT);
            assert(!(fresh.ticket.h&PROBE)&&fresh.ticket.motor!=1&&fresh.ticket.motor!=3);
            const auto n=t.heap.get(4);
            assert(!n.visits&&n.tail&&!t.tags[4]);
            for(auto x:n.q)assert(x==0);
        }
    }
    // A remembered partner must NOT bypass a mismatched physical contact.
    auto aliased=b;touch(aliased,mode,0);const auto equivalent=touch(aliased,mode,C2);
    assert(equivalent.ticket.second==1&&(equivalent.ticket.h&LINKED));
    assert(((C1^C2)&equivalent.mask)==0); // Different raw words, same masked address.
    auto leader=touch(b,mode,0);auto not_matching=touch(b,mode,0);
    assert(leader.ticket.h&PROBE);assert(not_matching.ticket.second!=1);assert(!(not_matching.ticket.h&LINKED));
    assert(not_matching.ticket.id!=1);
}
static void shield(){
    auto a=example(),b=a;
    a.left.cells[0].q[3]=b.left.cells[0].q[3]=-8;
    a.right.cells[0].q[3]=b.right.cells[0].q[3]=1;
    auto raw=touch(a,2,0),protected_read=touch(b,3,0);
    assert(raw.ticket.id==protected_read.ticket.id&&raw.ticket.motor==3&&protected_read.ticket.motor==3);
    assert(raw.va==-8&&raw.vb==1);
    assert(protected_read.va==20&&protected_read.vb==20);
    assert(raw.leader==protected_read.leader&&protected_read.path&SHIELD);
    Brain newborn{};
    newborn.left.used=newborn.right.used=1;newborn.left.cells[0].q[3]=19;
    Policy p{};p.data[64/4+2*5]=4;p.mode=3;
    const auto event=newborn.act(p,{0,0,0},77);
    assert(!(event.path&SHIELD)&&event.ticket.motor==3&&event.va==19);
}
static void eviction(){
    auto b=example();
    for(int j=4;j<16;j++)add(b,j,0,1,j==14?0:1,20,SLEEP);
    // All entries started compact; create one plastic, nonreplaceable pending slot.
    b.tags[14]=0;
    b.heap.assign(15,0,0,false,true,false);
    b.tags[15]=0;b.pending=1;b.waiting[0].id=15;
    b.tags[14]=uint16_t(pair_with(0,11));b.tags[11]=uint16_t(pair_with(b.tags[11],14));
    Action e{};Policy p{};p.mode=3;
    int id=b.location(p,1,2,0,e);
    assert(id==14&&e.retired&&(e.path&COMPACT));
    assert(partner(b.tags[11])==-1&&b.tags[14]==0);
    assert(b.heap.load()==262&&b.heap.used==16&&b.heap.young==1);
}
static void compare(){
    std::mt19937 gen(118591);
    int calls=0,alerts=0,quiet=0;
    for(int trial=0;trial<64;trial++)for(int mode=0;mode<4;mode++){
        Brain b{};
        Policy p{};p.mode=mode;
        audit::Recipe ref{};ref.cut=mode;
        for(auto& x:ref.edge)x=int(gen()%17)-8;
        if(trial%5==2)for(auto& x:ref.edge)x=0;
        std::memcpy(p.data,ref.edge,200);
        audit::Machine m{};
        int numbers[96]{};
        for(int t=0;t<512;t++){
            U fast[2][36]{},other[2][36]{};
            for(int j=0;j<2;j++){
                int group=trial%4;
                U x=group==0?gen()&low24:group==1?0u:U(gen()%6)*0x1b5cdu&low24;
                if(group==3)x=(x&4095u)|(j?C1:0);
                U noise=(group>=2)?(gen()&2047u):0;
                Contact sense={x,x^noise,x};
                U coin=gen();
                auto a=b.act(p,sense,coin);
                auto ee=m.choose(ref,0,{x,x^noise,x},coin);
                log_event(fast[j],sense,b,a,coin);
                audit::record(other[j],m,ee,{x,x^noise,x},coin);
                if(j==0){
                    log_end(fast[j],0,0,17,Receipt{},b);
                    audit::logged(other[j],m,0,0,17,audit::Result{});
                }
                for(int h=0;h<16;h++)if(b.tags[h]!=m.link[h].bits()){
                    std::cerr<<"allocation "<<mode<<" "<<trial<<" "<<t<<" "<<j<<" "<<h<<" "<<b.tags[h]<<" "<<m.link[h].bits()<<"\n";std::abort();
                }
                assert(b.heap.load()<=264&&b.heap.load()==m.bytes());
            }
            const int levels[]={2,2,4,24,24,-48};
            int y=levels[gen()%6];
            auto r=b.settle(y,mode);
            auto sr=m.pay(y,mode,numbers);
            log_end(fast[1],y,y,26,r,b);
            audit::logged(other[1],m,y,y,26,sr);
            for(int j=0;j<2;j++){
                write_log(fast[j],r.log[j],r.sweep,r.book);
                std::copy(sr.check[j].begin(),sr.check[j].end(),other[j]+20);
                other[j][35]=sr.digest;
                for(int k=0;k<36;k++)if(fast[j][k]!=other[j][k]){
                    std::cerr<<"field error mode/trial/t/j/k/got/want "<<mode<<" "<<trial<<" "<<t<<" "<<j<<" "<<k
                             <<" "<<fast[j][k]<<" "<<other[j][k]<<"\n";
                    std::abort();
                }
                ++calls;alerts+=bool(r.log[j].flags&FIRST);quiet+=bool(r.log[j].flags&SECOND);
            }
            assert(!m.depth&&!b.pending);
            for(int h=0;h<b.heap.used;h++){
                const auto& node=m.link[h];auto n=b.heap.get(h);
                assert(b.tags[h]==node.bits()&&n.a==node.l&&n.b==node.r&&n.tail==node.index);
                if(node.other)assert(node.other<=m.total&&m.link[node.other-1].other==h+1);
                for(int f=0;f<6;f++){
                    assert(node.d[f]==n.q[f]&&node.part[f]==b.heap.extra(n,f)&&node.frequency[f]==n.seen(f));
                }
            }
        }
    }
    assess(alerts>0&&quiet>0,"strike coverage");
    std::cout<<calls<<" mock actions x 36 words match. first "<<alerts<<" second "<<quiet<<"\n";
}
int main(){
    contract(2);contract(3);shield();eviction();
    std::cout<<"two hits, hit recovery, sleep, coupled wake, rejected wake, fresh slot, contact mismatch, isolation, full heap OK\n";
    std::cout<<"brain "<<sizeof(Brain)<<" heap "<<SPACE<<" genes "<<GENES<<" ticket "<<sizeof(Ticket)<<"\n";
    compare();
}
