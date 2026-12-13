#pragma once
// Financial replay from a four-word log only. No body, sampling or simulator headers.
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <cstddef>
namespace receipt {
struct Record{
    uint32_t a,b,forecast,c;
    int act_word()const{return a&7;}
    int pay()const{return (a>>3)&1;}
    int value()const{return int((a>>4)&511)-int((a>>4)&512);}
    int fatal()const{return (a>>14)&7;}
    int parents()const{return (a>>17)&31;}
    int awake()const{return (a>>22)&31;}
    int mind()const{return (a>>27)&1;}
    int veto()const{return (a>>28)&1;}
    int present()const{return (a>>29)&1;}
    int used()const{return b&1023;}
    int first()const{return (b>>10)&7;}
    int second()const{return (b>>13)&7;}
    int selected()const{return (b>>16)&7;}
    int grow()const{return (b>>19)&1;}
    int evict()const{return (b>>20)&1;}
    int wake()const{return (b>>21)&1;}
    int change()const{return (b>>22)&1;}
    int sleep()const{return (b>>23)&3;}
    int retire()const{return (b>>25)&3;}
    int issued()const{return (b>>27)&3;}
    int scar()const{return (b>>29)&1;}
    int branch()const{return (b>>30)&1;}
    int updated()const{return b>>31;}
    int current()const{return c&1023;}
    int count()const{return (c>>10)&31;}
    int known()const{return (c>>15)&1;}
    int accurate()const{return (c>>16)&1;}
    int neutral()const{return (c>>17)&1;}
    int where()const{return (c>>18)&63;}
    int previous()const{return c>>24;}
    int fee()const{return parents()+2*awake();}
    int cost()const{return !act_word()?0:act_word()==1?24:80;}
    bool touched()const{return present()&&(!fatal()||fatal()==4);}
    int balance_change()const{return 64*value()-40-fee()-6*mind()-cost();}
};
static_assert(sizeof(Record)==16);
inline void need(bool x){if(!x)throw std::logic_error("inconsistent bill");}
struct Account {
    int total[36]{};
    int fuel=32768,nb=0,depth=0,load=0,live=0;
    uint32_t state=123;
    void step(Record e){
        int& dead=total[26];
        if(dead){
            need(!(e.a|e.b|e.forecast|e.c));return;
        }
        need(e.present()&&e.awake()==live&&e.used()==load);
        load=e.current();live=e.count();
        need(load<=464&&live<=16&&e.parents()<=16&&e.selected()<=5);
        need((e.veto()?e.second():e.first())==e.selected());
        need(e.veto()<=e.mind()&&(e.mind()||!e.forecast));
        const int after_rent=fuel-40-e.fee();
        const int after_thinking=after_rent-e.mind()*6;
        const int before_food=after_thinking-e.cost();
        fuel+=e.balance_change();
        dead=after_rent<=0?1:after_thinking<=0?2:before_food<=0?3:fuel<=0?4:0;
        need(dead==e.fatal()&&e.act_word()==(after_thinking>0?e.selected()+1:0));
        need((after_rent>0||!e.mind())&&(before_food>0||!(e.pay()||e.value())));
        need(e.pay()||!e.value());
        if(e.touched())++depth;
        need(depth<=2);
        if(dead||!e.pay())need(!e.issued());
        else depth=0;
        uint32_t u=state+nb+65536u*e.act_word()+59u*e.value()+101u*fuel+17u*dead;
        u=(u^(u>>16))*0x7feb352d;u=(u^(u>>15))*0x846ca68b;
        state=u^(u>>16);
        ++nb;
        total[3]+=e.touched();total[5]+=e.fee();total[7]+=e.cost();
        if(e.value()>=0)total[8]+=e.value()*64;else total[9]-=e.value()*64;
        total[10]+=e.value()>=12;total[11]+=e.value()<0;
        total[12]+=e.mind();total[13]+=e.veto();
        total[14]+=e.change()+e.sleep();total[15]+=e.wake();total[16]+=e.evict();
        total[17]+=e.grow();total[18]+=e.updated();total[19]+=e.neutral();total[20]+=e.scar();
        total[21]+=e.awake();total[22]+=e.used();total[23]+=e.pay();
        total[24]=std::max(total[24],load);total[25]=std::max(total[25],live);
        total[29]+=e.branch();total[30]+=e.known();total[31]+=e.accurate();total[32]+=e.retire();
        total[33]+=e.issued();total[34]+=e.value()<=-192;
    }
    void settle(){
        need(total[26]||!depth);
        total[0]=fuel;total[1]=std::max(0,fuel-32768);
        total[2]=nb;total[4]=40*nb;total[6]=6*total[12];
        total[27]=!total[26];total[28]=int(state);
        need(32768-total[4]-total[5]-total[6]-total[7]+total[8]-total[9]==fuel);
    }
};
}

