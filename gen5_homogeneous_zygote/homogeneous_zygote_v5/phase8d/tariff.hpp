#pragma once
#include "socket.hpp"
namespace meter {
using tide::Pool;
inline int joins(const Pool& p){return 2+p.created/4+p.bonded;}
inline int live(const Pool& p){return tide::peripheral(p)/4+p.bonded-p.pruned;}
struct Before{
    int born,links;
    explicit Before(const Pool& p):born(p.divisions),links(joins(p)){}
    // 16 scalar synapses per 8B rental block. 4 per live 8C cable.
    int tax(const Pool& p,bool first)const{
        return 3*p.n+(live(p)+3)/4+320*(p.divisions-born)+5*(joins(p)-links+2*int(first));
    }
};
}
