// Narrow host interface for offline shadow observations. No simulator or actuator dependencies.
#include "mg1_cell.h"
#include <new>

namespace {
struct Observer {
    mg1::Policy policy;
    mg1::Brain body;
};
static_assert(sizeof(mg1::Brain)==604);
}
extern "C" {
Observer *shadow_open(const int8_t *bytes, size_t length) {
    if (!bytes || length != mg1::GENES) return nullptr;
    const uint32_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1) return nullptr;
    for (size_t j=0;j<length;j++) if (bytes[j]<-32 || bytes[j]>32) return nullptr;
    Observer *o = new (std::nothrow) Observer{};
    if (o) memcpy(o->policy.data,bytes,mg1::GENES);
    return o;
}
void shadow_close(Observer *o) { delete o; }
void shadow_clear(Observer *o) { if (o) o->body=mg1::Brain{}; }
int shadow_sample(Observer *o, uint32_t a, uint32_t b, uint32_t c, uint32_t coin, int32_t *out) {
    if (!o || !out || (a|b|c)>mg1::low24 || o->body.pending>=2 || o->body.clock>=65535) return -1;
    auto& bdy=o->body;
    auto d=bdy.act(o->policy,0,{a,b,c},coin);
    const int32_t v[] = {d.ticket.motor,d.greedy,d.changed,d.resisted,int(d.mask),
                         d.ticket.id,d.ticket.first,d.ticket.second,d.formed,d.retired,
                         d.va,d.vb,bdy.heap.used,bdy.heap.load(),bdy.pending};
    memcpy(out,v,sizeof(v));
    return 0;
}
// Unchosen actions cannot supply credit. Discard all tickets on a mismatch or missing outcome.
int shadow_finish(Observer *o, int count, int first, int second, int value, int32_t *out) {
    if (!o || !out || count<1 || count>2 || count!=o->body.pending || first<0 || first>=mg1::K ||
        (count==2 && (second<0 || second>=mg1::K)) || value < -48 || value>24) return -1;
    auto& b=o->body;
    const bool same=b.waiting[0].motor==first && (count<2 || b.waiting[1].motor==second);
    mg1::Receipt r=b.settle(same?value:0,0);
    b.rest();
    int32_t v[]={int(same),r.credited,r.folded,r.bytes,r.edits,b.heap.load()};
    memcpy(out,v,sizeof(v));
    return 0;
}
void shadow_gap(Observer *o) { if(o) o->body.blank(0); }
void shadow_discard(Observer *o) { if(o) o->body.rest(); }
}
