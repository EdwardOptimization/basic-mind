#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <type_traits>
#include <unistd.h>

// Each thread owns its position in the run. One write per failure keeps
// diagnostics from different workers distinct even on a concurrent abort.
namespace diag42 {
using U128=unsigned __int128;
struct Location {
    const char* phase="startup";
    const char* stage="setup";
    int config=-1,cluster=-1,world=-1,variant=-1,tick=-1,probe=-1,cell=-1,side=-1,species=-1,basin=-1;
};
inline thread_local Location here;
inline void locate(const char* stage,int t=-1,int probe=-1){
    here.stage=stage;here.tick=t;here.probe=probe;
    here.cell=here.side=here.species=here.basin=-1;
}
inline void identify(int code,int cluster,int w,int v){
    here.config=code;here.cluster=cluster;here.world=w;here.variant=v;
    locate("setup");
}
template<typename T> inline std::string display(T v){
    std::ostringstream s;
    if constexpr(std::is_same_v<T,U128>){
        s<<"0x"<<std::hex<<std::setw(16)<<std::setfill('0')<<uint64_t(v>>64)<<std::setw(16)<<uint64_t(v);
    }else if constexpr(std::is_same_v<T,uint8_t>||std::is_same_v<T,int8_t>)s<<int(v);
    else s<<std::setprecision(20)<<v;
    return s.str();
}
[[noreturn]] inline void fail(const char* name,std::string a,std::string b,const char* f,int l){
    auto& p=here;
    char buf[3072];
    int n=std::snprintf(buf,sizeof(buf),
        "HARD_CHECK phase=%s config=%d cluster=%d world=%d variant=%d stage=%s tick=%d probe=%d cell=%d side=%d species=%d basin=%d check_name=\"%s\" lhs=%s rhs=%s file:line=%s:%d\n",
        p.phase,p.config,p.cluster,p.world,p.variant,p.stage,p.tick,p.probe,p.cell,p.side,p.species,p.basin,
        name,a.c_str(),b.c_str(),f,l);
    if(n>0){auto result=::write(STDERR_FILENO,buf,n>=int(sizeof(buf))?sizeof(buf)-1:size_t(n));(void)result;}
    std::abort();
}
} // namespace diag42
#define HARD_COMPARE(name,lhs,op,rhs) do{const auto _diag_l=(lhs);const auto _diag_r=(rhs); \
    if(!(_diag_l op _diag_r))::diag42::fail((name),::diag42::display(_diag_l),::diag42::display(_diag_r),__FILE__,__LINE__); \
}while(false)
#define EXACT(name,lhs,rhs) HARD_COMPARE(name,lhs,==,rhs)
#define REQUIRE(expr) do{if(!(expr))::diag42::fail(#expr,"false","true",__FILE__,__LINE__);}while(false)

// Also retain an addressable diagnostic for checks inside immutable headers.
extern "C" [[noreturn]] void __wrap___assert_fail(const char* exp,const char* file,unsigned line,const char*){
    diag42::fail(exp,"false","true",file,int(line));
}

