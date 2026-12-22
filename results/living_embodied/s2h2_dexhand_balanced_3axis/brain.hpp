#pragma once
#include <algorithm>
#include <cassert>
#include <array>
#include <cmath>
#include <vector>
namespace infant {
constexpr int G = 72, K_MAX=32, J_MAX=2*K_MAX+12, K=K_MAX, J=J_MAX;
using Vec = std::array<double, 3>;
using Z = Vec;
using Field = std::array<double, 11>;
inline double soft(double x) { return x / std::sqrt(1 + x * x); }
inline double gate(double x) { return .5 + .5 * std::tanh(x); }
struct Gene {
  bool hebb, fixed, rel_match, grow, trunk, local, tactile;
  double theta;
  double W[2][2]{}, U[2][3]{}, alpha[2]{}, lr=0, gamma=0;
  double b[60]{}, leak, fast, slow, bal, trace, rate, rho, white,
      initial = 0, pull = 0, sharpen = 0, 
      base;
  explicit Gene(const float *g, int arm) : hebb(false), fixed(true), rel_match(true), grow(true), trunk(arm>=2), local(true), tactile(arm&1) {
    theta=grow ? .02+.38*gate(2.*std::tanh(.5*g[70])) : 0.;
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if ((j >= 52 && j <= 55))
        continue;
      if(fixed && j>=48 && j<=50){++pos;continue;}
      b[j] = 2 * std::tanh(.5 * g[pos++]);
    }
    {
      for (auto &row : W)
        for (double &z : row)
          z = 2.0 * std::tanh(.5 * g[pos++]);
      for (auto &row : U)
        for (double &z : row)
          z = std::tanh(.5 * g[pos++]);
      for (double &z : alpha)
        z = .04 + .94 * gate(2 * std::tanh(.5 * g[pos++]));
    }
    {
      lr=.002+.148*gate(2*std::tanh(.5*g[68]));
      gamma=.96*gate(2*std::tanh(.5*g[69]));

    }
    leak = .00001 + .00044 * gate(b[28] - .6);
    fast = .01 + .28 * gate(b[29]);
    slow = .0004 + .022 * gate(b[30]);
    bal = .015 + 1.8 * gate(b[31] - .85);
    trace = .48 + .51 * gate(.64 + b[34]);
    rate = .01 + .17 * gate(b[44] - .45);
    rho = .96 * gate(.72 + b[45]);
    white = std::sqrt(1 - rho * rho);
    initial = fixed ? .18 + 3.9 * gate(b[46]) : .18 + 1.64 * gate(b[46] - .45);
      pull = .006 * gate(b[47] - .55);
      if(!fixed) sharpen = .002 + .056 * gate(b[48]);
    base = .004 + .09 * gate(b[58] - .45);

  }
  // A single bias-free odd recurrent cell. Context holds even variables only.
  inline Vec change(double w, double s1, double s2, double ue, double ctx,
                    double tau) const {
    double z[4];
    for (int i = 0; i < 4; i++) {
      auto a = b + 4 * i;
      z[i] = soft(.003 * a[0] * w + .075 * a[1] * s1 + .16 * a[2] * s2 +
                  12 * a[3] * ue);
    }
    auto read = [&](int k) {
      return soft(b[k] * z[0] + b[k + 1] * z[1] + b[k + 2] * z[2] +
                  b[k + 3] * z[3]);
    };
    return {tau * (ctx * .038 * read(16) - leak * w),
            tau * fast * (read(20) - s1), tau * slow * (read(24) - s2)};
  }
};
struct Syn {
  double w = 0, s1 = 0, s2 = 0, e = 0, lag = 0;
};
inline double symlog(double x){return std::copysign(std::log1p(std::abs(x)),x);}
struct RmsSensor {
  double ms=0;
  double scale() const { return std::sqrt(ms) + 1e-7; }
  double read(double s,bool first,bool adapt) {
    if(first) ms=s*s;
    if(adapt) ms+=.005*(s*s-ms);
    return symlog(s/scale());
  }
};
struct Sensor{
  double mu=0, var=0;
  double scale()const{return std::sqrt(var)+1e-5;}
  double read(double s,bool first,bool adapt){
    if(first){mu=s;var=0;}
    if(adapt){double d=s-mu;mu+=.0005*d;var+=.005*(d*d-var);}
    return .20*symlog((s-mu)/scale());
  }
};
struct Channel {
  Sensor velocity, force; double load=0;
  double dq=0, out_ema=0;
  // NodePert tracks the same diagnostic mean without feeding it into learning.
  double eligibility(double out, double xi, bool adapt, const Gene &g){
    const double post_fluct=out-out_ema;
    if(adapt) out_ema+=g.rate*post_fluct;
    return g.hebb ? post_fluct : xi;
  }
  Syn syn[J]{};
  double q = 0, prev = 0, power = .0004, cross = .0004, r = 0, color = 0;
};
struct Brain {
  Gene g;
  int n;
  std::vector<Channel> a;
  int cap,active,cooldown=0;
  double nov=0,remodel_total=0;
  bool first_step=true;
  Sensor imu[8]{}, self[3]{};
  RmsSensor self_rms[3]{}, other_rms[3]{};
  Z rel{};
  double col=0, remodel=0, dither=0, atp=0, atp_active=0;
  double trunk_work=0,res_work=0,Vt=0,value[K]{},Vprev=0,delta=0,E=0,mod=0;
  Field last{},f_slow{};
  Field center[K]{};
  double beta[K]{}, baseline = 0, smooth = 0, mu[K]{}, h[K+1][2]{}, feat[J]{};
  explicit Brain(int count, const float *dna, int arm,int capacity=24)
      : g(dna,arm), n(count), a(n), cap(g.grow?capacity:8),active(g.grow?0:8) {
    assert((g.trunk&&cap==0)||cap==4||cap==8||cap==16||cap==24||cap==32);
    constexpr double basis[4][4] = {
        {1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
    for (int k = 0; k < active; k++) {

      double sign = k < 4 ? 1 : -1;
      for (int j = 0; j < 3; j++)
        center[k][j] = sign *
                       basis[j == 0   ? 2
                             : j == 1 ? 1
                                      : 3][k % 4] /
                       std::sqrt(3.);
      beta[k] = g.initial;
    }
  }
  // The two booleans are external interventions only.
  double drive = 0;
  template<class Input> double tick(const Input *x, const double *noise, double *out, bool adapt,
              bool plastic, const Z &z, double /*v*/, bool obs_r=true, const int *labels=nullptr) {
    constexpr double loss = 1.;
    const auto y = x + 4 * n;
    auto b = g.b;

    int dyn = 2*(cap+g.trunk);
    Field f{z[0], z[1], z[2]};
    double r=0;
    {
      double e2=0;
      for(int j=0;j<3;j++){
        double s=y[j];
        if(g.rel_match){
          double rs=self_rms[j].read(s,first_step && adapt,adapt);
          double ro=other_rms[j].read(z[j],first_step && adapt,adapt);
          rel[j]=.20*rs; f[j]=.45*ro;
          if(obs_r){double d=ro-rs;e2+=d*d;}
          continue;
        }
        rel[j]=self[j].read(s,first_step && adapt,adapt);
        double q=self[j].scale();
        f[j]=.45*symlog((z[j]-self[j].mu)/q);
        if(obs_r){double d=symlog((z[j]-s)/q);e2+=d*d;}
      }
      E=obs_r?std::sqrt(e2/3):0.;
      r=-E;
    }
    double avg=0, rms=0, values[8];
    for(int j=0;j<8;j++){
      double raw=y[j+3];
      {
        double a0=feat[dyn+j]=f[3+j]=imu[j].read(raw,first_step && adapt,adapt);
        values[j]=a0;
      }
    }
    std::sort(values,values+8);
    for(double v:values){avg+=v;rms+=v*v;}
    double in1=avg/8,in2=std::sqrt(rms/8);
    last=f;
    // Routing is sensory state, updated even on read-only ticks.
    for(int j=0;j<11;j++)
      f_slow[j]=first_step?f[j]:f_slow[j]+.04*(f[j]-f_slow[j]);
    f=f_slow;
    double variance=0;
    double pooled = 0, randomSum = 0, rs[24], colors[24];assert(n<=24);
    for (int i = 0; i < n; i++) {
      auto &c = a[i];
      if (adapt) {
        double u = c.prev - c.q, d = x[i] - c.q;
        c.power += g.rate * (u * u - c.power);
        c.cross += g.rate * (u * d - c.cross);
        c.r = soft(3 * c.cross / (c.power + .000025));
        c.q = x[i];
        c.prev = x[2 * n + i];
        c.color = g.rho * c.color + g.white * noise[i];
      }
      rs[i]=c.r;
      colors[i]=c.color;
    }
    std::sort(rs,rs+n);std::sort(colors,colors+n);
    for(int i=0;i<n;i++){pooled+=rs[i];randomSum+=colors[i];}
    double mean = double(pooled / n);
    double ctx;
    {
      auto distance2=[&](int k){
        double parts[11],sum=0;
        for(int j=0;j<11;j++){ double d=f[j]-center[k][j];parts[j]=d*d; }
        std::sort(parts+3,parts+11);
        for(double q:parts)sum+=q;
        return sum;
      };
      if(cap && adapt){
        if(active>0){
          double nearest=1e100;
          for(int k=0;k<active;k++){
            double d=distance2(k);
            nearest=std::min(nearest,d);
          }
          nov=.98*nov+.02*std::sqrt(nearest/11.);
          if(cooldown>0)--cooldown;
        }
        if(active==0||(active<cap && cooldown==0 && nov>g.theta)){
          int k=active++;
          center[k]=f;beta[k]=g.initial;
          h[k][0]=h[k][1]=value[k]=nov=0.;cooldown=100;
        }
      }
      int first=-1;
      for (int k = 0; k < active; k++) {
        double d=distance2(k);
        mu[k] = -beta[k] * (g.grow?std::log(std::sqrt(d/11.)+.02):d);
        if(first<0 || mu[k]>mu[first]) first=k;
      }
      for(int k=active;k<cap;k++){mu[k]=0;feat[2*k]=feat[2*k+1]=0;}
      const double top=active?mu[first]:0.;
      double den=0,vt=Vt;
      for(int k=0;k<active;k++){
        mu[k]=std::exp(mu[k]-top);
        den+=mu[k];
      }
      for(int k=0;k<active;k++){
        mu[k]/=den;
        vt+=mu[k]*value[k];
      }
      delta=(obs_r?(r-baseline):0.)+g.gamma*(vt-Vprev);
      Vprev=vt;
      if(g.trunk && adapt && plastic) Vt+=g.lr*soft(delta)-.001*g.lr*Vt;
      if(adapt && plastic) for(int k=0;k<active;k++){
        double rate=g.lr*mu[k];
        value[k]+=rate*soft(delta)-.001*rate*value[k];
      }
      col=remodel=dither=trunk_work=res_work=0.;
      mod=std::tanh(b[56]*delta);
      if(adapt && obs_r){
        baseline+=g.base*(r-baseline);
        smooth+=g.rate*(r-smooth);
      }
      double speed=soft(smooth);
      ctx=2*gate(b[32]*speed);
      double target=g.fixed ? 0. : .18+3.9*gate(b[49]+b[50]*speed);
      for (int j0 = 0; j0 < active+g.trunk; j0++) {
        int k=j0==active?cap:j0;
        double p=k==cap?1.:mu[k];
        double e = h[k][0], i = h[k][1];
        // Shared rhythm modulation, no channel-specific oscillator or input
        // index.
        double jitter = adapt ? .04 * gate(b[39]) * loss *
                                    soft(randomSum / std::sqrt(double(n)))
                              : 0;
        {
          double r0=g.W[0][0]*e+g.W[0][1]*i+g.U[0][0]*p+g.U[0][1]*in1+g.U[0][2]*in2+jitter;
          double r1=g.W[1][0]*e+g.W[1][1]*i+g.U[1][0]*p+g.U[1][1]*in1+g.U[1][2]*in2-jitter;
          h[k][0]=(1-g.alpha[0])*e+g.alpha[0]*std::tanh(r0);
          h[k][1]=(1-g.alpha[1])*i+g.alpha[1]*std::tanh(r1);
        }
        col+=std::sqrt(p*(h[k][0]*h[k][0]+h[k][1]*h[k][1])+1e-8)/8;
        if (adapt && k<cap) {
          if(!g.fixed) beta[k] += g.sharpen * p * (target - beta[k]);
          for (int j = 0; j < 11; j++)
            center[k][j] += g.pull * p * (f[j] - center[k][j]);
        }
        feat[2 * k] = p * h[k][0];
        feat[2 * k + 1] = p * h[k][1];
      }
    }
    for (int i = 0; i < n; i++) {
      auto &c = a[i];
      auto ch = [&](int j) {
        return gate(b[j] + b[j + 1] * c.r + b[j + 2] * mean);
      };
      double m = .12 + 2.48 * ch(35),
             sigma = adapt ? (g.fixed ? .215 * ch(38) : .012 + .203 * ch(38)) : 0,
             p = .02 + 1.98 * ch(41);
      variance += sigma * sigma;
      double xi = adapt ? sigma * c.color : 0., u = 0;
      c.dq=c.velocity.read(x[n+i],first_step && adapt,adapt);
      for(int j=0;j<dyn;j++)u+=c.syn[j].w*feat[j];
      double terms[8];
      for(int j=0;j<8;j++)terms[j]=c.syn[dyn+j].w*feat[dyn+j];
      std::sort(terms,terms+8);
      for(double term:terms)u+=term;
      u+=c.syn[dyn+8].w*c.dq;
      if(g.tactile){c.load=c.force.read(x[3*n+i],first_step && adapt,adapt);u+=c.syn[dyn+9].w*c.load;}
      out[i] = std::tanh(m*u + xi);
      const double fluct=c.eligibility(out[i],xi,adapt,g);
      if(plastic){
        for(int j=0;j<dyn+9+g.tactile;j++){
          double pre=j==dyn+8?c.dq:j==dyn+9?c.load:feat[j];
          auto &s=c.syn[j];
          s.e = g.trace * s.e + s.lag;
          s.lag = pre * fluct;
          Vec d = g.change(s.w, s.s1, s.s2, mod * p * s.e, ctx,
                           j < 2*cap ? (g.local?mu[j/2]:1.) : g.bal);
          double old=s.w;
          s.w += d[0];
          remodel+=std::abs(s.w-old);
          (j<2*cap?res_work:trunk_work)+=std::abs(s.w-old);
          s.s1 += d[1];
          s.s2 += d[2];
        }
      }
      dither+=sigma*sigma+.05*out[i]*out[i];
    }

    remodel_total=remodel/n; remodel/=n*(dyn+9+g.tactile); dither/=n; atp_active=col+40*remodel+12*dither;
    atp=.70+atp_active;
    assert(atp>=.70 && std::isfinite(atp));
    first_step=false;
    return variance / n;
  }
};
} // namespace infant
