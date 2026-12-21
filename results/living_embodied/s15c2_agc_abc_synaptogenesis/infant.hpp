#include <cassert>
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace infant {
constexpr int G = 66, K = 8, J = 36;
using Vec = std::array<double, 3>;
using Field = std::array<double, 10>;
inline double soft(double x) { return x / std::sqrt(1 + x * x); }
inline double gate(double x) { return .5 + .5 * std::tanh(x); }
struct Syn {
  double w=0,s1=0,s2=0,e=0,lag=0,aff=0,m=1;
};
struct Gene {
  int arm;
  double grow=0,decay=0,comp=0,theta=0,width=0,scale=0,ws=0,reinforce=0,erase=0,drive=0;
  double b[G]{}, leak, fast, slow, bal, trace, rate, rho, white, initial, pull,
      sharpen, cs, sn, mix, link, base, damp;
  explicit Gene(const float *g,int mode):arm(mode) {
    for (int i = 0; i < (arm==2?66:60); i++)
      b[i] = 2 * std::tanh(.5 * g[i]);
    if(arm==2){
      grow=.004+.045*gate(b[60]); decay=.35+1.3*gate(b[61]);
      comp=.2+3*gate(b[62]); theta=.05*std::exp(2.5*b[63]);
      width=.008+.14*gate(b[64]-.5); scale=40+600*gate(b[65]-.4);
      ws=2.7; reinforce=.125; erase=.012; drive=1;
    }
    leak = .00001 + .00044 * gate(b[28] - .6);
    fast = .01 + .28 * gate(b[29]);
    slow = .0004 + .022 * gate(b[30]);
    bal = .015 + 1.8 * gate(b[31] - .85);
    trace = .48 + .51 * gate(.64 + b[34]);
    rate = .01 + .17 * gate(b[44] - .45);
    rho = .96 * gate(.72 + b[45]);
    white = std::sqrt(1 - rho * rho);
    initial = .18 + 1.64 * gate(b[46] - .45);
    pull = .006 * gate(b[47] - .55);
    sharpen = .002 + .056 * gate(b[48]);
    double radius = 1.035 + .39 * gate(b[52] - .26),
           angle = .19 + .65 * gate(b[53] - .15);
    cs = radius * std::cos(angle);
    sn = radius * std::sin(angle);
    mix = .53 + .465 * gate(.54 + b[54]);
    link = .036 * b[55];
    base = .004 + .09 * gate(b[58] - .45);
    damp = .6 * gate(b[59] - .64);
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
  void update(Syn &s,double ue,double ctx,double tau,double density,double tonic) const {
    if(arm==2){
      double x=ue*scale,y=s.w*ws,z=tonic*scale;
      double energy=x*x+z*z;
      double stimulus=drive*energy/(1+energy)+reinforce*y*y/(1+y*y);
      s.aff+=grow*(stimulus-(decay+comp*density)*s.aff);
      s.m=std::clamp((s.aff-theta)/width,0.,1.);
    }
    auto d=change(s.w,s.s1,s.s2,ue,ctx,tau);
    double keep=arm==2?1-erase*(1-s.m):1;
    s.w=keep*s.w+s.m*d[0];
    s.s1=keep*s.s1+s.m*d[1];
    s.s2=keep*s.s2+s.m*d[2];
  }
};
struct Receptor {
  double mean=0, var=0;
  double sense(double x,bool first,bool adapt){
    if(first){mean=x; var=0;}
    else if(adapt){
      double delta=x-mean;
      mean+=.01*delta;
      var=.99*var+.01*delta*delta;
    }
    return .25*(x-mean)/std::sqrt(var+.05*.05);
  }
};
struct Channel {
  Receptor local[3]{};

  Syn syn[J]{};
  double q = 0, prev = 0, power = .0004, cross = .0004, r = 0, color = 0;
};
struct Brain {
  Receptor shared[33]{};
  bool first=true;
  Gene g;
  int n, count;
  std::vector<Channel> a;
  Field center[K]{};
  double beta[K]{}, baseline = 0, smooth = 0, mu[K]{}, h[K][2]{}, feat[J]{};
  explicit Brain(int count, const float *dna,int mode) : g(dna,mode), n(count), count(mode?36:21), a(n) {
    for(auto &c:a) for(int j=0;j<J;++j){
      auto &s=c.syn[j]; s.m=(mode==2||j>=this->count)?0:1;
      assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag&&!s.aff&&(mode!=2||!s.m));
    }
    constexpr double basis[4][4] = {
        {1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
    for (int k = 0; k < K; k++) {
      double ang = 2 * M_PI * (k + .5) / K;
      center[k][0] = std::cos(ang);
      center[k][1] = std::sin(ang);
      for (int j = 0; j < 4; j++) {
        center[k][2 + j] = .105 * basis[j][std::min(k, K - 1 - k)] *
                           std::copysign(1., std::sin(ang));
        center[k][6 + j] = .055 * std::cos((j + 1) * ang);
      }
      h[k][0] = .56;
      beta[k] = g.initial;
    }
  }
  // The two booleans are external interventions only.
  void tick(const float *x, const double *noise, double *out, bool adapt,
            bool plastic) {
    const auto y = x + 3 * n;
    auto b = g.b;
    Field f{y[11], y[12], .35 * y[1], .35 * y[2]};
    for (int j = 0; j < 6; j++)
      f[4 + j] = .2 * y[4 + j];
    double v = y[7] * f[0] + y[8] * f[1], deficit = 1. - y[0];
    double mod = std::tanh(7 * b[56] * (v - baseline) + 2 * b[57] * deficit);
    double pooled = 0;
    for (int i = 0; i < n; i++) {
      auto &c = a[i];
      if (adapt) {
        double u = .68 * c.prev - c.q, d = x[i] - c.q;
        c.power += g.rate * (u * u - c.power);
        c.cross += g.rate * (u * d - c.cross);
        c.r = soft(3 * c.cross / (c.power + .000025));
        c.q = x[i];
        c.prev = x[2 * n + i];
        c.color = g.rho * c.color + g.white * noise[i];
      }
      pooled += c.r;
    }
    double mean = double(pooled / n);
    if (adapt) {
      baseline += g.base * (v - baseline);
      smooth += g.rate * (v - smooth);
    }
    double speed = soft(8 * smooth), tilt = soft(6 * deficit);
    double ctx = 2 * gate(b[32] * speed + b[33] * tilt);
    double target = .18 + 3.9 * gate(b[49] + b[50] * speed + b[51] * tilt);
    double top = -1e100, total = 0;
    for (int k = 0; k < K; k++) {
      double d = 0;
      for (int j = 0; j < 10; j++) {
        double e = f[j] - center[k][j];
        d += e * e;
      }
      mu[k] = -beta[k] * d;
      top = std::max(top, mu[k]);
    }
    for (auto &p : mu) {
      p = std::exp(p - top);
      total += p;
    }
    for (int k = 0; k < K; k++) {
      double p = mu[k] /= total;
      double e = h[k][0], i = h[k][1];
      h[k][0] +=
          g.mix * (std::tanh(g.cs * e - g.sn * i + g.link * (p + y[1])) - e);
      h[k][1] +=
          g.mix * (std::tanh(g.sn * e + g.cs * i + g.link * (y[2] - p)) - i);
      if (adapt) {
        beta[k] += g.sharpen * p * (target - beta[k]);
        for (int j = 0; j < 10; j++)
          center[k][j] += g.pull * p * (f[j] - center[k][j]);
      }
      feat[2 * k] = p * h[k][0];
      feat[2 * k + 1] = p * h[k][1];
    }
    if(!g.arm){
      feat[16]=y[1]; feat[17]=y[2];
      for(int j=0;j<3;j++) feat[18+j]=.2*y[4+j];
    }else{
      for(int j=0;j<14;j++) feat[16+j]=y[j];
      double q=0,r=0,vv=0;
      for(int i=0;i<n;i++){q+=x[i];r+=std::abs(x[i]);vv+=x[n+i];}
      feat[33]=q/n; feat[34]=r/n; feat[35]=vv/n;
      for(int j=0;j<33;j++){
        int k=j<30?j:j+3;
        feat[k]=shared[j].sense(feat[k],first,adapt);
      }
    }
    for(int i=0;i<n;i++){
      auto &c=a[i];
      if(g.arm)for(int j=0;j<3;j++)
        feat[30+j]=c.local[j].sense(x[j*n+i],first,adapt);
      double density=0;
      if(plastic&&g.arm==2){
        for(auto &s:c.syn) density+=s.m;
        density/=J;
      }
      auto ch = [&](int j) {
        return gate(b[j] + b[j + 1] * c.r + b[j + 2] * mean);
      };
      double m = .12 + 2.48 * ch(35), sigma = .012 + .203 * ch(38),
             p = .02 + 1.98 * ch(41);
      double xi = adapt ? sigma * c.color : 0., u = 0;
      for (int j = 0; j < count; j++) {
        auto &s = c.syn[j];
        u += s.m*s.w * feat[j];
        if (plastic) {
          s.e = g.trace * s.e + s.lag;
          s.lag = feat[j] * xi;
          g.update(s,mod*p*s.e,ctx,j<16?1.:g.bal,density,.025*p*s.e);
        }
      }
      out[i] = std::tanh(m * u - g.damp * x[n + i] + xi);
    }
    first=false;
  }
};
} // namespace infant
