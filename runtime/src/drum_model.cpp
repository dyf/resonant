// The two-head drums' model: the head's shapes, the air and the wires (drum_parts.hpp) put together (resonant/drum.hpp).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "drum_parts.hpp"

namespace resonant {

using namespace drumparts;

namespace {

/** An angle as 0..63 sixty-fourths of a turn. */
int turn64(double x) { return int(std::fmod(std::fmod(jsRound((x / (2 * PI)) * 64), 64) + 64, 64)); }

struct System {
  std::vector<HeadMode> modes;
  std::vector<AirMode> cav;
  double kinMax = 0;
  std::shared_ptr<const LugShapes> lugs;
};
System drumSystem(const DrumParams &P, double fs) {
  const double a = P.a, L = P.L;
  const BesselTable &T = table();
  const double cB = (2 * PI * a * P.fB) / 2.404825557695773, cR = (2 * PI * a * P.fR) / 2.404825557695773;
  const auto disc = beaterDisc(P.beatX, P.beatRad);
  std::vector<Disc> reachAt;
  for (double f : P.strikeAt) reachAt.push_back(beaterDisc(f * a, P.beatRad));
  System sys;
  struct H {
    int head;
    double c, fmax, sig;
    int sg;
    double jLo, jHi;
  };
  // with uneven lugs the batter's low shapes come first (both turns), then its finer ones (one), then the bottom head's (both)
  if (P.whole != 0) sys.lugs = lugShapes(P.lugSpread);
  const double topR = P.wires[0] > 0 ? std::min(P.fmaxR, 0.4 * fs) : P.fmaxR;   // (no shape the simulation's rate can't follow)
  const std::vector<H> lists =
      sys.lugs ? std::vector<H>{{0, cB, P.fmaxB, P.sigB, 0, 0, LOW}, {0, cB, P.fmaxB, P.sigB, 1, 0, LOW}, {0, cB, P.fmaxB, P.sigB, 0, LOW, XMAX},
                                {1, cR, topR, P.sigR, 0, 0, XMAX}, {1, cR, topR, P.sigR, 1, 0, XMAX}}
               : std::vector<H>{{0, cB, P.fmaxB, P.sigB, 0, 0, XMAX}, {1, cR, P.fmaxR, P.sigR, 0, 0, XMAX}};
  for (const H &hd : lists) {
    const double jmax = hd.jHi == LOW ? LOW : (2 * PI * hd.fmax * a) / hd.c;
    for (unsigned m = unsigned(hd.sg); m <= MMAX; m++)
      for (double j : jZeros(m, std::min(jmax, XMAX - 2))) {
        if (j <= hd.jLo) continue;
        const double Jm1 = besselJAll(j, m + 1)[m + 1];
        const double norm = 1 / std::sqrt(hd.sig * (m == 0 ? 2 * PI : PI) * (a * a / 2) * Jm1 * Jm1);
        double kin = 0, reach = 0;
        if (hd.head == 0) {
          kin = discWeight(T, m, j, a, norm, disc);
          reach = std::fabs(kin);
          for (const auto &d : reachAt) reach = std::max(reach, std::fabs(discWeight(T, m, j, a, norm, d)));
          sys.kinMax = std::max(sys.kinMax, reach);
        }
        const double ja = j / a;
        sys.modes.push_back({hd.head, m, j, (hd.c * j) / a, norm, Jm1, kin, reach, (ja * ja) / hd.sig,
                             m == 0 ? norm * 2 * PI * (a * a * Jm1) / j : 0, hd.sg});
      }
  }
  // air modes
  for (int sg = 0; sg <= (sys.lugs ? 1 : 0); sg++) for (unsigned m = unsigned(sg); m <= MMAX; m++) {
    const double kmax = (2 * PI * P.fmaxCav) / C_AIR;
    std::vector<double> ss;
    if (m == 0) ss.push_back(0);
    for (double s : jpZeros(m, kmax * a + 1)) ss.push_back(s);
    for (double s : ss)
      for (unsigned pp = 0;; pp++) {
        const double w = C_AIR * hyp(s / a, (pp * PI) / L);
        if (w > 2 * PI * P.fmaxCav) break;
        const double Js = besselJAll(s, m + 1)[m];
        const double radial = s == 0 ? (a * a) / 2 : ((a * a) / 2) * (1 - double(m * m) / (s * s)) * Js * Js;
        const double N = L * (pp == 0 ? 1 : 0.5) * (m == 0 ? 2 * PI : PI) * radial;
        sys.cav.push_back({m, s, pp, w, Js, (RHO * C_AIR * C_AIR) / N, sg});
      }
  }
  return sys;
}

/** The per-mode explicit scheme matched to the exact frequency and decay: (1 + s0) u' = (2 - Kt) u - (1 - s0) u_ + h^2 F. */
struct Coefs {
  double s0, Kt;
};
Coefs coefs(double w, double dec, double h) {
  const double R = pm::exp(-dec * h), wd = std::sqrt(std::max(w * w - dec * dec, 0.0));
  const double s0 = (1 - R * R) / (1 + R * R);
  return {s0, 2 - 2 * R * pm::cos(wd * h) * (1 + s0)};
}

}  // namespace

std::shared_ptr<const DrumModel> drumModel(const DrumParams &P, double fs) {
  const System sys = drumSystem(P, fs);
  const double a = P.a, h = 1 / fs;
  auto out = std::make_shared<DrumModel>();
  DrumModel &K = *out;
  K.P = P;
  K.fs = fs;
  K.h = h;
  K.lugs = sys.lugs;
  const LugShapes *lugs = K.lugs.get();
  const std::size_t low = lugs ? lugs->shapes.size() : 0;
  // keep the head modes the air reaches, then batter modes by how strongly the beater drives them, up to maxModes;
  // those with few nodal diameters count eightfold: they push the most air at the mics
  auto rank = [](const HeadMode &md) { return md.reach * (md.m < 3 ? 8 : 1); };
  std::set<unsigned> airM;
  for (const AirMode &c : sys.cav) airM.insert(c.m);
  const bool wired = P.wires[0] > 0;   // (the wires rattle on the bottom head at every pitch: all of its shapes, class by class)
  auto reach = [&](const HeadMode &md) {
    if (wired && md.head == 1) return true;
    if (lugs && md.head == 0) return md.j <= LOW;   // (the air pushes the finer ones too little to hear)
    return airM.count(md.m) && md.w < 2 * PI * 2 * P.fmaxCav;
  };
  std::vector<HeadMode> byAir, rest;
  for (const HeadMode &md : sys.modes)
    if (reach(md)) byAir.push_back(md);
  for (const HeadMode &md : sys.modes)
    if (!reach(md) && md.head == 0 && rank(md) > P.keep * sys.kinMax) rest.push_back(md);
  std::stable_sort(rest.begin(), rest.end(), [&](const HeadMode &x, const HeadMode &y) { return rank(y) < rank(x); });
  std::vector<HeadMode> kept = byAir;
  const double room = std::max(0.0, P.maxModes - double(byAir.size()));
  for (std::size_t i = 0; i < rest.size() && double(i) < room; i++) kept.push_back(rest[i]);
  std::stable_sort(kept.begin(), kept.end(), [&](const HeadMode &x, const HeadMode &y) {
    return x.head != y.head ? x.head < y.head : wired && x.head && wireClass(x) < wireClass(y);
  });
  unsigned Mb = 0;
  for (const HeadMode &md : kept) Mb += md.head == 0;
  const bool port = P.portR > 0;
  const unsigned M = unsigned(kept.size()) + (port ? 1 : 0), NC = unsigned(sys.cav.size());
  std::vector<double> heavy(kept.size(), 1);   // each shape's mass with its air, over its own
  if (P.airMass != 0)
    for (std::size_t i = 0; i < kept.size(); i++) {
      heavy[i] = airMass(kept[i].m, kept[i].j, kept[i].head ? P.sigR : P.sigB, P);
      kept[i].w /= std::sqrt(heavy[i]);
    }
  K.M = M;
  K.Mb = Mb;
  K.Mr = unsigned(kept.size()) - Mb;
  if (wired && K.Mr > WIRED_MOST)
    throw std::invalid_argument("the bottom head is too slack: " + std::to_string(K.Mr) + " of its shapes sound below " + std::to_string(int(P.fmaxR)) +
                                " Hz, and there is room for " + std::to_string(WIRED_MOST) + " (tune it higher: physics fR)");
  K.port = port;
  K.NC = NC;

  // the air coupling c_k (sparse rows); the port column
  std::vector<std::vector<std::pair<std::int32_t, double>>> rows(NC);
  for (unsigned k = 0; k < NC; k++) {
    const AirMode &cm = sys.cav[k];
    const double sq = std::sqrt(cm.sk);
    if (lugs) {   // the low shapes through the lugs' mixing (what is under 1/300 of the row's largest, or 1/100 in the kick, is left out), then the bottom head
      std::vector<double> c(low, 0);
      for (std::size_t i = 0; i < low; i++)
        if (kept[i].m == cm.m && kept[i].sg == cm.sg) c[i] = sq * overlap(kept[i], cm, a);
      c = mixed(lugs, std::move(c));
      std::vector<std::pair<std::int32_t, double>> row;
      for (std::size_t i = 0; i < low; i++) row.emplace_back(std::int32_t(i), c[i]);
      for (std::size_t i = 0; i < kept.size(); i++)
        if (kept[i].head == 1 && kept[i].m == cm.m && kept[i].sg == cm.sg)
          row.emplace_back(std::int32_t(i), sq * (cm.p % 2 ? -1 : 1) * overlap(kept[i], cm, a));
      if (P.direct != 0)   // the mic inside hears the click through the air: the batter's finer shapes push it too
        for (std::size_t i = low; i < kept.size(); i++)
          if (kept[i].head == 0 && kept[i].m == cm.m && kept[i].w < 2 * PI * 2 * P.fmaxCav)
            row.emplace_back(std::int32_t(i), sq * turned(cm.sg, cm.m * P.lugTurn) * overlap(kept[i], cm, a));
      double big = 0;
      for (const auto &e : row) big = std::max(big, std::fabs(e.second));
      for (const auto &e : row)
        if (std::fabs(e.second) > big / (P.direct != 0 ? 100 : 300)) rows[k].push_back(e);
      continue;
    }
    for (std::size_t i = 0; i < kept.size(); i++) {
      const HeadMode &md = kept[i];
      if (md.m != cm.m) continue;
      const double face = md.head == 0 ? 1 : (cm.p % 2 ? -1 : 1);
      rows[k].emplace_back(std::int32_t(i), sq * face * overlap(md, cm, a));
    }
  }
  double portMass = 0, portA = 0;
  if (port) {
    portA = PI * (P.portR * P.portR);
    portMass = RHO * portA * 1.5 * P.portR;
    for (unsigned k = 0; k < NC; k++) {
      const AirMode &cm = sys.cav[k];
      const double Jx = cm.s == 0 ? 1 : besselJAll((cm.s * P.portX) / a, cm.m + 1)[cm.m];
      rows[k].emplace_back(std::int32_t(M - 1),
                           ((std::sqrt(cm.sk) * portA * (cm.p % 2 ? -1.0 : 1.0) * Jx) / std::sqrt(portMass)) * turned(cm.sg, cm.m * P.lugTurn));
    }
  }
  K.rowPtr.assign(NC + 1, 0);
  for (unsigned k = 0; k < NC; k++) {
    K.rowPtr[k] = std::int32_t(K.col.size());
    for (const auto &[i, v] : rows[k]) {
      K.col.push_back(i);
      K.val.push_back(float(v));
    }
  }
  K.rowPtr[NC] = std::int32_t(K.col.size());

  // a mode's own loss; those off the axis (m > 0: no net volume, so the room's networks miss them) radiate too, once the head
  // is no longer small beside the wavelength: ~(ka)^4, then level
  auto decay = [&](double w, unsigned m) {
    const double f = w / (2 * PI), x = f / 1000, ka = (w * a) / C_AIR, r = (ka * ka) * (ka * ka);
    return 6.9 / P.t60 + ((P.hfDb / 8.686) * (x * x)) / (1 + f / 500) + (m > 0 ? (P.radOff * r) / (1 + r) : 0);
  };
  // the whole of it, for mode i: the plastic's own loss, what it radiates, and what the shell takes on its mount
  std::vector<double> even;
  if (lugs)
    for (std::size_t i = 0; i < kept.size(); i++) {
      const HeadMode &md = kept[i];
      even.push_back(md.m > 0 ? radiates(md.m, md.j, md.w, md.norm, md.Jm1, a) / heavy[i] : 0);
    }
  auto decays = [&](double w, std::size_t i) {
    const double f = w / (2 * PI), f2 = f * f;
    const HeadMode &md = kept[i];
    const auto [R0, R1, R2] = P.mount;
    double rad = even[i], shell = md.m == 0 ? R0 : md.m == 1 ? (md.head == 0 ? 0.5 * (R1 + R2) : md.sg ? R2 : R1) : 0;
    if (i < low) {
      rad = 0;
      for (std::size_t k = 0; k < low; k++) {
        const double v = lugs->V[i * low + k];
        rad += v * v * even[k];
      }
      shell = R0 * lugs->axi[0][i] + R1 * lugs->axi[1][i] + R2 * lugs->axi[2][i];
    }
    return 6.9 / (md.head == 1 && P.t60R > 0 ? P.t60R : P.t60) + ((P.hfDb / 8.686) * f2) / (f2 + P.hfLevel * P.hfLevel) + P.pillow[std::size_t(md.head)] / (1 + f2 / (P.pillow[2] * P.pillow[2])) + rad + shell;
  };
  const double cBatter = (2 * PI * a * P.fB) / 2.404825557695773;
  for (auto *v : {&K.A1, &K.A2, &K.UD, &K.UDH, &K.K1, &K.K2, &K.LAM, &K.KIN, &K.VOL, &K.W, &K.TOP0, &K.TOS0}) v->assign(M, 0);
  for (std::size_t i = 0; i < kept.size(); i++) {
    const HeadMode &md = kept[i];
    double hv = heavy[i];
    if (i < low && P.airMass != 0) {
      hv = 0;
      for (std::size_t k = 0; k < low; k++) {
        const double v = lugs->V[i * low + k];
        hv += v * v * heavy[k];
      }
    }
    const double w = i < low ? (cBatter / a) * std::sqrt(lugs->lam[i] / hv) : md.w;
    const auto [s0, Kt] = coefs(w, lugs ? decays(w, i) : decay(w, md.m), h);
    K.A1[i] = float((2 - Kt) / (1 + s0));
    K.A2[i] = float((1 - s0) / (1 + s0));
    K.K1[i] = float((2 * s0 + Kt) / (1 + s0));
    K.K2[i] = float((2 * s0) / (1 + s0));
    K.UD[i] = float(1 / (1 + s0) / hv);
    K.UDH[i] = float((h * h) / (1 + s0) / hv);
    // the head's stretch raises the modes' pitch (LAM), but not those above fs/12 (4 kHz): nobody hears them glide, and a
    // hard stroke on a slack head would raise them past what the step can follow (they rang at half the rate)
    K.LAM[i] = w < (2 * PI * fs) / 12 ? float(i < low ? lugs->jj[i] / (a * a) / P.sigB : md.lam) : 0.0f;
    K.KIN[i] = float(md.head == 0 ? md.kin : 0);
    K.VOL[i] = float(md.vol);
    K.W[i] = float(w);
  }
  K.kept = kept;
  if (lugs) {
    K.KIN = landing(K, P.beatX, 0);
    K.VOL = mixed(lugs, std::move(K.VOL));
  }
  if (P.topMic) {
    if (lugs) travelMic(kept, a, (*P.topMic)[0], (*P.topMic)[1], K.TOP0, K.TOS0, P.direct != 0 ? P.fmaxCav : 0);
    else closeMic(kept, a, (*P.topMic)[0], (*P.topMic)[1], K.TOP0);
  }
  const double under = P.L + 2 * P.floor[0];   // m: how much further the bottom head's sound goes to the mic, by the floor
  if (P.floor[1] > 0) {
    travelMic(kept, a, (*P.topMic)[0], (*P.topMic)[1] + under, K.TOP0, K.TOS0, 0, 1, P.floor[1]);
    K.floorDelay = jsRound((under / C_AIR) * fs);
  }
  if (wired) K.wires = wireModel(P, kept, K.UDH, h);
  if (port) {
    const unsigned i = M - 1;
    const double wP = 2 * PI * 60, dec = P.portLoss > 0 ? P.portLoss : wP / (2 * P.portQ), s0 = coefs(0, dec, h).s0;
    K.A1[i] = float(2 / (1 + s0));
    K.A2[i] = float((1 - s0) / (1 + s0));
    K.K1[i] = float((2 * s0) / (1 + s0));
    K.K2[i] = float((2 * s0) / (1 + s0));
    K.UD[i] = float(1 / (1 + s0));
    K.UDH[i] = float((h * h) / (1 + s0));
    K.VOL[i] = float(portA / std::sqrt(portMass));
  }
  for (auto *v : {&K.CW, &K.B1, &K.B2, &K.CUDH, &K.OUT}) v->assign(NC, 0);
  const double mx = P.mic[0], my = P.mic[1], mz = P.mic[2], mr = hyp(mx, my), mth = std::atan2(my, mx);
  const double kHz = 2 * PI * 1000;
  for (unsigned k = 0; k < NC; k++) {
    const AirMode &cm = sys.cav[k];
    // the air modes take the plain central-difference stiffness h^2 w^2 (not the exact-frequency one): with it the coupled
    // quadratic form is h^2 |w q + C a|^2 + sum Kt a^2, never negative, so the explicit coupling is stable (exact-frequency
    // air modes made a zero-stiffness port or a slack head grow); the frequency error is < 0.2%
    const double s0 = coefs(cm.w, P.airLoss[0] > 0 ? P.airLoss[0] + P.airLoss[1] * ((cm.w / kHz) * (cm.w / kHz))
                                                 : cm.w / (2 * P.cavQ) + 0.3, h).s0,
                 Kt = h * h * cm.w * cm.w;
    K.CW[k] = float(cm.w);
    K.B1[k] = float((2 - Kt) / (1 + s0));
    K.B2[k] = float((1 - s0) / (1 + s0));
    K.CUDH[k] = float((h * h) / (1 + s0));
    const double psi = (cm.s == 0 ? 1 : besselJAll((cm.s * mr) / a, cm.m + 1)[cm.m]) * turned(cm.sg, cm.m * (mth + P.lugTurn)) *
                       pm::cos((cm.p * PI * mz) / P.L);
    K.OUT[k] = float(psi * std::sqrt(cm.sk));
  }
  // tension modulation: V = beta G^2 per head, G = sum lam u^2, beta = E H / (8 (1 - nu) area)
  const double area = PI * a * a;
  K.betaB = (P.E * P.HB) / (8 * (1 - P.nu) * area);
  K.betaR = (P.E * P.HR) / (8 * (1 - P.nu) * area);
  K.stretch = 1 + (2 * P.friction) / h;
  // room: a monopole network on the total outward volume velocity, and one per face (see the kernel)
  const double Mm = (RHO * 0.6133) / (PI * a), Rm = (4 * PI * C_AIR * Mm * Mm) / RHO;
  const double Rf = (RHO * C_AIR) / area, Cf = a / C_AIR / Rf;
  K.room = {Mm, Rm, Mm, Rf, Cf};
  K.beaterMass = P.beaterMass;
  K.front = {jsRound((P.L / C_AIR) * fs), RHO / (4 * PI * P.frontDist)};
  const std::vector<float> mic = micTurn(K, P.topMic ? (*P.topMic)[2] : 0);
  K.TOP.assign(mic.begin(), mic.begin() + M);
  K.TOS.assign(mic.begin() + M, mic.end());
  for (std::size_t i = 0; i < kept.size(); i++) {
    const HeadMode &md = kept[i];
    char b[64];
    if (i < low) std::snprintf(b, sizeof b, "lug:%u", unsigned(i));
    else std::snprintf(b, sizeof b, "%d:%u:%.6f%s", md.head, md.m, md.j, md.sg ? ":s" : "");
    K.ids.push_back(b);
  }
  if (port) K.ids.push_back("port");
  K.cav = sys.cav;
  return out;
}

std::shared_ptr<const std::vector<float>> strikeWeights(const DrumModel &model, double f, double phi) {
  const DrumParams &P = model.P;
  const double a = P.a, lim = std::max(0.0, 0.95 - P.beatRad / a);
  const double fr = jsRound(std::min(lim, std::max(0.0, f)) * 40) / 40;
  std::lock_guard<std::mutex> g(model.cacheLock);
  const int q = model.lugs ? turn64(phi) : 0;
  auto &w = model.strikeCache[fr * 1000 + q / 100.0];
  if (!w) w = std::make_shared<std::vector<float>>(landing(model, fr * a, (q / 64.0) * 2 * PI));
  return w;
}

std::shared_ptr<const std::vector<float>> micWeights(const DrumModel &model, double phi) {
  if (!model.P.topMic) return nullptr;
  const double t = jsRound((((*model.P.topMic)[2] - phi) / (2 * PI)) * 64);
  const int q = int(std::fmod(std::fmod(t, 64) + 64, 64));
  std::lock_guard<std::mutex> g(model.cacheLock);
  auto &w = model.micCache[q];
  if (!w) w = std::make_shared<std::vector<float>>(micTurn(model, (q / 64.0) * 2 * PI));
  return w;
}

DrumDisplay drumDisplay(const DrumModel &model, const Grid &grid, double fmax) {
  DrumDisplay D;
  const BesselTable &T = table();
  const double G = grid.G, R = grid.R;
  const LugShapes *lugs = model.lugs.get();
  const std::size_t low = lugs ? lugs->shapes.size() : 0;
  for (std::size_t i = 0; i < model.kept.size(); i++)
    if (model.kept[i].head == 0 && double(model.W[i]) < 2 * PI * fmax && (!lugs || i < low)) D.idx.push_back(std::int32_t(i));
  const std::size_t NI = grid.ix.size();
  D.basis.assign(D.idx.size() * NI, 0);
  for (std::size_t n = 0; n < NI; n++) {
    const unsigned k = grid.ix[n];
    const double x = double(k % grid.G) + 0.5 - G / 2, y = std::floor(k / G) + 0.5 - G / 2;
    const double r = std::min(1.0, hyp(x, y) / R), th = std::atan2(y, x);
    if (lugs) {   // where they lie on the drum
      std::vector<double> f(low);
      for (std::size_t i = 0; i < low; i++) {
        const HeadMode &md = model.kept[i];
        f[i] = md.norm * T.at(md.m, md.j * r) * turned(md.sg, md.m * (th + model.P.lugTurn));
      }
      for (std::size_t q = 0; q < D.idx.size(); q++) {
        double s = 0;
        for (std::size_t e = 0; e < low; e++) s += lugs->V[std::size_t(D.idx[q]) * low + e] * f[e];
        D.basis[q * NI + n] = float(s);
      }
      continue;
    }
    for (std::size_t q = 0; q < D.idx.size(); q++) {
      const HeadMode &md = model.kept[std::size_t(D.idx[q])];
      D.basis[q * NI + n] = float(md.norm * T.at(md.m, md.j * r) * pm::cos(md.m * th));
    }
  }
  return D;
}

DrumMade drumMade(const DrumParams &P, double fs, const Grid &grid, double fmax) {
  const auto make = [&] {
    DrumMade d{drumModel(P, fs), nullptr};
    d.display = std::make_shared<const DrumDisplay>(drumDisplay(*d.model, grid, fmax));
    return d;
  };
#ifdef __EMSCRIPTEN__
  return make();   // (the page builds a drum once, and has less memory)
#else
  struct Kept {
    DrumParams P;
    double fs, fmax, R;
    unsigned G;
    DrumMade made;
  };
  constexpr std::size_t MOST = 6;
  static std::mutex lock;
  static std::vector<Kept> kept;   // the last used last
  {
    std::lock_guard<std::mutex> g(lock);
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (it->fs == fs && it->fmax == fmax && it->R == grid.R && it->G == grid.G && it->P == P) {
        std::rotate(it, it + 1, kept.end());
        return kept.back().made;
      }
  }
  const DrumMade d = make();   // (not under the lock: other drums are made meanwhile)
  std::lock_guard<std::mutex> g(lock);
  if (kept.size() == MOST) kept.erase(kept.begin());
  kept.push_back({P, fs, fmax, grid.R, grid.G, d});
  return d;
#endif
}

}  // namespace resonant
