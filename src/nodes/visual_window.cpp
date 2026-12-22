#include "visual_window.hpp"

#include <algorithm>
#include <cmath>

namespace srf_localization::visual {

namespace {

constexpr double kFixed = 1e8;          // 게이지를 붙드는 정보
constexpr double kDepthPrior = 1.0;     // 시차 없는 점의 역깊이 prior σ = 장면 평균의 이만큼
constexpr double kHeld = 0.05;           // 따로 아는 역깊이 (held) 의 상대 σ
constexpr double kHeightNoise = 0.1;     // m: 손에 든 높이가 걸음마다 다른 만큼
constexpr double kFloorNoise = 0.03;     // m: 바닥 점의 높이 σ
constexpr double kKnownParallax = 4.0;  // 역깊이 σ 가 값의 1/이 배수보다 작으면 "안다"
constexpr double kSure = 10.0;            // 이 배수보다 잘 알면 짐작을 뗀다
constexpr double kMinRho = 1e-4;        // 장면 평균의 이 배
constexpr double kBehind = 1e4;         // px: 카메라 뒤로 간 점의 오차

// 6x6 · 6 블록을 큰 행렬에 더한다
template <int N, int M>
void add_block(std::vector<double>& h, int n, int row, int column, const std::array<double, N * M>& b) {
  for (int i = 0; i < N; ++i) {
    double* at = h.data() + static_cast<std::size_t>(row + i) * n + column;
    for (int j = 0; j < M; ++j) at[j] += b[i * M + j];
  }
}

V3 rho_direction(const V2& b) { return {b[0], b[1], 1.0}; }

// 역깊이 prior: [정보, 가운데 값]
V2 depth_prior(const Landmark& l, double mean) {
  if (l.guess > 0.0) mean = l.guess;
  if (l.held > 0.0) return {1.0 / (kHeld * kHeld * l.held * l.held), l.held};
  if (l.sure) return {0.0, l.rho};
  return {1.0 / (kDepthPrior * kDepthPrior * mean * mean), mean};
}

std::vector<double> state_difference(const State& now, const State& from, int block) {
  std::vector<double> d(block);
  const V3 dp = now.pose.p - from.pose.p, dr = log_so3(t(from.pose.r) * now.pose.r);
  for (int i = 0; i < 3; ++i) d[i] = dp[i], d[3 + i] = dr[i];
  if (block == 15) {
    const V3 dv = now.v - from.v, dg = now.bg - from.bg, da = now.ba - from.ba;
    for (int i = 0; i < 3; ++i) d[6 + i] = dv[i], d[9 + i] = dg[i], d[12 + i] = da[i];
  }
  return d;
}

}  // namespace

void Window::clear() {
  frames.clear(), landmarks.clear();
  prior_ = {};
}

int Window::frame_index(int id) const {
  for (std::size_t i = 0; i < frames.size(); ++i)
    if (frames[i].id == id) return static_cast<int>(i);
  return -1;
}

V3 Window::world(const Landmark& l) const { return camera(frames[frame_index(l.anchor)]) * ((1.0 / l.rho) * rho_direction(l.bearing)); }
double Window::depth_in(const Landmark& l, const WindowFrame& f) const { return (inverse(camera(f)) * world(l))[2]; }

double Window::error(const Landmark& l, const Landmark::Seen& s) const {
  const Pose a = camera(frames[frame_index(l.anchor)]), c = camera(frames[frame_index(s.frame)]);
  const V3 h = t(c.r) * (a.r * rho_direction(l.bearing) + l.rho * (a.p - c.p));
  if (h[2] < 1e-6) return kBehind;
  return options.focal * std::hypot(h[0] / h[2] - s.at[0], h[1] / h[2] - s.at[1]);
}

double Window::visual(const Landmark& l, System* system, Reduced* reduced) const {
  const int a = frame_index(l.anchor), block = this->block();
  const double sigma = options.pixel_noise, k = options.focal / sigma, c2 = options.robust * options.robust;
  const Pose& pa = frames[a].state.pose;
  const M3 rcb = t(body_from_camera.r);
  const V3 ray = body_from_camera.r * rho_direction(l.bearing) + l.rho * body_from_camera.p;  // anchor 몸에서 본 점 × rho
  double cost = 0.0;
  const auto [prior, center] = depth_prior(l, mean_rho);
  cost += 0.5 * prior * (l.rho - center) * (l.rho - center);
  if (reduced != nullptr) reduced->hll = prior, reduced->gl = -prior * (l.rho - center), reduced->w.clear(), reduced->w.push_back({a, {}});
  if (l.floor) {  // 바닥: anchor 에서 본 점의 높이가 floor_z. 기울기 · 높이 · 깊이를 같이 묶는다
    const V3 v = (1.0 / l.rho) * (body_from_camera.r * rho_direction(l.bearing)) + body_from_camera.p, down = row(pa.r, 2);  // 몸에서 본 점 · 높이의 방향
    const double r = (pa.p[2] + dot(down, v) - floor_z) / kFloorNoise, square = r * r, weight = 1.0 / (1.0 + square / c2);
    cost += 0.5 * c2 * std::log1p(square / c2);
    if (system != nullptr) {
      const V3 turn = cross(v, down);  // d(down · Exp(θ) v)/dθ
      const std::array<double, 6> j{0.0, 0.0, 1.0 / kFloorNoise, turn[0] / kFloorNoise, turn[1] / kFloorNoise, turn[2] / kFloorNoise};
      const double jl = -dot(down, body_from_camera.r * rho_direction(l.bearing)) / (l.rho * l.rho * kFloorNoise);
      std::array<double, 36> h;
      for (int m = 0; m < 6; ++m) {
        system->g[a * block + m] -= weight * j[m] * r;
        for (int o = 0; o < 6; ++o) h[m * 6 + o] = weight * j[m] * j[o];
        if (reduced != nullptr) reduced->w[0].second[m] += weight * j[m] * jl;
      }
      add_block<6, 6>(system->h, system->n, a * block, a * block, h);
      if (reduced != nullptr) reduced->hll += weight * jl * jl, reduced->gl -= weight * jl * r;
    }
  }
  for (const auto& s : l.seen) {
    const int j = frame_index(s.frame);
    const Pose& pj = frames[j].state.pose;
    const M3 rjt = t(pj.r);
    const V3 q = pa.r * ray + l.rho * (pa.p - pj.p), qj = rjt * q, h = rcb * (qj - l.rho * body_from_camera.p);
    if (h[2] < 1e-6) {
      cost += 0.5 * c2 * std::log1p(kBehind * kBehind / c2);
      continue;
    }
    const double iz = 1.0 / h[2], x = h[0] * iz, y = h[1] * iz;
    const double rx = k * (x - s.at[0]), ry = k * (y - s.at[1]), square = rx * rx + ry * ry;
    cost += 0.5 * c2 * std::log1p(square / c2);
    if (system == nullptr) continue;
    const double weight = 1.0 / (1.0 + square / c2);
    // d(r)/dh 의 두 줄
    const V3 ux{k * iz, 0.0, -k * iz * x}, uy{0.0, k * iz, -k * iz * y};
    const M3 to_world = rcb * rjt;  // dh/dq
    const M3 da = to_world * pa.r * hat(ray), dj = rcb * hat(qj);
    const V3 drho = rcb * (rjt * (pa.r * body_from_camera.p + pa.p - pj.p) - body_from_camera.p);
    std::array<double, 12> ja, jj;  // 2x6
    std::array<double, 2> jl{dot(ux, drho), dot(uy, drho)};
    for (int r = 0; r < 2; ++r) {
      const V3& u = r == 0 ? ux : uy;
      const V3 up = t(to_world) * u, ua = t(da) * u, uj = t(dj) * u;
      for (int i = 0; i < 3; ++i) {
        ja[r * 6 + i] = l.rho * up[i], ja[r * 6 + 3 + i] = -ua[i];
        jj[r * 6 + i] = -l.rho * up[i], jj[r * 6 + 3 + i] = uj[i];
      }
    }
    std::array<double, 36> haa, hjj, haj;
    for (int m = 0; m < 6; ++m)
      for (int n = 0; n < 6; ++n) {
        haa[m * 6 + n] = weight * (ja[m] * ja[n] + ja[6 + m] * ja[6 + n]);
        hjj[m * 6 + n] = weight * (jj[m] * jj[n] + jj[6 + m] * jj[6 + n]);
        haj[m * 6 + n] = weight * (ja[m] * jj[n] + ja[6 + m] * jj[6 + n]);
      }
    const int n = system->n, ra = a * block, rj = j * block;
    add_block<6, 6>(system->h, n, ra, ra, haa), add_block<6, 6>(system->h, n, rj, rj, hjj);
    // 아래 삼각만 쓴다: 장 차례가 뒤인 쪽이 행
    std::array<double, 36> hja;
    for (int m = 0; m < 6; ++m)
      for (int o = 0; o < 6; ++o) hja[m * 6 + o] = haj[o * 6 + m];
    add_block<6, 6>(system->h, n, rj, ra, hja);
    for (int m = 0; m < 6; ++m) {
      system->g[ra + m] -= weight * (ja[m] * rx + ja[6 + m] * ry);
      system->g[rj + m] -= weight * (jj[m] * rx + jj[6 + m] * ry);
    }
    if (reduced != nullptr) {
      reduced->hll += weight * (jl[0] * jl[0] + jl[1] * jl[1]);
      reduced->gl -= weight * (jl[0] * rx + jl[1] * ry);
      std::array<double, 6> wj;
      for (int m = 0; m < 6; ++m) {
        reduced->w[0].second[m] += weight * (ja[m] * jl[0] + ja[6 + m] * jl[1]);
        wj[m] = weight * (jj[m] * jl[0] + jj[6 + m] * jl[1]);
      }
      reduced->w.push_back({j, wj});
    }
  }
  return cost;
}

double Window::inertial_factor(int j, System* system) const {
  const WindowFrame &fi = frames[j - 1], &fj = frames[j];
  const State &i = fi.state, &s = fj.state;
  const double dt = std::max(fj.imu.dt, 1e-3);
  std::array<double, 15> r{};
  std::array<double, 15 * 30> jac{};  // [i 15 | j 15]
  const auto put = [&](int row, int column, const M3& m) {
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) jac[(row + a) * 30 + column + b] = m[a * 3 + b];
  };
  std::array<double, 81> information{};  // 앞 9 개 [p θ v]
  if (!fj.imu.broken) {
    const V3 g{0, 0, -options.gravity};
    const auto delta = fj.imu.corrected(i.bg, i.ba);
    const M3 rit = t(i.pose.r);
    const V3 dp = rit * (s.pose.p - i.pose.p - dt * i.v - (0.5 * dt * dt) * g), dv = rit * (s.v - i.v - dt * g);
    const V3 rp = dp - delta.p, rr = log_so3(t(delta.r) * (rit * s.pose.r)), rv = dv - delta.v;
    for (int a = 0; a < 3; ++a) r[a] = rp[a], r[3 + a] = rr[a], r[6 + a] = rv[a];
    std::vector<double> l(fj.imu.covariance.begin(), fj.imu.covariance.end());
    for (int a = 0; a < 9; ++a) l[a * 10] += 1e-12;
    if (!cholesky(l, 9)) return 0.0;
    for (int a = 0; a < 9; ++a) {
      std::array<double, 9> e{};
      e[a] = 1.0;
      cholesky_solve(l, 9, e.data());
      for (int b = 0; b < 9; ++b) information[b * 9 + a] = e[b];
    }
    if (system != nullptr) {
      const M3 ji = right_jacobian_inverse(rr), minus_rit = -1.0 * rit;
      put(0, 0, minus_rit), put(0, 3, hat(dp)), put(0, 6, (-dt) * rit), put(0, 9, -1.0 * fj.imu.p_bg), put(0, 12, -1.0 * fj.imu.p_ba), put(0, 15, rit);
      put(3, 3, -1.0 * (ji * (t(s.pose.r) * i.pose.r))), put(3, 18, ji);
      put(3, 9, -1.0 * (ji * (t(exp_so3(rr)) * (right_jacobian(fj.imu.r_bg * (i.bg - fj.imu.bg)) * fj.imu.r_bg))));
      put(6, 3, hat(dv)), put(6, 6, minus_rit), put(6, 9, -1.0 * fj.imu.v_bg), put(6, 12, -1.0 * fj.imu.v_ba), put(6, 21, rit);
    }
  } else {  // IMU 가 끊긴 사이: 자세는 영상이 잇고, 속도는 걷는 몸이 바뀔 만큼만 묶는다
    const V3 dv = s.v - i.v;
    for (int a = 0; a < 3; ++a) r[6 + a] = dv[a], information[(6 + a) * 10] = 1.0;
    put(6, 6, -1.0 * kIdentity), put(6, 21, kIdentity);
  }
  const V3 dg = s.bg - i.bg, da = s.ba - i.ba;
  const double wg = 1.0 / (options.imu.gyro_walk * options.imu.gyro_walk * dt + 1e-14), wa = 1.0 / (options.imu.accel_walk * options.imu.accel_walk * dt + 1e-12);
  for (int a = 0; a < 3; ++a) r[9 + a] = dg[a], r[12 + a] = da[a];
  put(9, 9, -1.0 * kIdentity), put(9, 24, kIdentity), put(12, 12, -1.0 * kIdentity), put(12, 27, kIdentity);
  std::array<double, 15> wr{};
  for (int a = 0; a < 9; ++a)
    for (int b = 0; b < 9; ++b) wr[a] += information[a * 9 + b] * r[b];
  for (int a = 0; a < 3; ++a) wr[9 + a] = wg * r[9 + a], wr[12 + a] = wa * r[12 + a];
  double cost = 0.0;
  for (int a = 0; a < 15; ++a) cost += 0.5 * r[a] * wr[a];
  if (system == nullptr) return cost;
  std::array<double, 15 * 30> wj{};
  for (int a = 0; a < 9; ++a)
    for (int b = 0; b < 9; ++b)
      if (information[a * 9 + b] != 0.0)
        for (int c = 0; c < 30; ++c) wj[a * 30 + c] += information[a * 9 + b] * jac[b * 30 + c];
  for (int a = 0; a < 3; ++a)
    for (int c = 0; c < 30; ++c) wj[(9 + a) * 30 + c] = wg * jac[(9 + a) * 30 + c], wj[(12 + a) * 30 + c] = wa * jac[(12 + a) * 30 + c];
  const int n = system->n, base = (j - 1) * 15;
  for (int c = 0; c < 30; ++c) {
    for (int a = 0; a < 15; ++a) system->g[base + c] -= jac[a * 30 + c] * wr[a];
    for (int d = 0; d < 30; ++d) {
      double sum = 0.0;
      for (int a = 0; a < 15; ++a) sum += jac[a * 30 + c] * wj[a * 30 + d];
      system->h[static_cast<std::size_t>(base + c) * n + base + d] += sum;
    }
  }
  return cost;
}

double Window::prior_factor(System* system) const {
  if (prior_.frames.empty()) return 0.0;
  const int block = this->block(), m = static_cast<int>(prior_.frames.size()) * block;
  std::vector<double> dx(m);
  std::vector<int> at(m);
  for (std::size_t f = 0; f < prior_.frames.size(); ++f) {
    const int index = frame_index(prior_.frames[f]);
    const auto d = state_difference(frames[index].state, prior_.linearized[f], block);
    for (int i = 0; i < block; ++i) dx[f * block + i] = d[i], at[f * block + i] = index * block + i;
  }
  double cost = 0.0;
  for (int i = 0; i < m; ++i) {
    double hx = 0.0;
    for (int j = 0; j < m; ++j) hx += prior_.h[static_cast<std::size_t>(i) * m + j] * dx[j];
    cost += dx[i] * (0.5 * hx - prior_.b[i]);
    if (system != nullptr) {
      system->g[at[i]] += prior_.b[i] - hx;
      for (int j = 0; j < m; ++j) system->h[static_cast<std::size_t>(at[i]) * system->n + at[j]] += prior_.h[static_cast<std::size_t>(i) * m + j];
    }
  }
  return cost;
}

double Window::height_factor(int j, System* system) const {
  if (height <= 0.0) return 0.0;
  const double r = (frames[j].state.pose.p[2] - floor_z - height) / kHeightNoise;
  if (system != nullptr) {
    const int at = j * block() + 2;
    system->h[static_cast<std::size_t>(at) * system->n + at] += 1.0 / (kHeightNoise * kHeightNoise);
    system->g[at] -= r / kHeightNoise;
  }
  return 0.5 * r * r;
}

double Window::total_cost() const {
  double sum = prior_factor(nullptr);
  for (int j = 0; j < static_cast<int>(frames.size()); ++j) sum += height_factor(j, nullptr);
  if (inertial)
    for (int j = 1; j < static_cast<int>(frames.size()); ++j) sum += inertial_factor(j, nullptr);
  for (const auto& [id, l] : landmarks)
    if (!l.seen.empty()) sum += visual(l, nullptr, nullptr);
  return sum;
}
double Window::cost() const { return total_cost(); }

void Window::normal_equations(std::vector<double>& h, std::vector<double>& g) const {
  System s;
  s.n = static_cast<int>(frames.size()) * block();
  s.h.assign(static_cast<std::size_t>(s.n) * s.n, 0.0), s.g.assign(s.n, 0.0);
  prior_factor(&s);
  for (int j = 0; j < static_cast<int>(frames.size()); ++j) height_factor(j, &s);
  if (inertial)
    for (int j = 1; j < static_cast<int>(frames.size()); ++j) inertial_factor(j, &s);
  for (const auto& [id, l] : landmarks)
    if (!l.seen.empty()) visual(l, &s, nullptr);
  h = std::move(s.h), g = std::move(s.g);
}

void Window::retract(const std::vector<double>& delta) {
  const int block = this->block();
  for (std::size_t f = 0; f < frames.size(); ++f) {
    const double* d = delta.data() + f * block;
    State& s = frames[f].state;
    s.pose.p = s.pose.p + V3{d[0], d[1], d[2]};
    s.pose.r = orthonormal(s.pose.r * exp_so3({d[3], d[4], d[5]}));
    if (inertial) s.v = s.v + V3{d[6], d[7], d[8]}, s.bg = s.bg + V3{d[9], d[10], d[11]}, s.ba = s.ba + V3{d[12], d[13], d[14]};
  }
}

double Window::optimize(int iterations) {
  if (frames.size() < 2) return 0.0;
  const int block = this->block(), n = static_cast<int>(frames.size()) * block;
  double lambda = 1e-6, cost = total_cost();
  System system;
  system.n = n;
  std::vector<Reduced> reduced(landmarks.size());
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (inertial)
      for (std::size_t j = 1; j < frames.size(); ++j) {  // bias 가 많이 바뀌면 1 차로는 모자라다: 다시 쌓는다
        auto& f = frames[j];
        const State& before = frames[j - 1].state;
        if (norm(before.bg - f.imu.bg) > 0.01 || norm(before.ba - f.imu.ba) > 0.1) {
          f.imu.repropagate(before.bg, before.ba, options.imu);
          cost = -1.0;
        }
      }
    if (cost < 0.0) cost = total_cost();
    system.h.assign(static_cast<std::size_t>(n) * n, 0.0), system.g.assign(n, 0.0);
    prior_factor(&system);
    for (int j = 0; j < static_cast<int>(frames.size()); ++j) height_factor(j, &system);
    if (inertial)
      for (int j = 1; j < static_cast<int>(frames.size()); ++j) inertial_factor(j, &system);
    std::size_t k = 0;
    for (const auto& [id, l] : landmarks) {
      if (!l.seen.empty()) visual(l, &system, &reduced[k]);
      ++k;
    }
    bool accepted = false;
    double step = 0.0;
    for (int attempt = 0; attempt < 5 && !accepted; ++attempt) {
      // 점을 지운다 (Schur). 점의 대각도 lambda 만큼 키운다
      std::vector<double> h = system.h, g = system.g;
      for (int i = 0; i < n; ++i) h[static_cast<std::size_t>(i) * n + i] += lambda * system.h[static_cast<std::size_t>(i) * n + i] + 1e-9;
      k = 0;
      for (const auto& [id, l] : landmarks) {
        const auto& r = reduced[k++];
        if (l.seen.empty()) continue;
        const double inverse = 1.0 / (r.hll * (1.0 + lambda) + 1e-12);
        for (const auto& [a, wa] : r.w) {
          for (int i = 0; i < 6; ++i) g[a * block + i] -= wa[i] * inverse * r.gl;
          for (const auto& [b, wb] : r.w) {
            if (b > a) continue;
            for (int i = 0; i < 6; ++i) {
              double* row = h.data() + static_cast<std::size_t>(a * block + i) * n + b * block;
              const double scaled = wa[i] * inverse;
              for (int j = 0; j < 6; ++j) row[j] -= scaled * wb[j];
            }
          }
        }
      }
      if (!cholesky(h, n)) {
        lambda = std::max(lambda * 10.0, 1e-6);
        continue;
      }
      cholesky_solve(h, n, g.data());
      const auto saved_frames = frames;
      std::vector<double> saved_rho;
      saved_rho.reserve(landmarks.size());
      retract(g);
      k = 0;
      for (auto& [id, l] : landmarks) {
        const auto& r = reduced[k++];
        saved_rho.push_back(l.rho);
        if (l.seen.empty()) continue;
        double b = r.gl;
        for (const auto& [a, w] : r.w)
          for (int i = 0; i < 6; ++i) b -= w[i] * g[a * block + i];
        l.rho = std::max(l.rho + b / (r.hll * (1.0 + lambda) + 1e-12), kMinRho * mean_rho);
      }
      const double next = total_cost();
      if (next <= cost) {
        accepted = true;
        step = (cost - next) / std::max(cost, 1e-9);
        cost = next;
        lambda = std::max(lambda * 0.2, 1e-9);
      } else {
        frames = saved_frames;
        k = 0;
        for (auto& [id, l] : landmarks) l.rho = saved_rho[k++];
        lambda = std::max(lambda * 10.0, 1e-6);
      }
    }
    if (!accepted || step < 1e-4) break;
  }
  std::size_t k = 0;
  for (auto& [id, l] : landmarks) {  // 역깊이를 재투영만으로 아는가
    const auto& r = reduced[k++];
    if (l.seen.empty()) continue;
    l.information = r.hll - depth_prior(l, mean_rho)[0];
    l.known = l.held > 0.0 || l.information * l.rho * l.rho > kKnownParallax * kKnownParallax;
    l.sure = l.information * l.rho * l.rho > kSure * kSure;
  }
  return cost;
}

void Window::marginalize_front() {
  if (frames.size() < 2) return;
  const int block = this->block(), n = static_cast<int>(frames.size()) * block, front = frames.front().id, back = frames.back().id;
  System system;
  system.n = n;
  system.h.assign(static_cast<std::size_t>(n) * n, 0.0), system.g.assign(n, 0.0);
  prior_factor(&system);
  height_factor(0, &system);
  if (inertial) inertial_factor(1, &system);
  std::vector<int> gone;
  for (auto& [id, l] : landmarks) {
    if (l.anchor != front) continue;
    if (l.seen.empty()) {
      gone.push_back(id);
      continue;
    }
    if (l.seen.back().frame == back && l.seen.size() >= 2) {  // 계속 보인다: 다음 장으로 옮긴다
      const V3 at = world(l);
      const int next = l.seen.front().frame;
      const V3 seen = inverse(camera(frames[frame_index(next)])) * at;
      if (seen[2] > 1e-6) {
        l.anchor = next, l.bearing = l.seen.front().at, l.rho = 1.0 / seen[2];
        if (l.held > 0.0) l.held = l.rho;
        l.seen.erase(l.seen.begin());
        continue;
      }
      gone.push_back(id);
      continue;
    }
    gone.push_back(id);
    if (!l.known) continue;  // 깊이를 모르는 점의 짐작을 남기지 않는다
    Reduced r;
    visual(l, &system, &r);
    if (r.hll <= 0.0) continue;
    const double inverse = 1.0 / r.hll;
    for (const auto& [a, wa] : r.w) {
      for (int i = 0; i < 6; ++i) system.g[a * block + i] -= wa[i] * inverse * r.gl;
      for (const auto& [b, wb] : r.w) {
        if (b > a) continue;
        for (int i = 0; i < 6; ++i)
          for (int j = 0; j < 6; ++j) system.h[static_cast<std::size_t>(a * block + i) * n + b * block + j] -= wa[i] * inverse * wb[j];
      }
    }
  }
  for (const int id : gone) landmarks.erase(id);
  for (int i = 0; i < n; ++i)  // 아래 삼각을 위로
    for (int j = i + 1; j < n; ++j) system.h[static_cast<std::size_t>(i) * n + j] = system.h[static_cast<std::size_t>(j) * n + i];
  // 첫 장을 지운다: H' = Hrr − Hrm Hmm⁻¹ Hmr
  std::vector<double> mm(static_cast<std::size_t>(block) * block);
  for (int i = 0; i < block; ++i)
    for (int j = 0; j < block; ++j) mm[i * block + j] = system.h[static_cast<std::size_t>(i) * n + j] + (i == j ? 1e-9 * (1.0 + system.h[static_cast<std::size_t>(i) * n + i]) : 0.0);
  const int rest = n - block;
  Prior next;
  next.h.assign(static_cast<std::size_t>(rest) * rest, 0.0), next.b.assign(rest, 0.0);
  for (int i = 0; i < rest; ++i) {
    next.b[i] = system.g[block + i];
    for (int j = 0; j < rest; ++j) next.h[static_cast<std::size_t>(i) * rest + j] = system.h[static_cast<std::size_t>(block + i) * n + block + j];
  }
  if (!cholesky(mm, block)) {  // 지울 수 없으면 (수가 무너졌다) 아는 것을 버린다: 지우지 않은 채 남기면 지나치게 믿는다
    frames.pop_front();
    prior_ = {};
    return;
  }
  {
    std::vector<double> x(static_cast<std::size_t>(rest) * block), y(block);
    for (int i = 0; i < rest; ++i) {
      for (int j = 0; j < block; ++j) y[j] = system.h[static_cast<std::size_t>(block + i) * n + j];
      cholesky_solve(mm, block, y.data());
      std::copy(y.begin(), y.end(), x.begin() + static_cast<std::ptrdiff_t>(i) * block);
    }
    for (int i = 0; i < rest; ++i) {
      for (int k = 0; k < block; ++k) next.b[i] -= x[static_cast<std::size_t>(i) * block + k] * system.g[k];
      for (int j = 0; j < rest; ++j)
        for (int k = 0; k < block; ++k) next.h[static_cast<std::size_t>(i) * rest + j] -= x[static_cast<std::size_t>(i) * block + k] * system.h[static_cast<std::size_t>(k) * n + block + j];
    }
  }
  for (int i = 0; i < rest; ++i)
    for (int j = 0; j < i; ++j) {
      const double mean = 0.5 * (next.h[static_cast<std::size_t>(i) * rest + j] + next.h[static_cast<std::size_t>(j) * rest + i]);
      next.h[static_cast<std::size_t>(i) * rest + j] = next.h[static_cast<std::size_t>(j) * rest + i] = mean;
    }
  frames.pop_front();
  for (const auto& f : frames) next.frames.push_back(f.id), next.linearized.push_back(f.state);
  prior_ = std::move(next);
}

void Window::anchor_gauge() {
  const int block = this->block();
  const bool pair = !inertial && frames.size() > 1;
  const int m = pair ? 2 * block : block;
  prior_ = {};
  prior_.frames.push_back(frames[0].id), prior_.linearized.push_back(frames[0].state);
  prior_.h.assign(static_cast<std::size_t>(m) * m, 0.0), prior_.b.assign(m, 0.0);
  for (int i = 0; i < 3; ++i) prior_.h[static_cast<std::size_t>(i) * m + i] = kFixed;
  if (inertial) {  // yaw 만: 몸 좌표의 회전 δ 가운데 위쪽 (world z) 성분
    const V3 up = t(frames[0].state.pose.r) * V3{0, 0, 1};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) prior_.h[static_cast<std::size_t>(3 + i) * m + 3 + j] = kFixed * up[i] * up[j] + (i == j ? 1.0 / (0.05 * 0.05) : 0.0);
  } else {
    for (int i = 3; i < 6; ++i) prior_.h[static_cast<std::size_t>(i) * m + i] = kFixed;
  }
  if (pair) {
    prior_.frames.push_back(frames[1].id), prior_.linearized.push_back(frames[1].state);
    const V3 gap = frames[1].state.pose.p - frames[0].state.pose.p, u = unit(gap);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) prior_.h[static_cast<std::size_t>(block + i) * m + block + j] = kFixed / std::max(dot(gap, gap), 1e-12) * u[i] * u[j];
  }
}

void Window::rescale_prior(double scale, const V3& origin) {  // dx 의 자리 부분이 scale 배가 되므로 H · b 는 그만큼 나눈다
  const int block = this->block(), m = static_cast<int>(prior_.b.size());
  for (auto& s : prior_.linearized) s.pose.p = scale * (s.pose.p - origin) + origin;
  const auto position = [&](int i) { return i % block < 3; };
  for (int i = 0; i < m; ++i) {
    if (position(i)) prior_.b[i] /= scale;
    for (int j = 0; j < m; ++j) prior_.h[static_cast<std::size_t>(i) * m + j] /= (position(i) ? scale : 1.0) * (position(j) ? scale : 1.0);
  }
}

void Window::anchor_inertial(const std::array<double, 81>& information) {
  anchor_gauge();
  for (int i = 0; i < 9; ++i)
    for (int j = 0; j < 9; ++j) prior_.h[static_cast<std::size_t>(6 + i) * 15 + 6 + j] = information[i * 9 + j];
}

}  // namespace srf_localization::visual
