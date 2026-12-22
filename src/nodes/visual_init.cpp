#include "visual_init.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace srf_localization::visual {

namespace {

double median(std::vector<double> values) {
  if (values.empty()) return 0.0;
  const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
  std::nth_element(values.begin(), middle, values.end());
  return *middle;
}

V2 project(const V3& p) { return {p[0] / p[2], p[1] / p[2]}; }

// n 에 수직인 두 축
std::array<V3, 2> tangents(const V3& n) {
  const V3 a = unit(cross(n, std::abs(n[2]) < 0.9 ? V3{0, 0, 1} : V3{1, 0, 0}));
  return {a, cross(n, a)};
}

struct Epipolar {
  M3 r;
  V3 t;
};

double refine(const std::vector<Match>& matches, Epipolar& e, double focal, int iterations, double start, double end, bool rotation_known) {
  double cost = 0.0;
  for (int i = 0; i <= iterations; ++i) {
    const double c = i >= iterations - 2 ? end : start * std::pow(end / start, static_cast<double>(i) / iterations), c2 = c * c;
    const auto axes = tangents(e.t);
    std::vector<double> h(25, 0.0);
    std::array<double, 5> g{};
    cost = 0.0;
    const M3 rt = t(e.r);
    for (const auto& m : matches) {
      const V3 ra = e.r * m.first, n2 = cross(e.t, ra), n1 = rt * cross(m.second, e.t);  // n2 = E a, n1 = Eᵀ b
      const double size = n2[0] * n2[0] + n2[1] * n2[1] + n1[0] * n1[0] + n1[1] * n1[1];
      const double scale = focal / std::sqrt(std::max(size, 1e-12)), r = scale * dot(m.second, n2), square = r * r;
      cost += c2 * std::log1p(square / c2);
      const double w = 1.0 / (1.0 + square / c2);
      const V3 jr = scale * cross(m.first, n1), jt = scale * cross(ra, m.second);
      const std::array<double, 5> j{rotation_known ? 0.0 : jr[0], rotation_known ? 0.0 : jr[1], rotation_known ? 0.0 : jr[2], dot(jt, axes[0]), dot(jt, axes[1])};
      for (int a = 0; a < 5; ++a) {
        g[a] -= w * j[a] * r;
        for (int b = 0; b <= a; ++b) h[a * 5 + b] += w * j[a] * j[b];
      }
    }
    cost /= static_cast<double>(matches.size());
    if (i == iterations) break;
    for (int a = 0; a < 5; ++a) h[a * 6] = h[a * 6] * (1.0 + 1e-3) + 1e-6;
    if (!cholesky(h, 5)) break;
    cholesky_solve(h, 5, g.data());
    const double turn = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), limit = turn > 0.2 ? 0.2 / turn : 1.0;
    const double slide = std::hypot(g[3], g[4]), tangent = slide > 0.5 ? 0.5 / slide : 1.0;
    e.r = orthonormal(e.r * exp_so3({limit * g[0], limit * g[1], limit * g[2]}));
    e.t = unit(e.t + (tangent * g[3]) * axes[0] + (tangent * g[4]) * axes[1]);
  }
  return cost;
}

// 대칭 3x3 의 고윳값 (큰 차례) 과 벡터 (Jacobi)
void eigen(M3 a, V3& values, std::array<V3, 3>& vectors) {
  M3 v = kIdentity;
  for (int sweep = 0; sweep < 20; ++sweep)
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        const double apq = a[p * 3 + q];
        if (std::abs(apq) < 1e-18) continue;
        const double theta = 0.5 * std::atan2(2.0 * apq, a[p * 4] - a[q * 4]), c = std::cos(theta), s = std::sin(theta);
        M3 j = kIdentity;
        j[p * 4] = j[q * 4] = c, j[p * 3 + q] = -s, j[q * 3 + p] = s;
        a = t(j) * (a * j), v = v * j;
      }
  std::array<int, 3> order{0, 1, 2};
  std::sort(order.begin(), order.end(), [&](int x, int y) { return a[x * 4] > a[y * 4]; });
  for (int i = 0; i < 3; ++i) values[i] = a[order[i] * 4], vectors[i] = {v[order[i]], v[3 + order[i]], v[6 + order[i]]};
}

// second ∝ H first (평면 하나). 짝마다 평균 비용 (robust, c = 1 px)
double fit_homography(const std::vector<Match>& matches, M3& h, double focal) {
  double cost = 0.0;
  constexpr int kIterations = 20;
  for (int i = 0; i <= kIterations; ++i) {
    const double c = i >= kIterations - 3 ? 1.0 : 30.0 * std::pow(1.0 / 30.0, static_cast<double>(i) / (kIterations - 3)), c2 = c * c;
    std::vector<double> a(64, 0.0);
    std::array<double, 8> g{};
    cost = 0.0;
    for (const auto& m : matches) {
      const V3 x = h * m.first;
      if (x[2] < 1e-3) {
        cost += c2 * std::log1p(1e6 / c2);
        continue;
      }
      const double u = x[0] / x[2], v = x[1] / x[2], rx = focal * (u - m.second[0]), ry = focal * (v - m.second[1]), square = rx * rx + ry * ry, w = 1.0 / (1.0 + square / c2), k = focal / x[2];
      cost += c2 * std::log1p(square / c2);
      const V3& p = m.first;
      const std::array<double, 8> jx{k * p[0], k * p[1], k * p[2], 0, 0, 0, -k * u * p[0], -k * u * p[1]}, jy{0, 0, 0, k * p[0], k * p[1], k * p[2], -k * v * p[0], -k * v * p[1]};
      for (int r = 0; r < 8; ++r) {
        g[r] -= w * (jx[r] * rx + jy[r] * ry);
        for (int s = 0; s <= r; ++s) a[r * 8 + s] += w * (jx[r] * jx[s] + jy[r] * jy[s]);
      }
    }
    cost /= static_cast<double>(matches.size());
    if (i == kIterations) break;
    for (int r = 0; r < 8; ++r) a[r * 9] = a[r * 9] * (1.0 + 1e-4) + 1e-6;
    if (!cholesky(a, 8)) break;
    cholesky_solve(a, 8, g.data());
    for (int r = 0; r < 8; ++r) h[r] += g[r];
  }
  return cost;
}

// H = R + T nᵀ / d 의 두 답 (Ma et al., An Invitation to 3-D Vision, 5.3). 평면은 카메라의 앞에 있다
std::vector<Pose> split_homography(M3 h) {
  V3 values;
  std::array<V3, 3> v;
  eigen(t(h) * h, values, v);
  if (values[2] <= 0.0) return {};
  h = (1.0 / std::sqrt(values[1])) * h;
  const double s1 = values[0] / values[1], s3 = values[2] / values[1];
  if (s1 - s3 < 1e-4) return {};  // 회전뿐
  std::vector<Pose> out;
  for (const double sign : {1.0, -1.0}) {
    const V3 u = (1.0 / std::sqrt(s1 - s3)) * (std::sqrt(std::max(0.0, 1.0 - s3)) * v[0] + (sign * std::sqrt(std::max(0.0, s1 - 1.0))) * v[2]);
    const V3 a = v[1], n = cross(a, u), ha = h * a, hu = h * u, hn = cross(ha, hu);
    M3 r{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) r[i * 3 + j] = ha[i] * a[j] + hu[i] * u[j] + hn[i] * n[j];
    const V3 shift = (h + (-1.0) * r) * n;
    if (norm(shift) < 1e-9) continue;
    out.push_back({orthonormal(r), unit(n[2] < 0.0 ? -1.0 * shift : shift)});
  }
  return out;
}

}  // namespace

M3 rotation_between(const std::vector<Match>& matches, const M3& guess, double focal) {
  M3 r = guess;
  for (int i = 0; i < 12; ++i) {
    const double c = std::max(3.0, 40.0 * std::pow(0.6, i)) / focal;
    std::vector<double> h(9, 0.0);
    V3 g{};
    for (const auto& m : matches) {
      const V3 a = r * unit(m.first), b = unit(m.second), e = cross(a, b);
      const double w = 1.0 / (1.0 + dot(e, e) / (c * c));
      g = g + w * e;
      for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y) h[x * 3 + y] += w * ((x == y ? 1.0 : 0.0) - a[x] * a[y]);
    }
    if (!cholesky(h, 3)) break;
    cholesky_solve(h, 3, g.data());
    r = orthonormal(exp_so3(g) * r);
    if (norm(g) < 1e-7) break;
  }
  return r;
}

double parallax(const std::vector<Match>& matches, const M3& second_from_first, double focal) {
  std::vector<double> d;
  d.reserve(matches.size());
  for (const auto& m : matches) {
    const V3 a = second_from_first * m.first;
    if (a[2] <= 0.0) continue;
    d.push_back(focal * std::hypot(a[0] / a[2] - m.second[0], a[1] / a[2] - m.second[1]));
  }
  return median(std::move(d));
}

double inverse_depth(const Match& m, const Pose& pose) {
  // (R a + rho t) × b = 0 의 최소 제곱
  const V3 a = cross(m.second, pose.r * m.first), b = cross(m.second, pose.p);
  const double bb = dot(b, b);
  return bb < 1e-14 ? 0.0 : -dot(a, b) / bb;
}

std::vector<Motion> motions_between(const std::vector<Match>& matches, const M3& guess, double focal, bool rotation_known) {
  std::vector<Motion> out;
  if (matches.size() < 12) return out;
  std::vector<Match> some;  // 시작들은 고르게 솎은 짝으로
  const std::size_t stride = std::max<std::size_t>(1, matches.size() / 80);
  for (std::size_t i = 0; i < matches.size(); i += stride) some.push_back(matches[i]);
  const auto judge = [&](Epipolar e) {
    Motion best;
    best.cost = refine(matches, e, focal, 10, 2.0, 1.0, rotation_known);
    for (const double sign : {1.0, -1.0}) {
      const Pose pose{e.r, sign * e.t};
      int inliers = 0;
      for (const auto& m : matches) {
        const double rho = inverse_depth(m, pose);
        const V3 h = pose.r * m.first + rho * pose.p;
        if (rho > 0.0 && h[2] > 0.0 && focal * std::hypot(h[0] / h[2] - m.second[0], h[1] / h[2] - m.second[1]) < 2.0) ++inliers;
      }
      if (inliers > best.inliers || sign > 0.0) best.inliers = inliers, best.second_from_first = pose;
    }
    return best;
  };
  for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y)
      for (int z = 0; z <= 1; ++z) {
        if (z == 0 && (y < 0 || (y == 0 && x <= 0))) continue;  // 부호는 나중에 앞뒤로 가른다
        Epipolar e{guess, unit({static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)})};
        refine(some, e, focal, 15, 10.0, 1.5, rotation_known);
        const Motion found = judge(e);
        const bool same = std::any_of(out.begin(), out.end(), [&](Motion& o) {
          if (std::abs(dot(o.second_from_first.p, found.second_from_first.p)) < 0.985 || norm(log_so3(t(o.second_from_first.r) * found.second_from_first.r)) > 0.02) return false;
          if (found.cost < o.cost) o = found;
          return true;
        });
        if (!same) out.push_back(found);
      }
  std::sort(out.begin(), out.end(), [](const Motion& a, const Motion& b) { return a.cost < b.cost; });
  M3 h = guess;
  for (double& value : h) value /= guess[8];
  const double plane = fit_homography(matches, h, focal);
  if (!out.empty() && plane < 2.2 * out.front().cost + 0.05) {  // 평면 하나로 다 맞는다 (재는 값이 둘이라 비용도 두 배까지는 같은 것)
    std::vector<Motion> answers;
    for (const auto& pose : split_homography(h)) {
      Motion m{pose, plane, 0};
      for (const auto& match : matches) {
        const double rho = inverse_depth(match, pose);
        const V3 x = pose.r * match.first + rho * pose.p;
        m.inliers += rho > 0.0 && x[2] > 0.0 && focal * std::hypot(x[0] / x[2] - match.second[0], x[1] / x[2] - match.second[1]) < 2.0;
      }
      answers.push_back(m);
    }
    std::stable_sort(answers.begin(), answers.end(), [](const Motion& a, const Motion& b) { return a.inliers > b.inliers; });
    return answers;
  }
  return out;
}

int solve_pose(const std::vector<PointSeen>& points, Pose& pose, double focal, const PosePrior& prior, std::vector<double>* errors) {
  const Pose start = pose;
  const auto evaluate = [&](const Pose& at, double c2, std::vector<double>* h, std::array<double, 6>* g) {
    double cost = 0.0;
    const V3 dr = log_so3(at.r * t(start.r)), dp = at.p - start.p;  // 왼쪽 섭동
    const double wr = prior.rotation > 0.0 ? 1.0 / (prior.rotation * prior.rotation) : 0.0, wp = prior.position > 0.0 ? 1.0 / (prior.position * prior.position) : 0.0;
    cost += 0.5 * (wr * dot(dr, dr) + wp * dot(dp, dp));
    if (h != nullptr)
      for (int i = 0; i < 3; ++i) (*h)[i * 7] += wr, (*h)[(3 + i) * 7] += wp, (*g)[i] -= wr * dr[i], (*g)[3 + i] -= wp * dp[i];
    for (const auto& p : points) {
      const V3 ra = at.r * (p.ray + p.rho * p.from), x = ra + p.rho * at.p, slides = at.r * p.from + at.p;  // slides: 역깊이가 바뀔 때 점이 가는 쪽 (처음 본 카메라의 자리)
      if (x[2] < 1e-6) {
        cost += 0.5 * c2 * std::log1p(1e8 / c2);
        continue;
      }
      const double iz = 1.0 / x[2], u = x[0] * iz, v = x[1] * iz;
      double rx = focal * (u - p.at[0]), ry = focal * (v - p.at[1]);
      // 정보 = (I + a aᵀ)⁻¹ = LᵀL, L = I − k a aᵀ. a: 깊이가 1 σ 바뀔 때 점이 움직이는 px
      const double ax = focal * p.sigma * iz * (slides[0] - u * slides[2]), ay = focal * p.sigma * iz * (slides[1] - v * slides[2]), aa = ax * ax + ay * ay;
      const double slide = aa < 1e-12 ? 0.0 : (1.0 - 1.0 / std::sqrt(1.0 + aa)) / aa;
      const auto whiten = [&](double& x0, double& y0) {
        const double along = slide * (ax * x0 + ay * y0);
        x0 -= along * ax, y0 -= along * ay;
      };
      whiten(rx, ry);
      const double square = rx * rx + ry * ry;
      cost += 0.5 * c2 * std::log1p(square / c2);
      if (h == nullptr) continue;
      const double w = 1.0 / (1.0 + square / c2);
      const V3 ux{focal * iz, 0, -focal * iz * u}, uy{0, focal * iz, -focal * iz * v};
      const V3 rxr = cross(ra, ux), ryr = cross(ra, uy);  // d/dθ (Exp(θ) R)
      std::array<double, 6> jx{rxr[0], rxr[1], rxr[2], p.rho * ux[0], p.rho * ux[1], p.rho * ux[2]}, jy{ryr[0], ryr[1], ryr[2], p.rho * uy[0], p.rho * uy[1], p.rho * uy[2]};
      for (int a = 0; a < 6; ++a) whiten(jx[a], jy[a]);
      for (int a = 0; a < 6; ++a) {
        (*g)[a] -= w * (jx[a] * rx + jy[a] * ry);
        for (int b = 0; b <= a; ++b) (*h)[a * 6 + b] += w * (jx[a] * jx[b] + jy[a] * jy[b]);
      }
    }
    return cost;
  };
  for (const double c : {30.0, 8.0, 3.0}) {  // 넓게 시작해 좁힌다
    const double c2 = c * c;
    double lambda = 1e-4;
    for (int i = 0; i < 8; ++i) {
      std::vector<double> h(36, 0.0);
      std::array<double, 6> g{};
      const double cost = evaluate(pose, c2, &h, &g);
      bool moved = false;
      for (int attempt = 0; attempt < 4 && !moved; ++attempt) {
        auto damped = h;
        auto step = g;
        for (int a = 0; a < 6; ++a) damped[a * 7] += lambda * h[a * 7] + 1e-9;
        if (!cholesky(damped, 6)) {
          lambda *= 10.0;
          continue;
        }
        cholesky_solve(damped, 6, step.data());
        const Pose next{orthonormal(exp_so3({step[0], step[1], step[2]}) * pose.r), pose.p + V3{step[3], step[4], step[5]}};
        const double after = evaluate(next, c2, nullptr, nullptr);
        if (after < cost) {
          moved = true, pose = next, lambda *= 0.2;
          if (cost - after < 1e-4 * cost) i = 8;
        } else {
          lambda = std::max(lambda, 1e-6) * 10.0;
        }
      }
      if (!moved) break;
    }
  }
  int inliers = 0;
  if (errors != nullptr) errors->assign(points.size(), 1e9);
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto& p = points[i];
    const V3 slides = pose.r * p.from + pose.p, x = pose.r * p.ray + p.rho * slides;
    if (x[2] < 1e-6) continue;
    const V2 at = project(x);
    const double rx = focal * (at[0] - p.at[0]), ry = focal * (at[1] - p.at[1]), ax = focal * p.sigma / x[2] * (slides[0] - at[0] * slides[2]), ay = focal * p.sigma / x[2] * (slides[1] - at[1] * slides[2]);
    const double along = ax * rx + ay * ry, error = std::sqrt(std::max(0.0, rx * rx + ry * ry - along * along / (1.0 + ax * ax + ay * ay)));
    inliers += error < 3.0;
    if (errors != nullptr) (*errors)[i] = error;
  }
  return inliers;
}

std::optional<InertialAlignment> align_inertial(std::vector<InertialKey> keys, const V3& lever, const ImuNoise& noise, double gravity, std::size_t from) {
  const std::size_t count = keys.size();
  if (count < 4) return std::nullopt;
  constexpr double kGyroBias = 0.05, kAccelBias = 0.15;            // 시작 bias 의 σ (rad/s, m/s²): 폰 MEMS 의 흔한 크기
  constexpr double kVisualPosition = 0.004, kVisualRotation = 0.002;  // 영상 자세의 σ (m, rad): 잡음 모델이 IMU 만 보고 지나치게 믿지 않게
  // 모르는 것: s(또는 log s), 중력 (3 또는 접선 2), bg 3, ba 3, v 3n
  double scale = 1.0;
  V3 g{0, 0, -gravity}, bg{}, ba{};
  std::vector<V3> v(count, V3{});
  std::vector<double> h;
  double chi = 0.0;
  int terms = 0;
  constexpr int kLinear = 3, kIterations = 9;  // 앞의 몇 번은 중력의 크기를 풀어 두고 (선형이라 짐작이 필요 없다), 뒤에는 크기를 묶는다
  int n = 0;
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const bool linear = iteration < kLinear;
    const int ng = linear ? 3 : 2, head = 1 + ng + 6;
    n = head + 3 * static_cast<int>(count);
    if (iteration == kLinear) {
      if (scale <= 0.0 || norm(g) < 0.3 * gravity || norm(g) > 3.0 * gravity) return std::nullopt;
      g = gravity * unit(g);
    }
    h.assign(static_cast<std::size_t>(n) * n, 0.0);
    std::vector<double> b(n, 0.0);
    chi = 0.0, terms = 0;
    const auto axes = tangents(unit(g));
    for (int i = 0; i < 3; ++i) {
      const double wg = 1.0 / (kGyroBias * kGyroBias), wa = 1.0 / (kAccelBias * kAccelBias);
      h[static_cast<std::size_t>(1 + ng + i) * n + 1 + ng + i] += wg, b[1 + ng + i] -= wg * bg[i];
      h[static_cast<std::size_t>(4 + ng + i) * n + 4 + ng + i] += wa, b[4 + ng + i] -= wa * ba[i];
    }
    for (std::size_t j = 1; j < count; ++j) {
      auto& pre = keys[j].imu;
      if (pre.broken || pre.dt <= 0.0) continue;
      if (iteration > 0 && (norm(bg - pre.bg) > 0.005 || norm(ba - pre.ba) > 0.05)) pre.repropagate(bg, ba, noise);
      const double dt = pre.dt;
      const auto& ki = keys[j - 1];
      const auto& kj = keys[j];
      const M3 rit = t(ki.r);
      const auto delta = pre.corrected(bg, ba);
      const V3 gap = kj.camera - ki.camera, arm = (kj.r + (-1.0) * ki.r) * lever;
      const V3 rp = rit * (scale * gap - arm - dt * v[j - 1] - (0.5 * dt * dt) * g) - delta.p;
      const V3 rr = log_so3(t(delta.r) * (rit * kj.r));
      const V3 rv = rit * (v[j] - v[j - 1] - dt * g) - delta.v;
      // 야코비안 9 x (head + 6)
      const int width = head + 6;
      std::vector<double> jac(static_cast<std::size_t>(9) * width, 0.0);
      const auto put = [&](int row, int column, const M3& m) {
        for (int a = 0; a < 3; ++a)
          for (int c = 0; c < 3; ++c) jac[static_cast<std::size_t>(row + a) * width + column + c] = m[a * 3 + c];
      };
      const V3 ds = (linear ? 1.0 : scale) * (rit * gap);
      for (int a = 0; a < 3; ++a) jac[static_cast<std::size_t>(a) * width] = ds[a];
      if (linear) {
        put(0, 1, (-0.5 * dt * dt) * rit), put(6, 1, (-dt) * rit);
      } else {
        for (int k = 0; k < 2; ++k) {
          const V3 dg = gravity * (rit * axes[k]);
          for (int a = 0; a < 3; ++a) jac[static_cast<std::size_t>(a) * width + 1 + k] = -0.5 * dt * dt * dg[a], jac[static_cast<std::size_t>(6 + a) * width + 1 + k] = -dt * dg[a];
        }
      }
      put(0, 1 + ng, -1.0 * pre.p_bg), put(0, 4 + ng, -1.0 * pre.p_ba), put(6, 1 + ng, -1.0 * pre.v_bg), put(6, 4 + ng, -1.0 * pre.v_ba);
      put(3, 1 + ng, -1.0 * (right_jacobian_inverse(rr) * (t(exp_so3(rr)) * (right_jacobian(pre.r_bg * (bg - pre.bg)) * pre.r_bg))));
      put(0, head, (-dt) * rit), put(6, head, -1.0 * rit), put(6, head + 3, rit);
      std::vector<double> l(pre.covariance.begin(), pre.covariance.end());
      for (int a = 0; a < 3; ++a) l[a * 10] += 2.0 * kVisualPosition * kVisualPosition, l[(3 + a) * 10] += 2.0 * kVisualRotation * kVisualRotation, l[(6 + a) * 10] += 1e-8 + std::pow(gravity * kVisualRotation * dt, 2);
      if (!cholesky(l, 9)) continue;
      // L⁻¹ 로 희게
      const auto whiten = [&](double* x, int step) {
        for (int a = 0; a < 9; ++a) {
          double s = x[a * step];
          for (int k = 0; k < a; ++k) s -= l[a * 9 + k] * x[k * step];
          x[a * step] = s / l[a * 10];
        }
      };
      std::array<double, 9> r{rp[0], rp[1], rp[2], rr[0], rr[1], rr[2], rv[0], rv[1], rv[2]};
      whiten(r.data(), 1);
      for (int c = 0; c < width; ++c) whiten(jac.data() + c, width);
      for (const double value : r) chi += value * value;
      terms += 9;
      const auto index = [&](int c) { return c < head ? c : head + 3 * static_cast<int>(j - 1) + c - head; };
      for (int c = 0; c < width; ++c) {
        for (int a = 0; a < 9; ++a) b[index(c)] -= jac[static_cast<std::size_t>(a) * width + c] * r[a];
        for (int d = 0; d < width; ++d) {
          double sum = 0.0;
          for (int a = 0; a < 9; ++a) sum += jac[static_cast<std::size_t>(a) * width + c] * jac[static_cast<std::size_t>(a) * width + d];
          h[static_cast<std::size_t>(index(c)) * n + index(d)] += sum;
        }
      }
    }
    for (int i = 0; i < n; ++i) h[static_cast<std::size_t>(i) * n + i] += 1e-6;  // 이어지지 않은 속도 (IMU 가 끊긴 곳)
    if (!cholesky(h, n)) return std::nullopt;
    cholesky_solve(h, n, b.data());
    if (linear) {
      scale += b[0];
      g = g + V3{b[1], b[2], b[3]};
    } else {
      scale *= std::exp(std::clamp(b[0], -0.5, 0.5));
      g = gravity * unit(g + (gravity * b[1]) * axes[0] + (gravity * b[2]) * axes[1]);
    }
    for (int i = 0; i < 3; ++i) bg[i] += b[1 + ng + i], ba[i] += b[4 + ng + i];
    for (std::size_t j = 0; j < count; ++j)
      for (int i = 0; i < 3; ++i) v[j][i] += b[head + 3 * j + i];
  }
  const int free = terms - n + 6;  // bias prior 여섯
  if (free <= 0 || !(scale > 0.0) || !std::isfinite(scale)) return std::nullopt;
  InertialAlignment out;
  out.scale = scale, out.gravity = g, out.bg = bg, out.ba = ba, out.v = v, out.fit = chi / free;
  const double inflate = std::max(0.25, out.fit);  // 잡음의 크기를 실제 잔차로 고친다 (위의 σ 들은 넉넉히 잡았다). 이웃한 잔차는 서로 닮아 반 (σ 의) 아래로는 믿지 않는다
  std::vector<double> e(n, 0.0);
  e[0] = 1.0;
  cholesky_solve(h, n, e.data());
  out.scale_sigma = std::sqrt(inflate * e[0]);
  // from 번째 장의 [v bg ba] 주변 공분산 → 정보
  std::array<int, 9> at;
  const int head = 9;
  for (int i = 0; i < 3; ++i) at[i] = head + 3 * static_cast<int>(from) + i, at[3 + i] = 3 + i, at[6 + i] = 6 + i;
  std::vector<double> covariance(81);
  for (int c = 0; c < 9; ++c) {
    std::fill(e.begin(), e.end(), 0.0);
    e[at[c]] = 1.0;
    cholesky_solve(h, n, e.data());
    for (int r = 0; r < 9; ++r) covariance[r * 9 + c] = inflate * e[at[r]];
  }
  if (!cholesky(covariance, 9)) return std::nullopt;
  for (int c = 0; c < 9; ++c) {
    std::array<double, 9> x{};
    x[c] = 1.0;
    cholesky_solve(covariance, 9, x.data());
    for (int r = 0; r < 9; ++r) out.information[r * 9 + c] = x[r];
  }
  return out;
}

}  // namespace srf_localization::visual
