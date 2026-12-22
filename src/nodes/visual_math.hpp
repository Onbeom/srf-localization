#pragma once

// visual_odometry 의 작은 선형대수 (3 벡터 · 3x3 · SO(3) · Cholesky). 이 저장소는 Eigen 을 쓰지 않는다.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace srf_localization::visual {

using V2 = std::array<double, 2>;
using V3 = std::array<double, 3>;
using M3 = std::array<double, 9>;  // 행 우선

inline constexpr M3 kIdentity{1, 0, 0, 0, 1, 0, 0, 0, 1};

inline V3 operator+(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 operator-(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 operator*(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 unit(const V3& a) { return (1.0 / std::max(norm(a), 1e-300)) * a; }

inline V3 operator*(const M3& r, const V3& v) {
  return {r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2], r[6] * v[0] + r[7] * v[1] + r[8] * v[2]};
}
inline M3 operator*(const M3& a, const M3& b) {
  M3 c;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return c;
}
inline M3 operator+(const M3& a, const M3& b) {
  M3 c;
  for (int i = 0; i < 9; ++i) c[i] = a[i] + b[i];
  return c;
}
inline M3 operator*(double s, const M3& a) {
  M3 c;
  for (int i = 0; i < 9; ++i) c[i] = s * a[i];
  return c;
}
inline M3 t(const M3& r) { return {r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]}; }
inline V3 row(const M3& m, int i) { return {m[i * 3], m[i * 3 + 1], m[i * 3 + 2]}; }
inline M3 hat(const V3& v) { return {0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0}; }

inline M3 exp_so3(const V3& w) {
  const double angle = norm(w), a2 = angle * angle;
  const double s = angle < 1e-6 ? 1.0 - a2 / 6.0 : std::sin(angle) / angle, c = angle < 1e-6 ? 0.5 - a2 / 24.0 : (1.0 - std::cos(angle)) / a2;
  const M3 k = hat(w);
  return kIdentity + s * k + c * (k * k);
}
inline V3 log_so3(const M3& r) {
  // 사원수를 거친다: 180° 가까이에서도 축을 잃지 않는다
  const double trace = r[0] + r[4] + r[8];
  double w, x, y, z;
  if (trace > 0.0) {
    const double s = 2.0 * std::sqrt(trace + 1.0);
    w = 0.25 * s, x = (r[7] - r[5]) / s, y = (r[2] - r[6]) / s, z = (r[3] - r[1]) / s;
  } else if (r[0] > r[4] && r[0] > r[8]) {
    const double s = 2.0 * std::sqrt(std::max(1e-300, 1.0 + r[0] - r[4] - r[8]));
    w = (r[7] - r[5]) / s, x = 0.25 * s, y = (r[1] + r[3]) / s, z = (r[2] + r[6]) / s;
  } else if (r[4] > r[8]) {
    const double s = 2.0 * std::sqrt(std::max(1e-300, 1.0 + r[4] - r[0] - r[8]));
    w = (r[2] - r[6]) / s, x = (r[1] + r[3]) / s, y = 0.25 * s, z = (r[5] + r[7]) / s;
  } else {
    const double s = 2.0 * std::sqrt(std::max(1e-300, 1.0 + r[8] - r[0] - r[4]));
    w = (r[3] - r[1]) / s, x = (r[2] + r[6]) / s, y = (r[5] + r[7]) / s, z = 0.25 * s;
  }
  if (w < 0.0) w = -w, x = -x, y = -y, z = -z;
  const double sine = std::sqrt(x * x + y * y + z * z);
  const double scale = sine < 1e-9 ? 2.0 : 2.0 * std::atan2(sine, w) / sine;
  return {scale * x, scale * y, scale * z};
}
// Exp(w + d) ≈ Exp(w) Exp(Jr(w) d)
inline M3 right_jacobian(const V3& w) {
  const double angle = norm(w), a2 = angle * angle;
  const M3 k = hat(w);
  if (angle < 1e-5) return kIdentity + (-0.5) * k;
  return kIdentity + (-(1.0 - std::cos(angle)) / a2) * k + ((angle - std::sin(angle)) / (a2 * angle)) * (k * k);
}
inline M3 right_jacobian_inverse(const V3& w) {
  const double angle = norm(w), a2 = angle * angle;
  const M3 k = hat(w);
  if (angle < 1e-5) return kIdentity + 0.5 * k;
  return kIdentity + 0.5 * k + (1.0 / a2 - (1.0 + std::cos(angle)) / (2.0 * angle * std::sin(angle))) * (k * k);
}
// 곱셈이 쌓이며 틀어진 회전을 다시 직교로 (Gram–Schmidt)
inline M3 orthonormal(const M3& r) {
  const V3 x = unit({r[0], r[3], r[6]}), y0{r[1], r[4], r[7]};
  const V3 y = unit(y0 - dot(x, y0) * x), z = cross(x, y);
  return {x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]};
}
// from 을 to 로 돌리는 가장 짧은 회전 (둘 다 단위 벡터)
inline M3 shortest_rotation(const V3& from, const V3& to) {
  const V3 axis = cross(from, to);
  const double sine = norm(axis), cosine = dot(from, to);
  if (sine < 1e-9) {
    if (cosine > 0.0) return kIdentity;
    const V3 other = std::abs(from[0]) < 0.9 ? V3{1, 0, 0} : V3{0, 1, 0};
    return exp_so3(3.14159265358979323846 * unit(cross(from, other)));
  }
  return exp_so3((std::atan2(sine, cosine) / sine) * axis);
}

struct Pose {  // parent_from_child
  M3 r = kIdentity;
  V3 p{};
};
inline V3 operator*(const Pose& a, const V3& v) { return a.r * v + a.p; }
inline Pose operator*(const Pose& a, const Pose& b) { return {a.r * b.r, a.r * b.p + a.p}; }
inline Pose inverse(const Pose& a) { return {t(a.r), -1.0 * (t(a.r) * a.p)}; }

// 대칭 행렬 (n x n, 행 우선, 아래 삼각만 읽는다) 의 Cholesky. 양정치가 아니면 false
inline bool cholesky(std::vector<double>& a, int n) {
  for (int j = 0; j < n; ++j) {
    double* rj = a.data() + j * n;
    double d = rj[j];
    for (int k = 0; k < j; ++k) d -= rj[k] * rj[k];
    if (!(d > 0.0)) return false;
    const double root = std::sqrt(d), inverse = 1.0 / root;
    rj[j] = root;
    for (int i = j + 1; i < n; ++i) {
      double* ri = a.data() + i * n;
      double s = ri[j];
      for (int k = 0; k < j; ++k) s -= ri[k] * rj[k];
      ri[j] = s * inverse;
    }
  }
  return true;
}
inline void cholesky_solve(const std::vector<double>& l, int n, double* x) {
  for (int i = 0; i < n; ++i) {
    double s = x[i];
    for (int k = 0; k < i; ++k) s -= l[i * n + k] * x[k];
    x[i] = s / l[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    const double value = x[i] / l[i * n + i];
    x[i] = value;
    for (int k = 0; k < i; ++k) x[k] -= l[i * n + k] * value;  // 행 우선이라 이쪽이 캐시에 맞다
  }
}

}  // namespace srf_localization::visual
