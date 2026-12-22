#include "visual_tracker.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <random>

namespace srf_localization::visual {

namespace {

constexpr double kMinDeviation = 1.5;    // 조각의 밝기 표준편차가 이보다 작으면 (0 – 255) 무늬가 없다
constexpr double kMinCorrelation = 0.8;  // 틀과의 정규화 상관
constexpr float kMinCorner = 15.0F;      // 작은 고유값의 절대 문턱: 흰 벽의 JPEG 칸 경계 · 잡음을 모서리로 뽑지 않는다
constexpr int kBorder = 8;

float smooth_at(const Gray& g, float x, float y) {
  x = std::clamp(x, 0.0F, static_cast<float>(g.width) - 1.001F), y = std::clamp(y, 0.0F, static_cast<float>(g.height) - 1.001F);
  const int ix = static_cast<int>(x), iy = static_cast<int>(y);
  const float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy);
  const float* a = g.data.data() + static_cast<std::size_t>(iy) * g.width + ix;
  const float* b = a + g.width;
  return (1 - fy) * ((1 - fx) * a[0] + fx * a[1]) + fy * ((1 - fx) * b[0] + fx * b[1]);
}

// 틀의 격자를 A · d + c 로 옮겨 읽는다. 평균을 빼고, 표준편차를 준다
double sample(const Gray& g, double cx, double cy, const Affine& a, std::array<float, Patch::kCount>& out) {
  constexpr int r = Patch::kRadius;
  const double reach_x = r * (std::abs(a[0]) + std::abs(a[1])), reach_y = r * (std::abs(a[2]) + std::abs(a[3]));
  const bool inside = cx - reach_x >= 0.0 && cy - reach_y >= 0.0 && cx + reach_x < g.width - 1 && cy + reach_y < g.height - 1;
  float sum = 0.0F;
  int k = 0;
  const float ax = static_cast<float>(a[0]), ay = static_cast<float>(a[2]);
  for (int v = -r; v <= r; ++v) {
    const float x0 = static_cast<float>(cx + a[1] * v), y0 = static_cast<float>(cy + a[3] * v);
    if (inside) {
      for (int u = -r; u <= r; ++u, ++k) {
        const float x = x0 + ax * static_cast<float>(u), y = y0 + ay * static_cast<float>(u);
        const int ix = static_cast<int>(x), iy = static_cast<int>(y);
        const float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy);
        const float* p = g.data.data() + static_cast<std::size_t>(iy) * g.width + ix;
        const float* q = p + g.width;
        out[k] = (1 - fy) * ((1 - fx) * p[0] + fx * p[1]) + fy * ((1 - fx) * q[0] + fx * q[1]);
      }
    } else {
      for (int u = -r; u <= r; ++u, ++k) out[k] = smooth_at(g, x0 + ax * static_cast<float>(u), y0 + ay * static_cast<float>(u));
    }
  }
  for (const float value : out) sum += value;
  const float mean = sum / Patch::kCount;
  float squares = 0.0F;
  for (float& value : out) value -= mean, squares += value * value;
  return std::sqrt(squares / Patch::kCount);
}

}  // namespace

Pyramid make_pyramid(const std::uint8_t* gray, int width, int height, int stride) {
  Pyramid out;
  Gray& base = out.level[0];
  base.width = width, base.height = height, base.data.resize(static_cast<std::size_t>(width) * height);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) base.data[static_cast<std::size_t>(y) * width + x] = gray[static_cast<std::size_t>(y) * stride + x];
  std::vector<float> rows;
  for (int l = 1; l < Pyramid::kLevels; ++l) {  // 1 4 6 4 1 로 흐려서 반으로
    const Gray& up = out.level[l - 1];
    Gray& down = out.level[l];
    down.width = up.width / 2, down.height = up.height / 2;
    down.data.resize(static_cast<std::size_t>(down.width) * down.height);
    rows.resize(static_cast<std::size_t>(down.width) * up.height);
    for (int y = 0; y < up.height; ++y) {
      const float* s = up.data.data() + static_cast<std::size_t>(y) * up.width;
      for (int x = 0; x < down.width; ++x) {
        const int c = 2 * x, m1 = std::max(c - 1, 0), m2 = std::max(c - 2, 0), p1 = std::min(c + 1, up.width - 1), p2 = std::min(c + 2, up.width - 1);
        rows[static_cast<std::size_t>(y) * down.width + x] = (s[m2] + s[p2] + 4.0F * (s[m1] + s[p1]) + 6.0F * s[c]) / 16.0F;
      }
    }
    for (int y = 0; y < down.height; ++y) {
      const int c = 2 * y;
      const auto line = [&](int i) { return rows.data() + static_cast<std::size_t>(std::clamp(i, 0, up.height - 1)) * down.width; };
      const float *a = line(c - 2), *b = line(c - 1), *m = line(c), *d = line(c + 1), *e = line(c + 2);
      for (int x = 0; x < down.width; ++x) down.data[static_cast<std::size_t>(y) * down.width + x] = (a[x] + e[x] + 4.0F * (b[x] + d[x]) + 6.0F * m[x]) / 16.0F;
    }
  }
  return out;
}

Patch::Patch(const Pyramid& key, const V2& at) {
  for (int l = 0; l < Pyramid::kLevels; ++l) {
    const Gray& g = key.level[l];
    Level& level = levels_[l];
    const double scale = 1.0 / (1 << l), cx = at[0] * scale, cy = at[1] * scale;
    level.deviation = sample(g, cx, cy, kNoAffine, level.value);
    double xx = 0, xy = 0, yy = 0;
    int k = 0;
    for (int v = -kRadius; v <= kRadius; ++v)
      for (int u = -kRadius; u <= kRadius; ++u, ++k) {
        const float x = static_cast<float>(cx + u), y = static_cast<float>(cy + v);
        level.dx[k] = 0.5F * (smooth_at(g, x + 1, y) - smooth_at(g, x - 1, y));
        level.dy[k] = 0.5F * (smooth_at(g, x, y + 1) - smooth_at(g, x, y - 1));
        xx += level.dx[k] * level.dx[k], xy += level.dx[k] * level.dy[k], yy += level.dy[k] * level.dy[k];
      }
    const double determinant = xx * yy - xy * xy;
    level.usable = level.deviation > kMinDeviation && determinant > 1e-3 * (xx + yy) * (xx + yy) * 0.25;
    if (level.usable) level.inverse = {yy / determinant, -xy / determinant, xx / determinant};
  }
  // 1 단의 6 자유도: d(at) 2, dA 4
  std::vector<double> h(36, 0.0);
  int k = 0;
  const Level& one = levels_[1];
  for (int v = -kRadius; v <= kRadius; ++v)
    for (int u = -kRadius; u <= kRadius; ++u, ++k) {
      const double gx = one.dx[k], gy = one.dy[k];
      const std::array<double, 6> j{gx, gy, gx * u, gx * v, gy * u, gy * v};
      for (int a = 0; a < 6; ++a)
        for (int b = 0; b <= a; ++b) h[a * 6 + b] += j[a] * j[b];
    }
  for (int a = 0; a < 6; ++a) h[a * 7] *= 1.02;  // 무늬가 한 방향뿐인 점에서 크기 · 기울기가 튀지 않게
  affine_usable_ = one.usable && cholesky(h, 6);
  std::copy(h.begin(), h.end(), affine_.begin());
}

bool Patch::find(const Pyramid& frame, V2& at, Affine& affine) const {
  if (!levels_[0].usable) return false;
  std::array<float, kCount> now;
  double x = at[0], y = at[1];
  Affine a = affine;
  double correlation = 0.0;
  for (int l = Pyramid::kLevels - 1; l >= 0; --l) {
    const Level& level = levels_[l];
    if (!level.usable) continue;
    const Gray& g = frame.level[l];
    const double scale = 1.0 / (1 << l);
    double cx = x * scale, cy = y * scale;
    const auto correlate = [&](double deviation) {
      double sum = 0.0;
      for (int k = 0; k < kCount; ++k) sum += static_cast<double>(now[k]) * level.value[k];
      return sum / (kCount * deviation * level.deviation);
    };
    for (int i = 0; i < 12; ++i) {
      const double deviation = sample(g, cx, cy, a, now);
      if (deviation < 0.3 * kMinDeviation) return false;
      const float gain = static_cast<float>(level.deviation / deviation);  // 노출 · 흐림으로 달라진 대비
      float bx = 0.0F, by = 0.0F;
      for (int k = 0; k < kCount; ++k) {
        const float e = gain * now[k] - level.value[k];
        bx += e * level.dx[k], by += e * level.dy[k];
      }
      // 거꾸로 맞춘다 (inverse compositional): 틀을 옮긴 만큼의 반대로
      const double ux = level.inverse[0] * bx + level.inverse[1] * by, uy = level.inverse[1] * bx + level.inverse[2] * by;
      const double sx = a[0] * ux + a[1] * uy, sy = a[2] * ux + a[3] * uy;
      cx -= sx, cy -= sy;
      if (!(std::abs(cx - x * scale) < 40.0 && std::abs(cy - y * scale) < 40.0)) return false;
      if (sx * sx + sy * sy < (l == 0 ? 4e-4 : 2.5e-3)) break;
    }
    if (l == 1 && affine_usable_) {
      std::vector<double> factor(affine_.begin(), affine_.end());
      Affine tried = a;
      double tx = cx, ty = cy;
      bool good = true;
      for (int i = 0; i < 8 && good; ++i) {
        const double deviation = sample(g, tx, ty, tried, now);
        if (deviation < 0.3 * kMinDeviation) { good = false; break; }
        const float gain = static_cast<float>(level.deviation / deviation);
        std::array<double, 6> b{};
        int k = 0;
        for (int v = -kRadius; v <= kRadius; ++v)
          for (int u = -kRadius; u <= kRadius; ++u, ++k) {
            const double e = gain * now[k] - level.value[k], ex = e * level.dx[k], ey = e * level.dy[k];
            b[0] += ex, b[1] += ey, b[2] += ex * u, b[3] += ex * v, b[4] += ey * u, b[5] += ey * v;
          }
        cholesky_solve(factor, 6, b.data());
        // W ← W ∘ ΔW⁻¹, ΔW = [I + D | d]
        const double m0 = 1.0 + b[2], m1 = b[3], m2 = b[4], m3 = 1.0 + b[5], det = m0 * m3 - m1 * m2;
        if (std::abs(det) < 0.2) { good = false; break; }
        const Affine inv{m3 / det, -m1 / det, -m2 / det, m0 / det};
        const Affine next{tried[0] * inv[0] + tried[1] * inv[2], tried[0] * inv[1] + tried[1] * inv[3], tried[2] * inv[0] + tried[3] * inv[2], tried[2] * inv[1] + tried[3] * inv[3]};
        tx -= next[0] * b[0] + next[1] * b[1], ty -= next[2] * b[0] + next[3] * b[1];
        tried = next;
        const double area = tried[0] * tried[3] - tried[1] * tried[2];
        good = area > 0.4 && area < 2.5 && std::abs(tx - cx) < 4.0 && std::abs(ty - cy) < 4.0;
        if (b[0] * b[0] + b[1] * b[1] < 1e-3 && std::abs(b[2]) + std::abs(b[3]) + std::abs(b[4]) + std::abs(b[5]) < 0.01) break;
      }
      if (good) a = tried, cx = tx, cy = ty;
    }
    if (l <= 1) {
      const double deviation = sample(g, cx, cy, a, now);
      if (deviation < 0.3 * kMinDeviation) return false;
      correlation = correlate(deviation);
      if (correlation < kMinCorrelation - (l == 0 ? 0.1 : 0.0)) return false;  // 0 단은 흐림 · 잡음에 더 흔들린다
    }
    x = cx / scale, y = cy / scale;
  }
  if (!(x >= kBorder && y >= kBorder && x < frame.level[0].width - kBorder && y < frame.level[0].height - kBorder)) return false;
  at = {x, y}, affine = a;
  return true;
}

M3 rotation_of_images(const Pyramid& last, const Pyramid& now, const Lens& lens, const M3& guess) {
  constexpr int l = Pyramid::kLevels - 1;
  const Gray &a = last.level[l], &b = now.level[l];
  const double s = 1.0 / (1 << l), fx = lens.fx * s, fy = lens.fy * s, cx = lens.cx * s, cy = lens.cy * s;
  struct Pixel {
    V3 ray;
    float value;
    std::array<double, 3> j;  // 밝기의 회전 미분 (last 를 돌릴 때)
  };
  std::vector<Pixel> pixels;
  pixels.reserve(a.data.size());
  for (int y = 1; y < a.height - 1; ++y)
    for (int x = 1; x < a.width - 1; ++x) {
      const double gx = 0.5 * fx * (a.at(x + 1, y) - a.at(x - 1, y)), gy = 0.5 * fy * (a.at(x, y + 1) - a.at(x, y - 1));
      const V3 ray{(x - cx) / fx, (y - cy) / fy, 1.0};
      pixels.push_back({ray, a.at(x, y), cross(ray, {gx, gy, -gx * ray[0] - gy * ray[1]})});  // d I(π(Exp(δ) ray)) / dδ
    }
  const auto run = [&](M3 r, double& cost) {
    double gain = 1.0, offset = 0.0;
    for (int i = 0; i < 12; ++i) {
      std::vector<double> h(25, 0.0);
      std::array<double, 5> g{};
      double sum = 0.0;
      int count = 0;
      for (const auto& p : pixels) {
        const V3 q = r * p.ray;
        if (q[2] < 0.2) continue;
        const double u = fx * q[0] / q[2] + cx, v = fy * q[1] / q[2] + cy;
        if (!(u >= 0.0 && v >= 0.0 && u < b.width - 1.001 && v < b.height - 1.001)) continue;
        const double e = smooth_at(b, static_cast<float>(u), static_cast<float>(v)) - gain * p.value - offset, w = 1.0 / (1.0 + e * e / 225.0);
        sum += 225.0 * std::log1p(e * e / 225.0), ++count;
        const std::array<double, 5> j{p.j[0], p.j[1], p.j[2], -0.01 * p.value, -1.0};
        for (int m = 0; m < 5; ++m) {
          g[m] -= w * j[m] * e;
          for (int n = 0; n <= m; ++n) h[m * 5 + n] += w * j[m] * j[n];
        }
      }
      if (count * 4 < static_cast<int>(pixels.size())) {  // 너무 많이 돌아 겹치지 않는다
        cost = 1e300;
        return guess;
      }
      cost = sum / count;
      for (int m = 0; m < 5; ++m) h[m * 6] = h[m * 6] * 1.001 + 1e-3;
      if (!cholesky(h, 5)) break;
      cholesky_solve(h, 5, g.data());
      r = orthonormal(r * exp_so3({g[0], g[1], g[2]}));
      gain += 0.01 * g[3], offset += g[4];
      if (std::abs(g[0]) + std::abs(g[1]) + std::abs(g[2]) < 2e-4) break;
    }
    return r;
  };
  double from_guess = 0.0, from_rest = 0.0;
  const M3 first = run(guess, from_guess), second = run(kIdentity, from_rest);
  return from_rest < 0.98 * from_guess ? second : first;
}

std::vector<Corner> find_corners(const Gray& image, const std::vector<V2>& taken, std::size_t count, double distance) {
  const int w = image.width, h = image.height;
  constexpr int r = 2;  // 5x5 창
  if (w < 4 * kBorder || h < 4 * kBorder || count == 0) return {};
  // 기울기의 곱을 세로로 미리 더한다
  std::vector<float> xx(static_cast<std::size_t>(w) * h), xy(xx.size()), yy(xx.size());
  for (int y = 1; y < h - 1; ++y)
    for (int x = 1; x < w - 1; ++x) {
      const float* p = image.data.data() + static_cast<std::size_t>(y) * w + x;
      const float gx = (p[1 - w] + 2 * p[1] + p[1 + w] - p[-1 - w] - 2 * p[-1] - p[-1 + w]) / 8.0F, gy = (p[w - 1] + 2 * p[w] + p[w + 1] - p[-w - 1] - 2 * p[-w] - p[-w + 1]) / 8.0F;
      const std::size_t i = static_cast<std::size_t>(y) * w + x;
      xx[i] = gx * gx, xy[i] = gx * gy, yy[i] = gy * gy;
    }
  std::vector<float> cx(w), cy(w), cz(w), score(xx.size(), 0.0F);
  for (int y = kBorder; y < h - kBorder; ++y) {
    std::fill(cx.begin(), cx.end(), 0.0F), std::fill(cy.begin(), cy.end(), 0.0F), std::fill(cz.begin(), cz.end(), 0.0F);
    for (int v = -r; v <= r; ++v) {
      const std::size_t at = static_cast<std::size_t>(y + v) * w;
      for (int x = 0; x < w; ++x) cx[x] += xx[at + x], cy[x] += xy[at + x], cz[x] += yy[at + x];
    }
    for (int x = kBorder; x < w - kBorder; ++x) {
      float a = 0, b = 0, c = 0;
      for (int u = -r; u <= r; ++u) a += cx[x + u], b += cy[x + u], c += cz[x + u];
      score[static_cast<std::size_t>(y) * w + x] = 0.5F * (a + c - std::sqrt((a - c) * (a - c) + 4.0F * b * b));
    }
  }
  // 칸마다 가장 센 것을 모아 센 차례로
  std::vector<Corner> candidates;
  const int cell = std::max(4, static_cast<int>(distance / 2.0));
  for (int y0 = kBorder; y0 < h - kBorder; y0 += cell)
    for (int x0 = kBorder; x0 < w - kBorder; x0 += cell) {
      Corner best{{}, kMinCorner};
      for (int y = y0; y < std::min(y0 + cell, h - kBorder); ++y)
        for (int x = x0; x < std::min(x0 + cell, w - kBorder); ++x)
          if (const float s = score[static_cast<std::size_t>(y) * w + x]; s > best.score) best = {{static_cast<double>(x), static_cast<double>(y)}, s};
      if (best.score > kMinCorner) candidates.push_back(best);
    }
  std::stable_sort(candidates.begin(), candidates.end(), [](const Corner& a, const Corner& b) { return a.score > b.score; });
  std::vector<V2> used = taken;
  std::vector<Corner> out;
  for (const auto& c : candidates) {
    if (out.size() >= count) break;
    if (std::any_of(used.begin(), used.end(), [&](const V2& u) { const double dx = u[0] - c.at[0], dy = u[1] - c.at[1]; return dx * dx + dy * dy < distance * distance; })) continue;
    used.push_back(c.at), out.push_back(c);
  }
  return out;
}

Descriptor describe(const Pyramid& image, const V2& at) {
  static const auto pairs = [] {
    std::array<std::array<float, 4>, 256> out;
    std::mt19937 random(7);
    std::normal_distribution<float> spread(0.0F, 5.0F);
    for (auto& p : out)
      for (float& v : p) v = std::clamp(std::round(spread(random)), -12.0F, 12.0F);
    return out;
  }();
  const Gray& g = image.level[1];  // 반 크기: 이미 한 번 흐려졌다
  const float x = static_cast<float>(at[0] / 2.0), y = static_cast<float>(at[1] / 2.0);
  Descriptor out{};
  for (std::size_t i = 0; i < pairs.size(); ++i)
    if (smooth_at(g, x + pairs[i][0], y + pairs[i][1]) < smooth_at(g, x + pairs[i][2], y + pairs[i][3])) out[i / 64] |= std::uint64_t{1} << (i % 64);
  return out;
}

int difference(const Descriptor& a, const Descriptor& b) {
  int sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += std::popcount(a[i] ^ b[i]);
  return sum;
}

}  // namespace srf_localization::visual
