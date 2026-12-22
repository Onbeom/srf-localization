#pragma once

// 시험용 방: 무늬가 있는 상자 (여섯 면) 를 핀홀 카메라로 그린다. 참값을 안다
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "../src/nodes/visual_math.hpp"

namespace visual_test {

using namespace srf_localization::visual;

class Room {
 public:
  static constexpr int kTexture = 1024;
  static constexpr double kTexel = 0.012;  // m
  explicit Room(V3 low = {-4, -3, 0}, V3 high = {4, 3, 3}, std::uint32_t seed = 1) : low_(low), high_(high) {
    std::mt19937 random(seed);
    for (auto& face : faces_) {
      face.assign(static_cast<std::size_t>(kTexture) * kTexture, 120.0F);
      std::uniform_int_distribution<int> at(0, kTexture - 1), size(4, 40);
      std::uniform_real_distribution<float> shade(30.0F, 220.0F);
      for (int i = 0; i < 1600; ++i) {  // 네모들
        const int x0 = at(random), y0 = at(random), w = size(random), h = size(random);
        const float value = shade(random);
        for (int y = y0; y < std::min(kTexture, y0 + h); ++y)
          for (int x = x0; x < std::min(kTexture, x0 + w); ++x) face[static_cast<std::size_t>(y) * kTexture + x] = value;
      }
      auto blurred = face;  // 계단이 지지 않게 한 번 흐린다
      for (int y = 1; y < kTexture - 1; ++y)
        for (int x = 1; x < kTexture - 1; ++x) {
          float sum = 0.0F;
          for (int v = -1; v <= 1; ++v)
            for (int u = -1; u <= 1; ++u) sum += face[static_cast<std::size_t>(y + v) * kTexture + x + u];
          blurred[static_cast<std::size_t>(y) * kTexture + x] = sum / 9.0F;
        }
      face = std::move(blurred);
    }
  }
  void blank(int face) { std::fill(faces_[face].begin(), faces_[face].end(), 120.0F); }

  // world_from_camera (광학 좌표). noise: 밝기 σ
  std::vector<std::uint8_t> render(const Pose& camera, int width, int height, double focal, double noise, std::mt19937& random) const {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(width) * height);
    std::normal_distribution<float> normal(0.0F, static_cast<float>(noise));
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        const V3 d = camera.r * V3{(x - 0.5 * width) / focal, (y - 0.5 * height) / focal, 1.0};
        double best = 1e9;
        int face = 0;
        for (int k = 0; k < 3; ++k) {
          if (std::abs(d[k]) < 1e-12) continue;
          const double s = ((d[k] > 0.0 ? high_[k] : low_[k]) - camera.p[k]) / d[k];
          if (s < best) best = s, face = 2 * k + (d[k] > 0.0);
        }
        const V3 at = camera.p + best * d - low_;
        const double u = (face / 2 == 0 ? at[1] : at[0]) / kTexel, v = (face / 2 == 2 ? at[1] : at[2]) / kTexel;
        const int iu = std::clamp(static_cast<int>(u), 0, kTexture - 2), iv = std::clamp(static_cast<int>(v), 0, kTexture - 2);
        const float fu = static_cast<float>(std::clamp(u - iu, 0.0, 1.0)), fv = static_cast<float>(std::clamp(v - iv, 0.0, 1.0));
        const float* t0 = faces_[face].data() + static_cast<std::size_t>(iv) * kTexture + iu;
        float value = (1 - fv) * ((1 - fu) * t0[0] + fu * t0[1]) + fv * ((1 - fu) * t0[kTexture] + fu * t0[kTexture + 1]);
        if (noise > 0.0) value += normal(random);
        out[static_cast<std::size_t>(y) * width + x] = static_cast<std::uint8_t>(std::clamp(value, 0.0F, 255.0F));
      }
    return out;
  }

 private:
  V3 low_, high_;
  std::array<std::vector<float>, 6> faces_;
};

}  // namespace visual_test
