#pragma once

// visual_odometry 의 앞단: 모서리 (Shi–Tomasi) 를 뽑고, keyframe 의 무늬를 틀로 지금 장에서 찾는다 (KLT).
// 틀이 앞 장이 아니라 keyframe 이라 장마다의 작은 오차가 쌓이지 않는다. 틀은 크기 · 기울기까지 (affine) 맞춘다: 비스듬한 바닥 · 벽은 이동만으로는 놓친다.
#include <array>
#include <cstdint>
#include <vector>

#include "visual_math.hpp"

namespace srf_localization::visual {

struct Gray {  // 한 단. 값 0 – 255
  int width = 0, height = 0;
  std::vector<float> data;
  [[nodiscard]] float at(int x, int y) const { return data[static_cast<std::size_t>(y) * width + x]; }
};

struct Pyramid {
  static constexpr int kLevels = 4;
  std::array<Gray, kLevels> level;
};
Pyramid make_pyramid(const std::uint8_t* gray, int width, int height, int stride);

using Affine = std::array<double, 4>;  // 지금 장 = A · 틀 (2x2, 행 우선)
inline constexpr Affine kNoAffine{1, 0, 0, 1};

// keyframe 의 한 점의 무늬 (단마다의 조각과 기울기). 한 번 만들어 장마다 쓴다
class Patch {
 public:
  static constexpr int kRadius = 6, kSize = 2 * kRadius + 1, kCount = kSize * kSize;
  Patch(const Pyramid& key, const V2& at);
  // at · affine: 들어올 때 첫 추정, 나갈 때 답. 못 찾으면 false
  bool find(const Pyramid& frame, V2& at, Affine& affine) const;

 private:
  struct Level {
    std::array<float, kCount> value, dx, dy;  // 평균을 뺀 밝기 · 기울기
    double deviation = 0.0;
    std::array<double, 3> inverse{};  // 이동 2 자유도 헤시안의 역 (xx xy yy)
    bool usable = false;
  };
  std::array<Level, Pyramid::kLevels> levels_;
  std::array<double, 36> affine_{};  // 1 단에서 6 자유도 헤시안의 Cholesky
  bool affine_usable_ = false;
};

// 작은 그림 (맨 윗단) 두 장이 가장 잘 겹치는 카메라 회전 (PTAM, Klein & Murray 2008 의 small blurry image): 빨리 도는 동안 점을 찾을 자리를 짐작한다. now ≈ R · last
struct Lens {
  double fx, fy, cx, cy;  // 원본 px
};
M3 rotation_of_images(const Pyramid& last, const Pyramid& now, const Lens& lens, const M3& guess);

struct Corner {
  V2 at;
  float score;
};
// 이미 있는 점 (taken) 에서 distance 밖의 새 모서리를 센 차례로 count 개까지
std::vector<Corner> find_corners(const Gray& image, const std::vector<V2>& taken, std::size_t count, double distance);

using Descriptor = std::array<std::uint64_t, 4>;  // BRIEF 256 비트. 카메라를 옆으로 눕히지 않는다고 본다 (돌림에 안 맞춘다)
Descriptor describe(const Pyramid& image, const V2& at);
int difference(const Descriptor& a, const Descriptor& b);

}  // namespace srf_localization::visual
