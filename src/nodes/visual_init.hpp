#pragma once

// visual_odometry 의 시작: 두 장에서 움직임 (크기 빼고) 을 찾고, 그 뒤 IMU 로 크기 · 중력 · 속도 · bias 를 찾는다. 점의 자리를 알 때 카메라 자세 하나를 푸는 것도 여기 있다.
#include <optional>
#include <string>
#include <vector>

#include "visual_imu.hpp"
#include "visual_math.hpp"

namespace srf_localization::visual {

struct Match {  // 같은 점을 본 두 시선 (x/z, y/z, 1)
  V3 first, second;
};
// second ≈ R · first 인 회전 (이동을 모른 채, 튀는 짝에 강하게)
M3 rotation_between(const std::vector<Match>& matches, const M3& guess, double focal);
// 회전을 뺀 시차의 가운데값 (px)
double parallax(const std::vector<Match>& matches, const M3& second_from_first, double focal);

struct Motion {
  Pose second_from_first;  // 이동의 길이는 1
  double cost = 0.0;       // 짝마다 평균 (robust, px²)
  int inliers = 0;         // 2 px 안이고 두 카메라의 앞에 있는 짝
};
// 두 장을 두 꼴로 풀어 가린다 (ORB-SLAM 처럼). 방: essential 의 5 자유도 (회전 + 이동 방향) 를 여러 이동 방향에서 시작한 robust Gauss–Newton 으로.
// 평면 하나: 그 풀이는 골이 평평해 틀리므로 homography 를 풀어 움직임 둘로 가른다. 싼 차례로 서로 다른 답들 — 평면의 두 답은 셋째 장으로 가른다 (부르는 쪽)
std::vector<Motion> motions_between(const std::vector<Match>& matches, const M3& rotation_guess, double focal, bool rotation_known);
// first 카메라에서 본 역깊이 (이동 길이 1 단위). 앞이 아니면 0 이하
double inverse_depth(const Match& match, const Pose& second_from_first);

struct PointSeen {  // 처음 본 카메라 (from) 의 시선 하나와 역깊이
  V3 ray;        // world 에서의 방향 (처음 본 카메라의 앞이 1)
  V3 from;       // 처음 본 카메라의 자리 (world)
  double rho;    // 역깊이: 0 이면 끝없이 먼 점
  V2 at;         // 지금 본 x/z · y/z
  double sigma = 0.0;  // rho 의 σ: 깊이를 모르는 점은 깊이를 따라 미끄러지는 쪽의 오차를 그만큼 봐준다
};
struct PosePrior {
  double position = 0.0, rotation = 0.0;  // σ (0 = 없음). 들어온 자세 쪽으로
};
// 점들로 카메라 자세 하나를 robust 하게 푼다. 3 px 안의 수를 준다. errors: 점마다 (px, 깊이의 불확실을 뺀 것)
int solve_pose(const std::vector<PointSeen>& points, Pose& camera_from_world, double focal, const PosePrior& prior, std::vector<double>* errors = nullptr);

struct InertialKey {  // 크기를 모르는 영상 자세
  M3 r;               // world_from_imu
  V3 camera;          // 카메라 자리 (모르는 단위)
  Preintegration imu; // 앞 것에서 여기까지
};
struct InertialAlignment {
  double scale = 0.0;        // m / 단위
  double scale_sigma = 1.0;  // 크기의 상대 σ (log)
  V3 gravity{};              // 영상 좌표에서 (m/s²)
  V3 bg{}, ba{};
  std::vector<V3> v;         // 장마다 (m/s, 영상 좌표)
  std::array<double, 81> information{};  // from 번째 장의 [v bg ba] (나머지를 지운 것)
  double fit = 0.0;          // 자유도당 χ² (1 쯤이면 잡음 모델과 맞다)
};
// ORB-SLAM3 의 inertial-only 최적화 (Campos et al. 2021): 영상 자세를 믿고 크기 · 중력 방향 · 속도 · bias 를 푼다
std::optional<InertialAlignment> align_inertial(std::vector<InertialKey> keys, const V3& camera_in_imu, const ImuNoise& noise, double gravity, std::size_t from);

}  // namespace srf_localization::visual
