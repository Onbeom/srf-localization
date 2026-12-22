#pragma once

// visual_odometry 의 뒷단: keyframe 몇 장과 지금 장의 자세 · 점의 깊이를 한꺼번에 푸는 sliding window 묶음 최적화 (VINS-Mono · OKVIS 꼴).
// RGB 만이면 자세 6 자유도, IMU 가 있으면 속도 · bias 까지 15 자유도 — 같은 코드에 IMU 항만 더한다.
// 점은 처음 본 keyframe (anchor) 의 시선과 역깊이 하나다. 창에서 나가는 장은 버리지 않고 남은 장들에 대한 이차식 (prior) 으로 접는다.
#include <deque>
#include <map>
#include <vector>

#include "visual_imu.hpp"
#include "visual_math.hpp"

namespace srf_localization::visual {

struct State {
  Pose pose;  // world_from_body
  V3 v{}, bg{}, ba{};
};

struct WindowFrame {
  int id = 0;
  double time = 0.0;
  State state;
  Preintegration imu;  // 앞 장에서 이 장까지 (IMU 를 쓸 때)
};

struct Landmark {
  int anchor = 0;  // 장 id
  V2 bearing{};    // anchor 카메라의 x/z · y/z
  double rho = 0.0;  // 역깊이
  struct Seen {
    int frame;
    V2 at;  // x/z · y/z
  };
  std::vector<Seen> seen;  // anchor 다음부터, 장 차례
  double information = 0.0;  // 마지막 풀이에서 역깊이의 정보 (재투영만, prior 뺀 것)
  bool known = false;        // 역깊이가 재투영으로 정해졌다 (prior 가 아니라)
  bool sure = false;         // 재투영 정보가 넉넉해 짐작 (prior) 을 뗀다
  double held = 0.0;         // 0 이 아니면 따로 아는 역깊이 (다시 찾은 지도의 점): 이 값 쪽으로 붙든다
  double guess = 0.0;        // 아직 모를 때의 짐작. 0 이면 장면 평균
  bool floor = false;        // 바닥 (world 의 z = floor_z) 위의 점
};

struct WindowOptions {
  double focal = 500.0;        // px: 재투영 오차를 픽셀로
  double pixel_noise = 1.0;    // px, σ
  double robust = 2.0;         // σ 의 배수, Cauchy
  ImuNoise imu;
  double gravity = 9.80665;
};

class Window {
 public:
  WindowOptions options;
  Pose body_from_camera;
  bool inertial = false;  // IMU 항을 넣는다 (크기를 안 뒤)
  double floor_z = 0.0;   // Landmark::floor 인 점들이 있는 높이 (m)
  double height = 0.0;    // 바닥에서 카메라까지 (m), 0 = 모른다. 장마다 이만큼이라고 느슨하게 (±10 cm) 본다 — 평면만으로는 크기와 높이가 같이 줄 수 있다. 몸 = 카메라일 때 (RGB)
  double mean_rho = 1.0;  // 아직 시차가 없는 점의 역깊이 짐작 (장면 평균)

  std::deque<WindowFrame> frames;
  std::map<int, Landmark> landmarks;

  // 돌려주는 것: 마지막 비용
  double optimize(int iterations);
  // 가장 오래된 장을 prior 로 접고 지운다. 그 장이 anchor 인 점은: 가장 새 장에도 보이면 다음 장으로 옮기고 (그 장의 관측만 버린다), 아니면 같이 접는다
  void marginalize_front();
  void clear();
  // 게이지: 첫 장의 자세 (RGB 는 6 자유도, IMU 는 위치 · yaw), RGB 는 둘째 장까지의 거리도
  void anchor_gauge();
  // IMU 를 켤 때: 첫 장의 속도 · bias prior (정보 행렬 9x9, 차례 v · bg · ba)
  void anchor_inertial(const std::array<double, 81>& information);

  // 자세들을 origin 둘레로 scale 배 한 뒤 prior 도 같은 단위로
  void rescale_prior(double scale, const V3& origin);

  [[nodiscard]] int frame_index(int id) const;
  [[nodiscard]] Pose camera(const WindowFrame& f) const { return f.state.pose * body_from_camera; }
  [[nodiscard]] double depth_in(const Landmark& l, const WindowFrame& f) const;
  [[nodiscard]] V3 world(const Landmark& l) const;
  // 재투영 오차 (px). 카메라 뒤면 큰 값
  [[nodiscard]] double error(const Landmark& l, const Landmark::Seen& s) const;

  // 시험용: 지금 상태의 비용 (robust 뒤) 과 정규방정식 (H 는 장 블록만, 점은 rho 를 고정) — 야코비안을 수치 미분과 견준다
  [[nodiscard]] double cost() const;
  void normal_equations(std::vector<double>& h, std::vector<double>& g) const;
  [[nodiscard]] int block() const { return inertial ? 15 : 6; }

 private:
  struct Prior {
    std::vector<int> frames;         // 장 id, 차례대로
    std::vector<State> linearized;
    std::vector<double> h, b;        // 비용 = ½ dxᵀ H dx − bᵀ dx
  };
  struct System {
    int n = 0;
    std::vector<double> h, g;  // g = −기울기
  };
  struct Reduced {  // 점 하나를 지우고 되살리는 값
    double hll = 0.0, gl = 0.0;
    std::vector<std::pair<int, std::array<double, 6>>> w;  // 장 차례 · 블록
  };
  double visual(const Landmark& l, System* system, Reduced* reduced) const;
  double inertial_factor(int j, System* system) const;
  double prior_factor(System* system) const;
  double height_factor(int j, System* system) const;
  void retract(const std::vector<double>& delta);
  [[nodiscard]] double total_cost() const;

  Prior prior_;
};

}  // namespace srf_localization::visual
