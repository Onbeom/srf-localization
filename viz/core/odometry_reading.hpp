#pragma once
// 주행 기록 한 개 (값): 좌표계 · 위치 · 방향 · 속도. odom · odometry/filtered 메시지에서 만든다.
#include <string>

#include "srf_engine/msgs.hpp"
#include "srf_viz/core/map/geometry.hpp"

namespace srf_localization::viz {

class OdometryReading {
 public:
  explicit OdometryReading(const srf_engine::msgs::Odometry& odom);

  [[nodiscard]] const std::string& frame() const { return frame_; }
  [[nodiscard]] srf_viz::core::Pose2 pose() const { return pose_; }
  [[nodiscard]] double linear() const { return linear_; }
  [[nodiscard]] double angular() const { return angular_; }
  // "[odom] x 1.00  y 2.00  yaw 90.0°  v 0.10 m/s  w 0.00 rad/s"
  [[nodiscard]] std::string text() const;

 private:
  std::string frame_;
  srf_viz::core::Pose2 pose_;
  double linear_ = 0.0;
  double angular_ = 0.0;
};

}  // namespace srf_localization::viz
