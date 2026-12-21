#pragma once
// 주행 기록 화살표 (지도 겹침): odom 메시지의 자세를 고정 좌표계로 옮겨 화살표로. 바퀴 · EKF 를 색으로 나눈다.
#include <string>

#include "srf_engine/msgs.hpp"
#include "srf_viz/core/frames.hpp"
#include "srf_viz/core/map/layer.hpp"
#include "srf_viz/core/topic_slot.hpp"

namespace srf_localization::viz {

class OdometryLayer final : public srf_viz::core::Layer {
 public:
  OdometryLayer(std::string id, std::string title, srf_viz::core::TopicSlot<srf_engine::msgs::Odometry>& slot,
                const srf_viz::core::Frames& frames, srf_viz::core::Color color, bool visible = false);
  void draw(srf_viz::core::MapPainter& painter) const override;

 private:
  srf_viz::core::TopicSlot<srf_engine::msgs::Odometry>& slot_;
  const srf_viz::core::Frames& frames_;
  srf_viz::core::Color color_;
};

}  // namespace srf_localization::viz
