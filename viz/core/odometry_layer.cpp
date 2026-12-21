#include "core/odometry_layer.hpp"

#include <cmath>
#include <utility>

#include "core/odometry_reading.hpp"

namespace srf_localization::viz {

namespace core = srf_viz::core;

OdometryLayer::OdometryLayer(std::string id, std::string title, core::TopicSlot<srf_engine::msgs::Odometry>& slot,
                             const core::Frames& frames, core::Color color, bool visible)
    : Layer(std::move(id), std::move(title), visible), slot_(slot), frames_(frames), color_(color) {}

void OdometryLayer::draw(core::MapPainter& painter) const {
  const auto message = slot_.latest();
  if (!message) return;
  const OdometryReading reading(*message);
  const auto origin = frames_.pose(reading.frame().empty() ? frames_.fixed_frame() : reading.frame());
  if (!origin) return;  // 그 좌표계를 고정 좌표계로 옮길 수 없다 (TF 없음)
  const core::Pose2 p = reading.pose();
  const double c = std::cos(origin->yaw), s = std::sin(origin->yaw);
  painter.arrow({origin->x + c * p.x - s * p.y, origin->y + s * p.x + c * p.y, origin->yaw + p.yaw}, 10.0, color_);
}

}  // namespace srf_localization::viz
