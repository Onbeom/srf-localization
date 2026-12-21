#include "core/odometry_reading.hpp"

#include <cstdio>
#include <numbers>

#include "srf_engine/math.hpp"

namespace srf_localization::viz {

OdometryReading::OdometryReading(const srf_engine::msgs::Odometry& odom)
    : frame_(odom.header.frame_id),
      pose_{odom.pose.pose.position.x, odom.pose.pose.position.y, srf_engine::math::yaw_of(odom.pose.pose.orientation)},
      linear_(odom.twist.twist.linear.x),
      angular_(odom.twist.twist.angular.z) {}

std::string OdometryReading::text() const {
  char out[160];
  std::snprintf(out, sizeof(out), "[%s] x %.2f  y %.2f  yaw %.1f°  v %.2f m/s  w %.2f rad/s", frame_.c_str(), pose_.x, pose_.y,
                pose_.yaw * 180.0 / std::numbers::pi, linear_, angular_);
  return out;
}

}  // namespace srf_localization::viz
