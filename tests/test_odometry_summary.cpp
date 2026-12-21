#include <cmath>

#include "odometry_summary.hpp"
#include "srf_engine/math.hpp"
#include "test_framework.hpp"

SRF_TEST(odom_text_shows_pose_and_velocity) {
  srf_engine::msgs::Odometry odom;
  odom.header.frame_id = "odom";
  odom.pose.pose.position.x = 1.5;
  odom.pose.pose.orientation = srf_engine::math::from_yaw(M_PI / 2);
  odom.twist.twist.linear.x = 0.2;
  const auto text = srf_localization::viz::odom_text(odom);
  CHECK(text.find("[odom]") != std::string::npos);
  CHECK(text.find("x 1.50") != std::string::npos);
  CHECK(text.find("yaw 90.0") != std::string::npos);
  CHECK(text.find("v 0.20") != std::string::npos);
}

SRF_TEST(gap_text_wraps_yaw_and_needs_same_frame) {
  srf_engine::msgs::Odometry a, b;
  a.header.frame_id = b.header.frame_id = "odom";
  a.pose.pose.orientation = srf_engine::math::from_yaw(M_PI - 0.1);
  b.pose.pose.orientation = srf_engine::math::from_yaw(-M_PI + 0.1);  // 실제 차이 0.2 rad (11.5°), 뺄셈만 하면 −354°
  b.pose.pose.position.x = 0.3;
  b.pose.pose.position.y = 0.4;
  const auto text = srf_localization::viz::gap_text(a, b);
  CHECK(text.find("0.500 m") != std::string::npos);
  CHECK(text.find("11.5°") != std::string::npos);
  b.header.frame_id = "map";
  CHECK(srf_localization::viz::gap_text(a, b).empty());
}
