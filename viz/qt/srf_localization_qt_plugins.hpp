#pragma once

#include <memory>
#include <string>
#include <vector>

#include "odometry_plugin.hpp"
#include "srf_viz/qt/viz_plugin.hpp"

namespace srf_localization::viz {

// Adds the Qt viewer panels named in ids — like srf_viz::qt::register_qt_plugins:
//   "odometry" — odom (wheels) and odometry/filtered (EKF) pose, velocity and their gap
inline void register_qt_plugins(srf_viz::qt::VizPluginRegistry& registry, const std::vector<std::string>& ids) {
  for (const auto& id : ids) {
    if (id == "odometry") registry.add(id, [] { return std::make_unique<OdometryPlugin>(); });
  }
}

}  // namespace srf_localization::viz
