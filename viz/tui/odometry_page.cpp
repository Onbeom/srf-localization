#include "tui/odometry_page.hpp"

#include <cstdio>
#include <numbers>

#include "core/odometry_model.hpp"
#include "srf_viz/core/map/map_scene.hpp"
#include "srf_viz/tui/menus/toggle_item.hpp"

namespace srf_localization::viz {

namespace core = srf_viz::core;
namespace tui = srf_viz::tui;

OdometryPage::OdometryPage(OdometryModel& model, core::MapScene& map) : Menu("주행 기록", Place::Main), model_(model) {
  for (const auto& [key, id] : {std::pair{"1", "odom"}, std::pair{"2", "odometry_filtered"}}) {
    core::Layer* layer = map.layer(id);
    if (layer == nullptr) continue;
    add<tui::ToggleItem>(key, "지도에 " + layer->title(), [layer] { return layer->visible(); }, [layer](bool on) { layer->set_visible(on); });
  }
}

tui::Lines OdometryPage::center_lines() {
  tui::Lines lines;
  const auto wheel = model_.wheel();
  const auto filtered = model_.filtered();
  lines.push_back(wheel ? tui::Line{"바퀴 (odom)      " + wheel->text(), core::Tone::Accent} : tui::Line{"바퀴 (odom): 없음", core::Tone::Dim});
  lines.push_back(filtered ? tui::Line{"EKF (filtered)   " + filtered->text(), core::Tone::Info}
                           : tui::Line{"EKF (odometry/filtered): 없음 — ekf 노드가 없거나 아직 안 왔다", core::Tone::Dim});
  if (const auto gap = model_.gap()) {
    char text[96];
    std::snprintf(text, sizeof(text), "차이 (EKF − 바퀴): %.3f m · %.1f°", gap->distance, gap->yaw * 180.0 / std::numbers::pi);
    lines.push_back({""});
    lines.push_back({text, gap->distance > 0.5 ? core::Tone::Warn : core::Tone::Normal});
  }
  return lines;
}

}  // namespace srf_localization::viz
