#pragma once
// 주행 기록 탭 (Menu): 오른쪽 = 지도에 화살표 보이기 켜고 끄기 · 가운데 큰 보기 = 바퀴 · EKF 숫자와 차이.
#include "srf_viz/tui/menus/menu.hpp"

namespace srf_viz::core {
class MapScene;
}

namespace srf_localization::viz {

class OdometryModel;

class OdometryPage final : public srf_viz::tui::Menu {
 public:
  OdometryPage(OdometryModel& model, srf_viz::core::MapScene& map);
  [[nodiscard]] srf_viz::tui::Lines center_lines() override;

 private:
  OdometryModel& model_;
};

}  // namespace srf_localization::viz
