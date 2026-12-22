#pragma once
// 주행 기록 탭 (Menu): 오른쪽 = 지도에 화살표 보이기 켜고 끄기 · 가운데 큰 보기 = 바퀴 · EKF 숫자와 차이, 속도 · 회전의 물결.
#include "srf_viz/core/trail.hpp"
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
  void tick() override;  // 속도 · 회전을 1 초마다 기록

 private:
  OdometryModel& model_;
  srf_viz::core::Trail linear_, angular_;  // 크기 (방향은 글의 부호)
};

}  // namespace srf_localization::viz
