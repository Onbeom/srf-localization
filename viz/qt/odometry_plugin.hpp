#pragma once

#include <QObject>

#include "srf_viz/qt/viz_plugin.hpp"

class QDockWidget;
class QLabel;
class QTimer;

namespace srf_localization::viz {

// 주행 기록 플러그인: odom (바퀴) · odometry/filtered (EKF) 의 위치 · 방향 · 속도 숫자와 둘의 차이.
// 지도 · 3D 위의 화살표와 지나온 길은 srf-viz 코어가 이미 그린다 (Layers 의 Wheel odom · EKF filtered).
class OdometryPlugin final : public QObject, public srf_viz::qt::VizPlugin {
  Q_OBJECT

 public:
  OdometryPlugin();
  ~OdometryPlugin() override;

  void initialize(srf_viz::qt::VizHost& host) override;
  void shutdown() override;

 private:
  void refresh();

  srf_viz::qt::VizHost* host_ = nullptr;
  QDockWidget* dock_ = nullptr;
  QTimer* timer_ = nullptr;
  QLabel* text_ = nullptr;
};

}  // namespace srf_localization::viz
