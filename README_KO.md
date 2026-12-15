[English](README.md) · 한국어

# srf-localization — 로봇이 어디에 있는가: 바퀴 odometry와 EKF

> **요약**: **diff_drive_odometry**는 `joint_states`의 바퀴 각도를 적분해 `odom` frame 기준 로봇 pose를 구하고 `odom`(과 `odom → base_footprint` TF)을 publish합니다. **ekf**는 바퀴 odometry와 IMU를 확장 칼만 필터(EKF)로 융합해 `odometry/filtered`(와 TF)를 publish합니다. ROS 2의 diff_drive odometry, robot_localization의 ekf_node와 같은 역할입니다. 지도 기반 보정(`map → odom`)은 [srf-cartographer](https://github.com/dooboostore-robotics/srf-cartographer)가 맡습니다.

[srf 패밀리](https://github.com/dooboostore-robotics/srf#the-srf-family)의 일부입니다: 정적 라이브러리 하나 `srf_localization`(CMake target `srf_localization::srf_localization`)이며 [srf-engine](https://github.com/dooboostore-robotics/srf-engine)과 [srf-tf](https://github.com/dooboostore-robotics/srf-tf) 위에 만들어졌습니다. srf-engine에서 분리되어 나왔습니다(이전에는 `srf_engine::nodes::DiffDriveOdometry` / `Ekf`). node 이름, parameter, topic, TF는 바뀌지 않았습니다.

| 헤더 | 내용 |
|---|---|
| `srf_localization/nodes/diff_drive_odometry.hpp` | `DiffDriveOdometry`, `ODOM_TOPIC_NAME` — [문서](docs/diff_drive_odometry.md) |
| `srf_localization/nodes/ekf.hpp` | `Ekf`, `FILTERED_TOPIC_NAME` — [문서](docs/ekf.md) |

```cpp
auto odometry = std::make_unique<srf_localization::DiffDriveOdometry>(context, "diff_drive_odometry",
    std::map<std::string, srf_engine::ParamValue>{{"wheel_radius", 0.033}, {"wheel_separation", 0.16}, {"publish_tf", false}});
auto ekf = std::make_unique<srf_localization::Ekf>(context);  // odom + imu → odometry/filtered, odom → base_footprint
```

## 빌드

srf-engine과 srf-tf를 이 저장소 옆에 두세요(또는 `-DSRF_ENGINE_DIR=` / `-DSRF_TF_DIR=`를 넘기세요. 없으면 GitHub에서 한 번 받아옵니다):

```bash
git clone https://github.com/dooboostore-robotics/srf-engine.git
git clone https://github.com/dooboostore-robotics/srf-tf.git
git clone https://github.com/dooboostore-robotics/srf-localization.git && cd srf-localization
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure      # srf_localization_tests
```

내 프로젝트에서는 srf-engine과 srf-tf 다음에 추가합니다:

```cmake
add_subdirectory(../srf-localization srf_localization)
target_link_libraries(my_robot PRIVATE srf_localization::srf_localization)
```

## 라이선스

MIT — [LICENSE](LICENSE) 참고.
