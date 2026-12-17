# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). No version has been released yet.

## [Unreleased]

### Added

- 3D for robots with altitude (drones), opt-in — ground robots behave exactly as before by default (a test pins the 2D output bits):
  `ekf` parameter `two_d_mode` (default `true`, read-only); with `false` the state gains `z`, `vy`, `vz` (robot_localization config indices 2, 7, 8), fused from odom and published in `odometry/filtered` (`position.z`, `linear.y`, `linear.z`, their covariance) and the `odom → base` TF translation `z`. No roll / pitch.
  Web `odometry` display draws the 3D arrows at the odometry height.
