#include "srf_localization/nodes/visual_odometry_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <utility>

#include <jpeglib.h>  // size_t · FILE 뒤에

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/math.hpp"
#include "srf_engine/qos.hpp"
#include "srf_localization/nodes/diff_drive_odometry_node.hpp"
#include "visual_math.hpp"

namespace srf_localization {

using namespace srf_engine;

namespace {

constexpr double kVariance = 1e-3;
constexpr double kBackwards = 0.5;  // s: 이보다 뒤로 간 시각은 늦게 온 것이 아니라 다시 시작한 것이다
constexpr std::size_t kWaitForImu = 15;  // 장: 이만큼 밀리도록 IMU 가 안 오면 IMU 없이 푼다

msgs::rcl_interfaces::ParameterDescriptor read_only() {
  msgs::rcl_interfaces::ParameterDescriptor descriptor;
  descriptor.read_only = true;
  return descriptor;
}
bool positive(double value) { return value > 0.0; }

struct JpegError {
  jpeg_error_mgr base;
  std::jmp_buf jump;
};
void jpeg_fail(j_common_ptr info) { std::longjmp(reinterpret_cast<JpegError*>(info->err)->jump, 1); }

// 밝기만 (JPEG 는 색을 풀지 않고 Y 만 꺼낸다). 못 읽으면 빈 것
std::vector<std::uint8_t> gray_of(const msgs::Image& image, int& width, int& height) {
  std::vector<std::uint8_t> gray;
  if (image.encoding == "jpeg") {
    jpeg_decompress_struct jpeg{};
    JpegError error{};
    jpeg.err = jpeg_std_error(&error.base);
    error.base.error_exit = jpeg_fail;
    if (setjmp(error.jump) != 0) {
      jpeg_destroy_decompress(&jpeg);
      return {};
    }
    jpeg_create_decompress(&jpeg);
    jpeg_mem_src(&jpeg, image.data.data(), static_cast<unsigned long>(image.data.size()));
    jpeg_read_header(&jpeg, TRUE);
    jpeg.out_color_space = JCS_GRAYSCALE;
    jpeg_start_decompress(&jpeg);
    width = static_cast<int>(jpeg.output_width), height = static_cast<int>(jpeg.output_height);
    gray.resize(static_cast<std::size_t>(width) * height);
    while (jpeg.output_scanline < jpeg.output_height) {
      JSAMPROW row = gray.data() + static_cast<std::size_t>(jpeg.output_scanline) * width;
      jpeg_read_scanlines(&jpeg, &row, 1);
    }
    jpeg_finish_decompress(&jpeg);
    const bool damaged = error.base.num_warnings > 0;  // 잘린 JPEG 는 나머지를 회색으로 채우고 경고만 낸다
    jpeg_destroy_decompress(&jpeg);
    return damaged ? std::vector<std::uint8_t>{} : gray;
  }
  if (image.encoding != "rgb8" && image.encoding != "bgr8") return {};
  width = static_cast<int>(image.width), height = static_cast<int>(image.height);
  const std::size_t step = image.step > 0 ? image.step : static_cast<std::size_t>(width) * 3;
  if (width <= 0 || height <= 0 || step < static_cast<std::size_t>(width) * 3 || image.data.size() < step * static_cast<std::size_t>(height)) return {};
  gray.resize(static_cast<std::size_t>(width) * height);
  const bool bgr = image.encoding == "bgr8";
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      const std::uint8_t* p = image.data.data() + static_cast<std::size_t>(y) * step + static_cast<std::size_t>(x) * 3;
      gray[static_cast<std::size_t>(y) * width + x] = static_cast<std::uint8_t>((77 * p[bgr ? 2 : 0] + 150 * p[1] + 29 * p[bgr ? 0 : 2]) >> 8);
    }
  return gray;
}

std::string text(double value, int digits) {
  char out[32];
  std::snprintf(out, sizeof(out), "%.*f", digits, value);
  return out;
}

}  // namespace

VisualOdometryNode::VisualOdometryNode(Context& context, std::string name, std::map<std::string, ParamValue> parameters)
    : Node(context, std::move(name), std::move(parameters)),
      image_topic_(declare_parameter<std::string>("image_topic", "camera/color/image_raw", read_only(), [](const std::string& value) { return !value.empty(); })),
      camera_info_topic_(declare_parameter<std::string>("camera_info_topic", "camera/color/camera_info", read_only(), [](const std::string& value) { return !value.empty(); })),
      imu_topic_(declare_parameter<std::string>("imu_topic", "imu/data", read_only())),
      points_topic_(declare_parameter<std::string>("points_topic", POINTS_TOPIC_NAME, read_only(), [](const std::string& value) { return !value.empty(); })),
      odom_frame_(declare_parameter<std::string>("odom_frame", "odom")),
      base_frame_(declare_parameter<std::string>("base_frame", "base_link", read_only())),
      enable_imu_fusion_(declare_parameter<bool>("enable_imu_fusion", false, read_only())),
      imu_gravity_removed_(declare_parameter<bool>("imu_gravity_removed", false, read_only())),
      publish_tf_(declare_parameter<bool>("publish_tf", true)),
      imu_time_offset_(declare_parameter<double>("imu_time_offset", 0.0, read_only())),
      points_period_(declare_parameter<double>("points_period", 1.0, positive)),
      listener_(buffer_, *this),
      broadcaster_(*this) {
  VisualOdometry::Options options;
  options.imu_fusion = enable_imu_fusion_.value();
  options.gyro_noise_density = declare_parameter<double>("gyro_noise_density", options.gyro_noise_density, read_only(), positive);
  options.gyro_random_walk = declare_parameter<double>("gyro_random_walk", options.gyro_random_walk, read_only(), positive);
  options.accel_noise_density = declare_parameter<double>("accel_noise_density", options.accel_noise_density, read_only(), positive);
  options.accel_random_walk = declare_parameter<double>("accel_random_walk", options.accel_random_walk, read_only(), positive);
  options.camera_height = declare_parameter<double>("camera_height", 0.0, read_only(), [](double value) { return value >= 0.0; });
  if (options.imu_fusion && options.camera_height > 0.0) logger().warn("camera_height 는 enable_imu_fusion 과 같이 쓰지 않는다 (크기는 IMU 가 정한다): 무시한다");
  options.max_features = static_cast<int>(declare_parameter<std::int64_t>("max_features", options.max_features, read_only(), [](std::int64_t value) { return value >= 50 && value <= 2000; }));
  options.window = static_cast<int>(declare_parameter<std::int64_t>("window", options.window, read_only(), [](std::int64_t value) { return value >= 4 && value <= 40; }));
  options.keyframe_parallax = declare_parameter<double>("keyframe_parallax", options.keyframe_parallax, read_only(), positive);
  odometry_ = std::make_unique<VisualOdometry>(options);
  expects_meters_ = options.imu_fusion || options.camera_height > 0.0;

  switch_topic(ODOM_TOPIC_NAME, {.parameter = "enable_odom", .warning = "위치를 받는 노드가 멎는다"});
  switch_topic(points_topic_.value(), {.parameter = "enable_points"});
  const double period = declare_parameter<double>("diagnostics_period", 1.0, positive, [this](const double& value) {
    diagnostics_timer_.cancel();
    diagnostics_timer_ = create_timer(value, [this] { publish_diagnostics(); });
  });
  diagnostics_timer_ = create_timer(period, [this] { publish_diagnostics(); });

  camera_info_subscription_ = subscribe<msgs::CameraInfo>(camera_info_topic_.value(), [this](const msgs::CameraInfo& info) { on_camera_info(info); }, QOS_SENSOR_DATA);
  if (enable_imu_fusion_.value()) imu_subscription_ = subscribe<msgs::Imu>(imu_topic_.value(), [this](const msgs::Imu& imu) { on_imu(imu); }, QOS_SENSOR_DATA);
  image_subscription_ = subscribe<msgs::Image>(image_topic_.value(), [this](const msgs::Image& image) { on_image(image); }, QOS_SENSOR_DATA);
  logger().info("visual odometry: %s", options.imu_fusion ? "영상 + IMU — 크기를 찾은 뒤 미터로 낸다" : expects_meters_ ? "영상 + 카메라 높이 — 바닥을 찾은 뒤 미터로 낸다" : "영상만 — 크기를 모른다 (odom 의 길이는 미터가 아니다)");
}

VisualOdometryNode::~VisualOdometryNode() {
  shutdown();  // 콜백이 아래에서 지우는 멤버를 더 만지지 못하게
}

bool VisualOdometryNode::wanted() const { return publish_tf_.value() || publishes(ODOM_TOPIC_NAME) || publishes(points_topic_.value()); }

void VisualOdometryNode::on_camera_info(const msgs::CameraInfo& info) {
  if (info.k[0] <= 0.0 || info.k[4] <= 0.0 || info.width == 0 || info.height == 0) {
    camera_problem_ = "camera_info 에 보정값이 없다 (k 가 0)";
    camera_ready_ = false;
    return;
  }
  VisualOdometry::Camera camera{static_cast<int>(info.width), static_cast<int>(info.height), info.k[0], info.k[4], info.k[2], info.k[5], {}};
  if (std::any_of(info.d.begin(), info.d.end(), [](double value) { return value != 0.0; })) {
    if (info.distortion_model != "plumb_bob" || info.d.size() > 5) {
      camera_problem_ = "왜곡 모델 '" + info.distortion_model + "' 은 풀 수 없다 (plumb_bob 만)";
      camera_ready_ = false;
      return;
    }
    std::copy(info.d.begin(), info.d.end(), camera.distortion.begin());
  }
  const bool same = camera_ready_ && camera.width == camera_.width && camera.height == camera_.height && camera.fx == camera_.fx && camera.fy == camera_.fy && camera.cx == camera_.cx &&
                    camera.cy == camera_.cy && camera.distortion == camera_.distortion;
  if (same) return;
  if (camera_ready_) {
    logger().warn("카메라의 렌즈 값이 바뀌었다: 처음부터 다시 잰다");
    odometry_->reset();
  }
  camera_ = camera, camera_ready_ = true, camera_problem_.clear();
  odometry_->set_camera(camera);
}

std::optional<VisualOdometry::Pose> VisualOdometryNode::mount(const std::string& frame) {
  VisualOdometry::Pose out;
  if (frame == base_frame_.value()) return out;
  try {
    const auto at = buffer_.lookup_transform(base_frame_.value(), frame).transform;
    const auto& q = at.rotation;
    out.rotation = {1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.z * q.w), 2 * (q.x * q.z + q.y * q.w), 2 * (q.x * q.y + q.z * q.w), 1 - 2 * (q.x * q.x + q.z * q.z),
                    2 * (q.y * q.z - q.x * q.w), 2 * (q.x * q.z - q.y * q.w), 2 * (q.y * q.z + q.x * q.w), 1 - 2 * (q.x * q.x + q.y * q.y)};
    out.translation = {at.translation.x, at.translation.y, at.translation.z};
    return out;
  } catch (const std::exception& error) {
    logger().warn_throttle(5.0, "%s → %s TF 가 없다: 영상을 버린다 — %s", base_frame_.value().c_str(), frame.c_str(), error.what());
    return std::nullopt;
  }
}

// 시각이 뒤로 갔다 (녹화를 다시 튼다 · 시뮬레이터가 다시 시작했다): 처음부터
void VisualOdometryNode::start_over(double from, double to) {
  logger().warn("시각이 뒤로 갔다 (%.3f → %.3f): 처음부터 다시 잰다", from, to);
  odometry_->reset();
  waiting_.clear();
  last_imu_ = last_stamp_ = last_points_ = -1.0;
}

void VisualOdometryNode::on_imu(const msgs::Imu& imu) {
  imu_frame_ = imu.header.frame_id;
  if (!wanted()) return;
  const double stamp = imu.header.stamp - imu_time_offset_.value();
  if (last_imu_ >= 0.0 && stamp < last_imu_ - kBackwards) start_over(last_imu_, stamp);
  last_imu_ = stamp, last_imu_at_ = now();
  auto accel = imu.linear_acceleration;
  if (imu_gravity_removed_.value()) {  // 폰의 앱이 자기 자세로 뺀 중력을 같은 자세로 되돌린다: 자세가 틀렸어도 잰 값 그대로가 된다
    if (imu.orientation_covariance[0] < 0.0) {
      logger().warn_throttle(5.0, "imu_gravity_removed 인데 %s 에 orientation 이 없다: 버린다", imu_topic_.value().c_str());
      return;
    }
    const auto up = math::rotate(math::conjugate(imu.orientation), {0.0, 0.0, 9.80665});
    accel.x += up.x, accel.y += up.y, accel.z += up.z;
  }
  odometry_->add_imu(last_imu_, {imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z}, {accel.x, accel.y, accel.z});
  drain();
}

void VisualOdometryNode::on_image(const msgs::Image& image) {
  if (!wanted()) return;  // 낼 것이 없으면 풀지도 않는다. 다시 켜면 본 곳을 알아보거나 새로 시작한다
  ++images_, last_image_ = now();
  if (!camera_ready_) {
    logger().warn_throttle(5.0, "%s 를 기다린다: 렌즈 값 없이는 잴 수 없다%s%s", camera_info_topic_.value().c_str(), camera_problem_.empty() ? "" : " — ", camera_problem_.c_str());
    return;
  }
  if (!mounted_) {
    const auto camera = mount(image.header.frame_id);
    if (!camera) return;
    VisualOdometry::Pose imu;
    if (enable_imu_fusion_.value()) {
      if (last_imu_ < 0.0) {
        logger().warn_throttle(5.0, "%s 를 기다린다 (enable_imu_fusion)", imu_topic_.value().c_str());
        return;
      }
      const auto at = mount(imu_frame_);
      if (!at) return;
      imu = *at;
    }
    odometry_->set_mount(*camera, imu);
    mounted_ = true;
  }
  if (last_stamp_ >= 0.0 && image.header.stamp < last_stamp_ - kBackwards) start_over(last_stamp_, image.header.stamp);
  last_stamp_ = image.header.stamp;
  Waiting next{image.header.stamp, 0, 0, {}};
  next.gray = gray_of(image, next.width, next.height);
  if (next.gray.empty()) {
    logger().warn_throttle(5.0, "영상을 읽을 수 없다 (encoding '%s': jpeg · rgb8 · bgr8 이 아니거나 깨졌다)", image.encoding.c_str());
    return;
  }
  if (next.width != camera_.width || next.height != camera_.height) {
    logger().warn_throttle(5.0, "영상 (%d×%d) 과 camera_info (%d×%d) 의 크기가 다르다: 버린다", next.width, next.height, camera_.width, camera_.height);
    return;
  }
  waiting_.push_back(std::move(next));
  drain();
}

void VisualOdometryNode::drain() {
  while (!waiting_.empty() && (!enable_imu_fusion_.value() || last_imu_ >= waiting_.front().stamp || waiting_.size() > kWaitForImu)) {
    const Waiting image = std::move(waiting_.front());
    waiting_.pop_front();
    process(image);
  }
}

void VisualOdometryNode::process(const Waiting& image) {
  const auto start = std::chrono::steady_clock::now();
  const bool ok = odometry_->add_image(image.stamp, image.gray.data(), image.width, image.height, image.width);
  last_milliseconds_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  milliseconds_ += last_milliseconds_, ++frames_;
  const auto& stats = odometry_->stats();
  if (odometry_->state() != announced_) {
    announced_ = odometry_->state();
    if (announced_ == VisualOdometry::State::lost) logger().warn("위치를 잃어버렸다 (%d 번째): 본 곳을 찾는다", stats.lost);
    else if (announced_ == VisualOdometry::State::starting) logger().warn("본 곳을 못 찾아 새로 시작한다 (%d 번째): 앞과 크기 · 자리가 이어지지 않는다", stats.restarts);
    else logger().info("추적한다 (점 %d · keyframe %d · 다시 찾음 %d)", stats.tracked, stats.keyframes, stats.relocalized);
  }
  if (odometry_->scale_known() != announced_scale_) {
    announced_scale_ = odometry_->scale_known();
    if (announced_scale_) logger().info("크기를 찾았다 (%s): 이제 미터다", enable_imu_fusion_.value() ? ("σ " + text(100.0 * stats.scale_sigma, 1) + " %").c_str() : "바닥에서");
  }
  const bool metric = odometry_->scale_known();
  if (!ok || (expects_meters_ && !metric)) return;

  const auto& pose = odometry_->pose();
  const auto& r = pose.rotation;
  const visual::V3 w = visual::log_so3(r);
  const double angle = visual::norm(w), half = angle < 1e-9 ? 0.5 : std::sin(0.5 * angle) / angle;
  const msgs::Quaternion rotation{half * w[0], half * w[1], half * w[2], std::cos(0.5 * angle)};
  msgs::Odometry odometry;
  odometry.header.stamp = image.stamp;
  odometry.header.frame_id = odom_frame_.value();
  odometry.child_frame_id = base_frame_.value();
  odometry.pose.pose.position = {pose.translation[0], pose.translation[1], pose.translation[2]};
  odometry.pose.pose.orientation = rotation;
  const auto& v = odometry_->velocity();
  odometry.twist.twist.linear = {v[0], v[1], v[2]}, odometry.twist.twist.angular = {v[3], v[4], v[5]};
  for (int i = 0; i < 6; ++i) odometry.pose.covariance[i * 7] = odometry.twist.covariance[i * 7] = i < 3 && !metric ? kUnknownScaleVariance : kVariance;
  publish(ODOM_TOPIC_NAME, odometry);
  if (publish_tf_.value()) {
    msgs::TransformStamped transform;
    transform.header = odometry.header, transform.child_frame_id = base_frame_.value();
    transform.transform.translation = {pose.translation[0], pose.translation[1], pose.translation[2]};
    transform.transform.rotation = rotation;
    broadcaster_.send_transform(transform);
  }
  if (publishes(points_topic_.value()) && (last_points_ < 0.0 || image.stamp - last_points_ >= points_period_.value() || image.stamp < last_points_)) {
    last_points_ = image.stamp;
    publish_points(image.stamp);
  }
}

void VisualOdometryNode::publish_points(double stamp) {
  const auto points = odometry_->points();
  std::vector<std::array<float, 3>> at;
  std::vector<std::array<std::uint8_t, 3>> color;
  at.reserve(points.size()), color.reserve(points.size());
  for (const auto& p : points) at.push_back(p.at), color.push_back({p.gray, p.gray, p.gray});
  publish(points_topic_.value(), make_cloud(at, color, odom_frame_.value(), stamp), QOS_LATCHED);  // 지도다: 늦게 붙은 화면도 마지막 것을 받는다
}

void VisualOdometryNode::publish_diagnostics() {
  if (!publishes("diagnostics")) return;
  const auto& stats = odometry_->stats();
  const bool fusion = enable_imu_fusion_.value(), metric = odometry_->scale_known(), quiet = last_image_ < 0.0 || now() - last_image_ > 2.0;
  msgs::DiagnosticStatus status;
  status.name = "visual odometry";
  status.hardware_id = name();
  status.level = 1;
  const std::string unknown = fusion ? "크기 모름 — 걸음이 더 있어야 찾는다 (odom 을 아직 내지 않는다)"
                              : expects_meters_ ? "크기 모름 — 바닥을 찾는다 (odom 을 아직 내지 않는다)"
                                                : "크기 모름 — odom 의 길이는 미터가 아니다";
  if (!wanted()) status.level = 0, status.message = "꺼져 있다";
  else if (!camera_problem_.empty()) status.level = 2, status.message = camera_problem_;
  else if (quiet) status.message = "영상이 없다 (" + image_topic_.value() + ")";
  else if (!camera_ready_) status.message = "렌즈 값이 없다 (" + camera_info_topic_.value() + ")";
  else if (fusion && (last_imu_at_ < 0.0 || now() - last_imu_at_ > 1.0)) status.message = "IMU 가 없다 (" + imu_topic_.value() + ") — 크기를 알 수 없다";
  else if (!mounted_) status.message = "카메라 · IMU 가 달린 자리 (tf_static) 를 기다린다";
  else if (stats.gravity_missing) status.level = 2, status.message = "IMU 의 가속도에 중력이 없다: 크기를 찾을 수 없다 (자세를 같이 내는 폰이면 imu_gravity_removed 를 켠다)";
  else if (odometry_->state() == VisualOdometry::State::lost) status.level = 2, status.message = "잃어버렸다 — 본 곳을 찾는다";
  else if (odometry_->state() == VisualOdometry::State::starting) status.message = "시작을 기다린다 — 옆으로 움직여야 한다 · " + unknown;
  else if (!metric) status.message = "추적 · " + unknown;
  else if (stats.imu_missing) status.message = "추적 · IMU 가 끊겼다 — 크기가 밀릴 수 있다";
  else status.level = 0, status.message = "추적 · 미터";
  status.values = {
      {"mode", fusion ? "rgb + imu" : "rgb"},
      {"scale", metric ? "known" : "unknown"},
      {"scale_sigma", fusion && stats.scale_sigma > 0.0 ? text(100.0 * stats.scale_sigma, 1) + " %" : "-"},
      {"tracked", std::to_string(stats.tracked)},
      {"keyframes", std::to_string(stats.keyframes)},
      {"lost", std::to_string(stats.lost)},
      {"relocalized", std::to_string(stats.relocalized)},
      {"restarts", std::to_string(stats.restarts)},
      {"scale_breaks", std::to_string(stats.scale_breaks)},
      {"frame_ms", text(mean_milliseconds(), 1)},
      {"last_frame_ms", text(last_milliseconds_, 1)},
  };
  msgs::DiagnosticArray array;
  array.header.stamp = now();
  array.status.push_back(std::move(status));
  publish("diagnostics", std::move(array));
}

}  // namespace srf_localization
