#include "srf_localization/nodes/ekf_node.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace srf_localization {

using namespace srf_engine;

namespace {

constexpr int X = 0;
constexpr int Y = 1;
constexpr int YAW = 2;
constexpr int V = 3;
constexpr int W = 4;
constexpr int Z = 5;   // 여기부터는 two_d_mode=false 에서만
constexpr int VY = 6;
constexpr int VZ = 7;
constexpr double kFloor = 1e-9;
constexpr std::array<int, 8> kConfigIndex = {0, 1, 5, 6, 11, 2, 7, 8};  // robot_localization 15개 순서에서의 자리

double wrap_angle(double angle) { return std::atan2(std::sin(angle), std::cos(angle)); }

// n x n 행렬 (행 우선, 폭 n). n = 5 (2D) 면 예전 5 x 5 계산과 같은 순서 · 같은 값이다.
using Matrix = std::array<double, 64>;

Matrix identity(int n) {
  Matrix result{};
  for (int i = 0; i < n; ++i) {
    result[static_cast<std::size_t>(i * n + i)] = 1.0;
  }
  return result;
}

Matrix multiply(const Matrix& a, const Matrix& b, int n) {
  Matrix result{};
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      double sum = 0.0;
      for (int k = 0; k < n; ++k) {
        sum += a[static_cast<std::size_t>(r * n + k)] * b[static_cast<std::size_t>(k * n + c)];
      }
      result[static_cast<std::size_t>(r * n + c)] = sum;
    }
  }
  return result;
}

Matrix transpose(const Matrix& a, int n) {
  Matrix result{};
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      result[static_cast<std::size_t>(r * n + c)] = a[static_cast<std::size_t>(c * n + r)];
    }
  }
  return result;
}

Matrix diagonal(const std::vector<double>& values15, int n) {
  Matrix result{};
  for (int i = 0; i < n; ++i) {
    result[static_cast<std::size_t>(i * n + i)] = values15[static_cast<std::size_t>(kConfigIndex[static_cast<std::size_t>(i)])];
  }
  return result;
}

std::vector<double> inverse(const std::vector<double>& input, int n) {
  std::vector<double> matrix(static_cast<std::size_t>(n * n * 2));
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      matrix[static_cast<std::size_t>(r * (2 * n) + c)] = input[static_cast<std::size_t>(r * n + c)];
      matrix[static_cast<std::size_t>(r * (2 * n) + n + c)] = r == c ? 1.0 : 0.0;
    }
  }
  for (int col = 0; col < n; ++col) {
    int pivot = col;
    double best = std::abs(matrix[static_cast<std::size_t>(col * (2 * n) + col)]);
    for (int r = col + 1; r < n; ++r) {
      const double value = std::abs(matrix[static_cast<std::size_t>(r * (2 * n) + col)]);
      if (value > best) {
        best = value;
        pivot = r;
      }
    }
    if (best < 1e-15) {
      // 공분산이 특이하면 단위행렬로 대신한다 (수치적으로 망가진 측정은 버린다).
      return std::vector<double>(static_cast<std::size_t>(n * n), 0.0);
    }
    if (pivot != col) {
      for (int c = 0; c < 2 * n; ++c) {
        std::swap(matrix[static_cast<std::size_t>(col * (2 * n) + c)],
                  matrix[static_cast<std::size_t>(pivot * (2 * n) + c)]);
      }
    }
    const double scale = matrix[static_cast<std::size_t>(col * (2 * n) + col)];
    for (int c = 0; c < 2 * n; ++c) {
      matrix[static_cast<std::size_t>(col * (2 * n) + c)] /= scale;
    }
    for (int r = 0; r < n; ++r) {
      if (r == col) {
        continue;
      }
      const double factor = matrix[static_cast<std::size_t>(r * (2 * n) + col)];
      if (factor == 0.0) {
        continue;
      }
      for (int c = 0; c < 2 * n; ++c) {
        matrix[static_cast<std::size_t>(r * (2 * n) + c)] -=
            factor * matrix[static_cast<std::size_t>(col * (2 * n) + c)];
      }
    }
  }
  std::vector<double> result(static_cast<std::size_t>(n * n));
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      result[static_cast<std::size_t>(r * n + c)] = matrix[static_cast<std::size_t>(r * (2 * n) + n + c)];
    }
  }
  return result;
}

double yaw_of(const msgs::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

bool valid_flags(const std::vector<bool>& value) { return value.size() == 15; }
bool valid_diagonal(const std::vector<double>& value) {
  if (value.size() != 15) {
    return false;
  }
  return std::all_of(value.begin(), value.end(), [](double item) { return item >= 0.0; });
}

}  // namespace

EkfNode::EkfNode(Context& context, std::string name, std::map<std::string, ParamValue> parameters)
    : Node(context, std::move(name), std::move(parameters)),
      frequency_(declare_parameter<double>("frequency", 30.0, [](double value) { return value > 0.0; },
                                            [this](double frequency) {
                                              timer_.cancel();  // 서비스로 바꾸면 그 주기로 다시
                                              timer_ = create_timer(1.0 / frequency, [this] { on_timer(); });
                                            })),
      odom_frame_(declare_parameter<std::string>("odom_frame", "odom")),
      base_link_frame_(declare_parameter<std::string>("base_link_frame", "base_footprint")),
      publish_tf_(declare_parameter<bool>("publish_tf", true)),
      odom0_(declare_parameter<std::string>("odom0", "", msgs::rcl_interfaces::ParameterDescriptor{.read_only = true})),  // 켤 때 구독을 정해 읽기 전용
      odom0_config_(declare_parameter<std::vector<bool>>("odom0_config", std::vector<bool>(15, false), valid_flags)),
      odom0_pose_rejection_threshold_(
          declare_parameter<double>("odom0_pose_rejection_threshold", std::numeric_limits<double>::infinity(),
                                    [](double value) { return value > 0.0; })),
      odom0_twist_rejection_threshold_(
          declare_parameter<double>("odom0_twist_rejection_threshold", std::numeric_limits<double>::infinity(),
                                    [](double value) { return value > 0.0; })),
      imu0_(declare_parameter<std::string>("imu0", "", msgs::rcl_interfaces::ParameterDescriptor{.read_only = true})),
      imu0_config_(declare_parameter<std::vector<bool>>("imu0_config", std::vector<bool>(15, false), valid_flags)),
      imu0_relative_(declare_parameter<bool>("imu0_relative", false)),
      imu0_pose_rejection_threshold_(
          declare_parameter<double>("imu0_pose_rejection_threshold", std::numeric_limits<double>::infinity(),
                                    [](double value) { return value > 0.0; })),
      imu0_twist_rejection_threshold_(
          declare_parameter<double>("imu0_twist_rejection_threshold", std::numeric_limits<double>::infinity(),
                                    [](double value) { return value > 0.0; })),
      process_noise_covariance_(declare_parameter<std::vector<double>>(
          "process_noise_covariance",
          {0.05, 0.05, 0.06, 0.03, 0.03, 0.06, 0.025, 0.025, 0.04, 0.01, 0.01, 0.02, 0.01, 0.01, 0.015},
          valid_diagonal)),
      initial_estimate_covariance_(declare_parameter<std::vector<double>>(
          "initial_estimate_covariance", std::vector<double>(15, 1e-9), msgs::rcl_interfaces::ParameterDescriptor{.read_only = true},
          valid_diagonal)),  // 켤 때 한 번만 쓴다
      two_d_mode_(declare_parameter<bool>("two_d_mode", true, msgs::rcl_interfaces::ParameterDescriptor{.read_only = true})),  // 상태 수를 정해 읽기 전용
      n_(two_d_mode_.value() ? 5 : 8),
      broadcaster_(*this) {
  covariance_ = diagonal(initial_estimate_covariance_.value(), n_);
  if (!odom0_.value().empty()) {
    odom_subscription_ =
        subscribe<msgs::Odometry>(odom0_.value(), [this](const msgs::Odometry& message) { on_odom(message); });
  }
  if (!imu0_.value().empty()) {
    imu_subscription_ = subscribe<msgs::Imu>(imu0_.value(), [this](const msgs::Imu& message) { on_imu(message); });
  }
  timer_ = create_timer(1.0 / frequency_.value(), [this] { on_timer(); });
}

EkfNode::Measurement EkfNode::pick(const std::vector<bool>& config, const Measurement& values) const {
  Measurement picked;
  for (const auto& item : values) {
    if (const auto index = static_cast<std::size_t>(kConfigIndex[static_cast<std::size_t>(item.state_index)]);
        index < config.size() && config[index]) {
      picked.push_back({item.state_index, item.value, std::max(item.variance, kFloor)});
    }
  }
  return picked;
}

EkfNode::~EkfNode() {
  shutdown();  // 타이머·구독 콜백이 멤버를 만지기 전에 멈춘다
}

void EkfNode::enqueue(double stamp, Measurement pose, Measurement twist, double pose_threshold, double twist_threshold) {
  std::lock_guard<std::mutex> lock(queue_mutex_);
  queue_.push_back(Pending{stamp, std::move(pose), std::move(twist), pose_threshold, twist_threshold});
}

void EkfNode::on_odom(const msgs::Odometry& message) {
  Measurement pose_values = {
      {X, message.pose.pose.position.x, message.pose.covariance[0]},
      {Y, message.pose.pose.position.y, message.pose.covariance[7]},
      {YAW, yaw_of(message.pose.pose.orientation), message.pose.covariance[35]},
  };
  Measurement twist_values = {
      {V, message.twist.twist.linear.x, message.twist.covariance[0]},
      {W, message.twist.twist.angular.z, message.twist.covariance[35]},
  };
  if (!two_d_mode_.value()) {
    // shortcut: roll · pitch 는 추정하지 않는다 (z 는 odom 의 z 그대로, 기울기를 보지 않는 수평 모델), IMU 로 기울기를 맞춰야 하는 로봇이 생기면 6 자유도 상태로 넓힌다
    pose_values.push_back({Z, message.pose.pose.position.z, message.pose.covariance[14]});
    twist_values.push_back({VY, message.twist.twist.linear.y, message.twist.covariance[7]});
    twist_values.push_back({VZ, message.twist.twist.linear.z, message.twist.covariance[14]});
  }
  enqueue(message.header.stamp, pick(odom0_config_.value(), pose_values),
          pick(odom0_config_.value(), twist_values), odom0_pose_rejection_threshold_.value(),
          odom0_twist_rejection_threshold_.value());
}

void EkfNode::on_imu(const msgs::Imu& message) {
  Measurement pose_values;
  if (message.orientation_covariance[0] != -1.0) {  // ROS: -1이면 방향 값이 없다
    double yaw = yaw_of(message.orientation);
    if (imu0_relative_.value()) {
      if (!imu_yaw_offset_) {
        imu_yaw_offset_ = yaw;
      }
      yaw = wrap_angle(yaw - *imu_yaw_offset_);
    }
    pose_values.push_back({YAW, yaw, message.orientation_covariance[8]});
  }
  Measurement twist_values = {{W, message.angular_velocity.z, message.angular_velocity_covariance[8]}};
  enqueue(message.header.stamp, pick(imu0_config_.value(), pose_values),
          pick(imu0_config_.value(), twist_values), imu0_pose_rejection_threshold_.value(),
          imu0_twist_rejection_threshold_.value());
}

void EkfNode::on_timer() {
  std::vector<Pending> queue;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    queue.swap(queue_);
  }
  std::stable_sort(queue.begin(), queue.end(),
                   [](const Pending& a, const Pending& b) { return a.stamp < b.stamp; });
  // 고배속/멀티스레드에서 odom·IMU가 EKF 시각보다 조금 늦게 도착할 수 있다.
  // 예전에는 그 측정을 버려서 odom이 끊기고 SLAM 스캔이 거절됐다. 아주 늦은 것만 버리고,
  // 조금 늦은 것은 현재 시각으로 클램프해 반영한다 (속도 측정이라 dt=0으로 적용해도 안전).
  constexpr double kLateTolerance = 0.25;  // 시뮬레이션 초
  constexpr double kClockReset = 5.0;      // 이보다 뒤로 가면 늦은 값이 아니라 시계가 다시 시작한 것
  for (auto& pending : queue) {
    if (!time_) {
      time_ = pending.stamp;  // 첫 값의 시각에서 원점으로 시작한다
    }
    if (*time_ - pending.stamp > kClockReset) {
      time_ = pending.stamp;  // 시계가 뒤로 갔다 (시뮬레이터 리셋 · bag 반복): 늦은 값으로 보면 그 뒤 모든 측정을 버린다
    }
    if (pending.stamp < *time_) {
      if (*time_ - pending.stamp > kLateTolerance) {
        late_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      pending.stamp = *time_;  // 클램프: predict(0) 후 현재 상태에 보정만 적용
    }
    predict(pending.stamp - *time_);
    time_ = pending.stamp;
    correct(pending.pose, pending.pose_threshold);
    correct(pending.twist, pending.twist_threshold);
  }
  if (time_) {
    publish_filtered(*time_);
  }
}

void EkfNode::predict(double dt) {
  if (dt <= 0.0) {
    return;
  }
  const int n = n_;
  const auto at = [n](int r, int c) { return static_cast<std::size_t>(r * n + c); };
  const double x = state_[X];
  const double y = state_[Y];
  const double yaw = state_[YAW];
  const double v = state_[V];
  const double w = state_[W];
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  Matrix f = identity(n);
  if (n == 5) {  // 2D: 예전 식 그대로 (비트 단위로 같게)
    state_[X] = x + v * c * dt;
    state_[Y] = y + v * s * dt;
    f[at(X, YAW)] = -v * s * dt;
    f[at(Y, YAW)] = v * c * dt;
  } else {  // 3D: 옆 속도 vy (몸 좌표) 와 위아래 속도 vz 도 적분한다
    const double vy = state_[VY];
    state_[X] = x + (v * c - vy * s) * dt;
    state_[Y] = y + (v * s + vy * c) * dt;
    state_[Z] += state_[VZ] * dt;
    f[at(X, YAW)] = (-v * s - vy * c) * dt;
    f[at(Y, YAW)] = (v * c - vy * s) * dt;
    f[at(X, VY)] = -s * dt;
    f[at(Y, VY)] = c * dt;
    f[at(Z, VZ)] = dt;
  }
  state_[YAW] = wrap_angle(yaw + w * dt);
  f[at(X, V)] = c * dt;
  f[at(Y, V)] = s * dt;
  f[at(YAW, W)] = dt;
  const Matrix q = diagonal(process_noise_covariance_.value(), n);
  covariance_ = multiply(multiply(f, covariance_, n), transpose(f, n), n);
  for (int i = 0; i < n; ++i) {
    covariance_[at(i, i)] += q[at(i, i)] * dt;
  }
}

bool EkfNode::correct(const Measurement& measurement, double threshold) {
  if (measurement.empty()) {
    return false;
  }
  const int dim = n_;
  const int n = static_cast<int>(measurement.size());
  std::vector<int> indices(static_cast<std::size_t>(n));
  std::vector<double> innovation(static_cast<std::size_t>(n));
  std::vector<double> s(static_cast<std::size_t>(n * n));
  for (int r = 0; r < n; ++r) {
    const auto& item = measurement[static_cast<std::size_t>(r)];
    indices[static_cast<std::size_t>(r)] = item.state_index;
    const double difference = item.value - state_[static_cast<std::size_t>(item.state_index)];
    innovation[static_cast<std::size_t>(r)] =
        item.state_index == YAW ? wrap_angle(difference) : difference;
    for (int c = 0; c < n; ++c) {
      const auto& other = measurement[static_cast<std::size_t>(c)];
      double value = covariance_[static_cast<std::size_t>(item.state_index * dim + other.state_index)];
      if (r == c) {
        value += item.variance;
      }
      s[static_cast<std::size_t>(r * n + c)] = value;
    }
  }
  const std::vector<double> s_inv = inverse(s, n);
  double mahalanobis = 0.0;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      mahalanobis += innovation[static_cast<std::size_t>(r)] * s_inv[static_cast<std::size_t>(r * n + c)] *
                     innovation[static_cast<std::size_t>(c)];
    }
  }
  if (mahalanobis > threshold * threshold) {
    rejected_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  std::vector<double> gain(static_cast<std::size_t>(dim * n));
  for (int r = 0; r < dim; ++r) {
    for (int c = 0; c < n; ++c) {
      double value = 0.0;
      for (int k = 0; k < n; ++k) {
        value += covariance_[static_cast<std::size_t>(r * dim + indices[static_cast<std::size_t>(k)])] *
                 s_inv[static_cast<std::size_t>(k * n + c)];
      }
      gain[static_cast<std::size_t>(r * n + c)] = value;
    }
  }
  std::array<double, 8> correction{};
  for (int r = 0; r < dim; ++r) {
    for (int c = 0; c < n; ++c) {
      correction[static_cast<std::size_t>(r)] +=
          gain[static_cast<std::size_t>(r * n + c)] * innovation[static_cast<std::size_t>(c)];
    }
  }
  for (int i = 0; i < dim; ++i) {
    state_[static_cast<std::size_t>(i)] += correction[static_cast<std::size_t>(i)];
  }
  state_[YAW] = wrap_angle(state_[YAW]);

  Matrix reduced{};
  for (int r = 0; r < dim; ++r) {
    for (int c = 0; c < dim; ++c) {
      double value = 0.0;
      for (int k = 0; k < n; ++k) {
        value += gain[static_cast<std::size_t>(r * n + k)] *
                 covariance_[static_cast<std::size_t>(indices[static_cast<std::size_t>(k)] * dim + c)];
      }
      reduced[static_cast<std::size_t>(r * dim + c)] = value;
    }
  }
  Matrix updated{};
  for (int r = 0; r < dim; ++r) {
    for (int c = 0; c < dim; ++c) {
      updated[static_cast<std::size_t>(r * dim + c)] =
          covariance_[static_cast<std::size_t>(r * dim + c)] - reduced[static_cast<std::size_t>(r * dim + c)];
    }
  }
  for (int r = 0; r < dim; ++r) {
    for (int c = 0; c < dim; ++c) {
      covariance_[static_cast<std::size_t>(r * dim + c)] =
          (updated[static_cast<std::size_t>(r * dim + c)] + updated[static_cast<std::size_t>(c * dim + r)]) / 2.0;
    }
  }
  return true;
}

void EkfNode::publish_filtered(double stamp) {
  const double x = state_[X];
  const double y = state_[Y];
  const double yaw = state_[YAW];
  const double v = state_[V];
  const double w = state_[W];
  const int n = n_;
  const double z = n == 5 ? 0.0 : state_[Z];

  msgs::Odometry odometry;
  odometry.header.stamp = stamp;
  odometry.header.frame_id = odom_frame_.value();
  odometry.child_frame_id = base_link_frame_.value();
  odometry.pose.pose.position = {x, y, z};
  odometry.pose.pose.orientation = math::from_yaw(yaw);
  // 상태 → ROS 6 x 6 공분산의 자리 (pose: x y z roll pitch yaw, twist: vx vy vz vroll vpitch vyaw)
  const auto pose_row = [](int i) { return i == X ? 0 : (i == Y ? 1 : (i == Z ? 2 : 5)); };
  const auto twist_row = [](int i) { return i == V ? 0 : (i == VY ? 1 : (i == VZ ? 2 : 5)); };
  const std::vector<int> pose_states = n == 5 ? std::vector<int>{X, Y, YAW} : std::vector<int>{X, Y, Z, YAW};
  const std::vector<int> twist_states = n == 5 ? std::vector<int>{V, W} : std::vector<int>{V, VY, VZ, W};
  for (const int a : pose_states) {
    for (const int b : pose_states) {
      odometry.pose.covariance[static_cast<std::size_t>(pose_row(a) * 6 + pose_row(b))] =
          covariance_[static_cast<std::size_t>(a * n + b)];
    }
  }
  odometry.twist.twist.linear.x = v;
  if (n == 8) {
    odometry.twist.twist.linear.y = state_[VY];
    odometry.twist.twist.linear.z = state_[VZ];
  }
  odometry.twist.twist.angular.z = w;
  for (const int a : twist_states) {
    for (const int b : twist_states) {
      odometry.twist.covariance[static_cast<std::size_t>(twist_row(a) * 6 + twist_row(b))] =
          covariance_[static_cast<std::size_t>(a * n + b)];
    }
  }
  publish(FILTERED_TOPIC_NAME, std::move(odometry));

  if (publish_tf_.value()) {
    msgs::TransformStamped transform;
    transform.header.stamp = stamp;
    transform.header.frame_id = odom_frame_.value();
    transform.child_frame_id = base_link_frame_.value();
    transform.transform.translation = {x, y, z};
    transform.transform.rotation = math::from_yaw(yaw);
    broadcaster_.send_transform(transform);
  }
}

}  // namespace srf_localization
