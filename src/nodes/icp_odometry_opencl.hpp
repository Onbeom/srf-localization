#pragma once
// icp_odometry 의 짝 찾기 (이웃 복셀에서 가장 가까운 지도 점) 를 OpenCL GPU 로 (srf_engine 이 OpenCL 을 찾았을 때만 — SRF_ENGINE_HAS_OPENCL).
//   점 하나 = work-item 하나. float 로 찾되 float 오차로 cpu (double) 와 다른 짝이 될 수 있는 점 (맞수 · gate 경계 · 복셀 경계) 은 -2 로 돌려주고
//   cpu 가 그 점만 double 로 다시 찾는다 — 고른 짝이 cpu 와 늘 같다. float 짝을 그대로 쓰면 드물게 갈린 짝 하나가 깨지기 쉬운 장에서
//   odom 을 갈라 놓았다 (사무실 라이다 CT 밀림 0.6 → 2.6 %). 잔차 · 가중 · 합은 cpu.
//   지도는 GPU 에 그대로 두고 장마다 바뀐 칸만 흩뿌려 쓴다 (열린 주소 해시 + 칸마다 고정 자리 points_per_voxel 개)
#include <cstdint>
#include <vector>

namespace srf_localization::detail {

constexpr std::uint64_t kEmptyKey = ~std::uint64_t{0};
constexpr std::uint64_t kErasedKey = ~std::uint64_t{1};  // 지운 자리: 찾기는 지나간다 (칸 key 는 63 비트라 겹치지 않는다)
inline std::uint64_t flat_hash(std::uint64_t key, int bits) { return (key * 0x9E3779B97F4A7C15ULL) >> (64 - bits); }

// 한 번의 짝 찾기 설정 (cpu Match 와 같은 값)
struct CorrespondInput {
  float gate2;  // gate² (float 로 반올림 — 경계는 cpu 가 다시 본다)
  int reach;
  int ground;          // 1 = 법선이 위를 보는 칸만
  float ground_normal;  // 모든 float x 에서 x < 이것 ⇔ x < cpu 문턱 (double) 이 되게 고른 값
};

// 바뀐 해시 자리 · 칸 자리 (GPU 에 흩뿌려 쓴다)
struct MapChanges {
  std::vector<std::int32_t> hash_index;
  std::vector<std::uint64_t> hash_key;
  std::vector<std::int32_t> hash_voxel;
  std::vector<std::int32_t> voxel_index;
  std::vector<std::int32_t> voxel_count;  // 0 = 빈 자리
  std::vector<float> voxel_normal;        // 칸마다 4 개
  std::vector<float> voxel_points;        // 칸마다 points_per_voxel × (x, y, z, σ)
};

}  // namespace srf_localization::detail

#ifdef SRF_ENGINE_HAS_OPENCL
#include "srf_engine/compute/opencl_device.hpp"

namespace srf_localization::detail {

class IcpOpenCl {
 public:
  IcpOpenCl(cl_device_id device, int points_per_voxel);  // context · 커널을 못 만들면 std::runtime_error
  ~IcpOpenCl();
  IcpOpenCl(const IcpOpenCl&) = delete;
  IcpOpenCl& operator=(const IcpOpenCl&) = delete;

  // slot 0 = 고운 지도, 1 = 굵은 지도. reset: 해시 2^bits 자리 (모두 빈 칸) · 칸 voxels 자리를 새로
  void reset_map(int slot, int bits, std::size_t voxels, double inverse_size);
  void update_map(int slot, const MapChanges& changes);
  // points: 점마다 odom 좌표 (x, y, z, 0). out: 점마다 (칸 안 점 번호, 칸 자리), 짝 없으면 -1, 못 가르면 -2 (cpu 가 찾는다)
  void correspond(int slot, const std::vector<float>& points, const CorrespondInput& input, std::vector<std::int32_t>& out);

 private:
  struct Map {
    cl_mem keys = nullptr, slots = nullptr, counts = nullptr, normals = nullptr, points = nullptr;
    int bits = 0;
    float inverse_size = 1.0F;
  };
  struct Staging {
    cl_mem buffer = nullptr;
    std::size_t capacity = 0;
  };
  void release();
  cl_mem create(std::size_t bytes);
  void write(Staging& staging, const void* data, std::size_t bytes);

  int points_per_voxel_;
  cl_device_id device_ = nullptr;
  cl_context context_ = nullptr;
  cl_command_queue queue_ = nullptr;
  cl_program program_ = nullptr;
  cl_kernel correspond_ = nullptr, scatter_hash_ = nullptr, scatter_voxels_ = nullptr;
  Map maps_[2];
  Staging source_, out_, change_[7];
};

}  // namespace srf_localization::detail
#endif
