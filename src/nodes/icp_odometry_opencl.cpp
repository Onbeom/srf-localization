// icp_odometry 짝 찾기 — OpenCL GPU. float 로 찾고 못 가르는 점만 cpu 가 double 로 (cpu accumulate() 와 같은 짝)
#include "icp_odometry_opencl.hpp"

#ifdef SRF_ENGINE_HAS_OPENCL
#include <algorithm>
#include <stdexcept>
#include <string>

namespace srf_localization::detail {
namespace {

const char* kKernel = R"CL(
#pragma OPENCL FP_CONTRACT OFF
ulong voxel_key(long x, long y, long z) {
  const ulong mask = (1UL << 21) - 1;
  return (((ulong)x & mask) << 42) | (((ulong)y & mask) << 21) | ((ulong)z & mask);
}
int find_voxel(__global const ulong* keys, __global const int* slots, const int bits, const ulong key) {
  const ulong size_mask = (1UL << bits) - 1;
  ulong h = (key * 0x9E3779B97F4A7C15UL) >> (64 - bits);
  for (;;) {
    const ulong k = keys[h];
    if (k == key) return slots[h];
    if (k == ~0UL) return -1;
    h = (h + 1) & size_mask;
  }
}

// points: 점마다 odom 좌표 (x, y, z, 0) — cpu 가 double 로 지금 자세 (연속 시간이면 그 점 시각 자세) 로 옮긴 뒤 float 로 줄인 것.
// out: 점마다 (칸 안 점 번호, 칸 자리), 짝 없으면 (-1, -1), 못 가르면 (-2, -2) → cpu 가 double 로 다시 찾는다.
// 못 가름: float 거리 오차 한도 tol 안에 맞수가 있거나 · gate 경계이거나 · 점이 복셀 경계에 붙어 이웃 창이 cpu 와 다를 수 있을 때.
// tol: |fl(p) − p| ≤ u|p| 와 빼기 · 제곱 · 합 반올림을 더한 한도의 4 배 (u = 2⁻²⁴) — 그래서 고른 짝이 cpu double 과 늘 같다
__kernel void correspond(__global const float4* points, const int count, const float inverse_size, const float gate2, const int reach, const int ground,
                         const float ground_normal, __global const ulong* keys, __global const int* slots, const int bits, __global const int* counts,
                         __global const float4* normals, __global const float4* map, __global int2* out) {
  const int i = get_global_id(0);
  if (i >= count) return;
  const float3 p = points[i].xyz;
  const float3 scaled = p * inverse_size;
  const float3 cell = floor(scaled), frac = scaled - cell;
  const float3 edge = 1e-6f * (fabs(scaled) + 1.0f);
  if (any(frac < edge) || any(frac > 1.0f - edge)) {
    out[i] = (int2)(-2, -2);
    return;
  }
  const long vx = (long)cell.x, vy = (long)cell.y, vz = (long)cell.z;
  float best = INFINITY, second = INFINITY;
  int2 found = (int2)(-1, -1);
  for (int dx = -reach; dx <= reach; ++dx)
    for (int dy = -reach; dy <= reach; ++dy)
      for (int dz = -reach; dz <= reach; ++dz) {
        const int v = find_voxel(keys, slots, bits, voxel_key(vx + dx, vy + dy, vz + dz));
        if (v < 0) continue;
        if (ground && fabs(normals[v].z) < ground_normal) continue;
        const int n = counts[v];
        for (int k = 0; k < n; ++k) {
          const float3 e = p - map[v * PPV + k].xyz;
          const float d2 = e.x * e.x + e.y * e.y + e.z * e.z;
          if (d2 < best) {
            second = best, best = d2, found = (int2)(k, v);
          } else if (d2 < second) {
            second = d2;
          }
        }
      }
  const float u = 5.9604645e-8f, r = sqrt(gate2) + 1e-3f, sum = fabs(p.x) + fabs(p.y) + fabs(p.z) + 2.0f * r;
  const float tol = 4.0f * (2.0f * r * u * sum + 3.0f * u * u * sum * sum + 4.0f * u * r * r) + 1e-12f;
  if (found.x < 0 || best > gate2 + tol) {  // 틀림없이 gate 밖
    out[i] = (int2)(-1, -1);
  } else if (second > best + 2.0f * tol && best < gate2 - tol) {  // 맞수 없음 · gate 안
    out[i] = found;
  } else {
    out[i] = (int2)(-2, -2);
  }
}

__kernel void scatter_hash(const int n, __global const int* index, __global const ulong* key, __global const int* voxel, __global ulong* keys,
                           __global int* slots) {
  const int i = get_global_id(0);
  if (i >= n) return;
  keys[index[i]] = key[i];
  slots[index[i]] = voxel[i];
}

__kernel void scatter_voxels(const int n, __global const int* index, __global const int* count, __global const float4* normal,
                             __global const float4* point, __global int* counts, __global float4* normals, __global float4* points) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const int v = index[i];
  counts[v] = count[i];
  normals[v] = normal[i];
  for (int k = 0; k < count[i]; ++k) points[v * PPV + k] = point[i * PPV + k];
}
)CL";

void check(cl_int status, const char* what) {
  if (status != CL_SUCCESS) throw std::runtime_error(std::string(what) + " (OpenCL " + std::to_string(status) + ")");
}
template <class T>
void arg(cl_kernel kernel, cl_uint index, const T& value) {
  check(clSetKernelArg(kernel, index, sizeof(T), &value), "clSetKernelArg");
}

}  // namespace

IcpOpenCl::IcpOpenCl(cl_device_id device, int points_per_voxel) : points_per_voxel_(points_per_voxel), device_(device) {
  cl_int status = CL_SUCCESS;
  try {
    context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &status);
    check(status, "clCreateContext");
    queue_ = clCreateCommandQueue(context_, device_, 0, &status);
    check(status, "clCreateCommandQueue");
    program_ = clCreateProgramWithSource(context_, 1, &kKernel, nullptr, &status);
    check(status, "clCreateProgramWithSource");
    const std::string flags = "-cl-std=CL1.2 -DPPV=" + std::to_string(points_per_voxel_);
    if (clBuildProgram(program_, 1, &device_, flags.c_str(), nullptr, nullptr) != CL_SUCCESS) {
      std::size_t size = 0;
      clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
      std::string text(size, '\0');
      clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, size, text.data(), nullptr);
      throw std::runtime_error("clBuildProgram: " + text);
    }
    correspond_ = clCreateKernel(program_, "correspond", &status);
    check(status, "clCreateKernel");
    scatter_hash_ = clCreateKernel(program_, "scatter_hash", &status);
    check(status, "clCreateKernel");
    scatter_voxels_ = clCreateKernel(program_, "scatter_voxels", &status);
    check(status, "clCreateKernel");
  } catch (...) {
    release();
    throw;
  }
}

IcpOpenCl::~IcpOpenCl() { release(); }

void IcpOpenCl::release() {
  for (Map& map : maps_)
    for (cl_mem* m : {&map.keys, &map.slots, &map.counts, &map.normals, &map.points})
      if (*m) clReleaseMemObject(*m), *m = nullptr;
  for (Staging* staging : {&source_, &out_})
    if (staging->buffer) clReleaseMemObject(staging->buffer), staging->buffer = nullptr;
  for (Staging& staging : change_)
    if (staging.buffer) clReleaseMemObject(staging.buffer), staging.buffer = nullptr;
  for (cl_kernel* k : {&correspond_, &scatter_hash_, &scatter_voxels_})
    if (*k) clReleaseKernel(*k), *k = nullptr;
  if (program_) clReleaseProgram(program_), program_ = nullptr;
  if (queue_) clReleaseCommandQueue(queue_), queue_ = nullptr;
  if (context_) clReleaseContext(context_), context_ = nullptr;
}

cl_mem IcpOpenCl::create(std::size_t bytes) {
  cl_int status = CL_SUCCESS;
  cl_mem buffer = clCreateBuffer(context_, CL_MEM_READ_WRITE, std::max<std::size_t>(bytes, 16), nullptr, &status);
  check(status, "clCreateBuffer");
  return buffer;
}

// 모자라면 (1.5 배로) 새로 만들고 쓴다. 쓰기는 막는다 (부르는 쪽 vector 가 곧 바뀐다)
void IcpOpenCl::write(Staging& staging, const void* data, std::size_t bytes) {
  if (bytes > staging.capacity || staging.buffer == nullptr) {
    if (staging.buffer) clReleaseMemObject(staging.buffer);
    staging.capacity = std::max<std::size_t>(bytes + bytes / 2, 16);
    staging.buffer = create(staging.capacity);
  }
  if (data != nullptr && bytes > 0) check(clEnqueueWriteBuffer(queue_, staging.buffer, CL_TRUE, 0, bytes, data, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
}

void IcpOpenCl::reset_map(int slot, int bits, std::size_t voxels, double inverse_size) {
  Map& m = maps_[slot];
  for (cl_mem* b : {&m.keys, &m.slots, &m.counts, &m.normals, &m.points})
    if (*b) clReleaseMemObject(*b), *b = nullptr;
  const std::size_t size = std::size_t{1} << bits;
  m.bits = bits, m.inverse_size = static_cast<float>(inverse_size);
  m.keys = create(size * sizeof(cl_ulong));
  m.slots = create(size * sizeof(cl_int));
  m.counts = create(voxels * sizeof(cl_int));
  m.normals = create(voxels * 4 * sizeof(float));
  m.points = create(voxels * static_cast<std::size_t>(points_per_voxel_) * 4 * sizeof(float));
  const cl_ulong empty = kEmptyKey;
  const cl_int zero = 0;
  check(clEnqueueFillBuffer(queue_, m.keys, &empty, sizeof empty, 0, size * sizeof(cl_ulong), 0, nullptr, nullptr), "clEnqueueFillBuffer");
  check(clEnqueueFillBuffer(queue_, m.counts, &zero, sizeof zero, 0, voxels * sizeof(cl_int), 0, nullptr, nullptr), "clEnqueueFillBuffer");
}

void IcpOpenCl::update_map(int slot, const MapChanges& changes) {
  Map& m = maps_[slot];
  const auto run = [&](cl_kernel kernel, std::size_t n) {
    check(clEnqueueNDRangeKernel(queue_, kernel, 1, nullptr, &n, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
  };
  if (const std::size_t n = changes.hash_index.size(); n > 0) {
    write(change_[0], changes.hash_index.data(), n * sizeof(cl_int));
    write(change_[1], changes.hash_key.data(), n * sizeof(cl_ulong));
    write(change_[2], changes.hash_voxel.data(), n * sizeof(cl_int));
    arg(scatter_hash_, 0, static_cast<cl_int>(n)), arg(scatter_hash_, 1, change_[0].buffer), arg(scatter_hash_, 2, change_[1].buffer);
    arg(scatter_hash_, 3, change_[2].buffer), arg(scatter_hash_, 4, m.keys), arg(scatter_hash_, 5, m.slots);
    run(scatter_hash_, n);
    check(clFinish(queue_), "clFinish");  // change_ 를 다음 쓰기 전에
  }
  if (const std::size_t n = changes.voxel_index.size(); n > 0) {
    write(change_[3], changes.voxel_index.data(), n * sizeof(cl_int));
    write(change_[4], changes.voxel_count.data(), n * sizeof(cl_int));
    write(change_[5], changes.voxel_normal.data(), n * 4 * sizeof(float));
    write(change_[6], changes.voxel_points.data(), changes.voxel_points.size() * sizeof(float));
    arg(scatter_voxels_, 0, static_cast<cl_int>(n)), arg(scatter_voxels_, 1, change_[3].buffer), arg(scatter_voxels_, 2, change_[4].buffer);
    arg(scatter_voxels_, 3, change_[5].buffer), arg(scatter_voxels_, 4, change_[6].buffer), arg(scatter_voxels_, 5, m.counts);
    arg(scatter_voxels_, 6, m.normals), arg(scatter_voxels_, 7, m.points);
    run(scatter_voxels_, n);
    check(clFinish(queue_), "clFinish");
  }
}

void IcpOpenCl::correspond(int slot, const std::vector<float>& points, const CorrespondInput& input, std::vector<std::int32_t>& out) {
  const std::size_t count = points.size() / 4;
  out.resize(count * 2);
  if (count == 0) return;
  const Map& m = maps_[slot];
  write(source_, points.data(), points.size() * sizeof(float));
  write(out_, nullptr, count * 2 * sizeof(cl_int));
  arg(correspond_, 0, source_.buffer), arg(correspond_, 1, static_cast<cl_int>(count)), arg(correspond_, 2, m.inverse_size);
  arg(correspond_, 3, input.gate2), arg(correspond_, 4, static_cast<cl_int>(input.reach)), arg(correspond_, 5, static_cast<cl_int>(input.ground));
  arg(correspond_, 6, input.ground_normal), arg(correspond_, 7, m.keys), arg(correspond_, 8, m.slots), arg(correspond_, 9, static_cast<cl_int>(m.bits));
  arg(correspond_, 10, m.counts), arg(correspond_, 11, m.normals), arg(correspond_, 12, m.points), arg(correspond_, 13, out_.buffer);
  const std::size_t global = count;
  check(clEnqueueNDRangeKernel(queue_, correspond_, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
  check(clEnqueueReadBuffer(queue_, out_.buffer, CL_TRUE, 0, out.size() * sizeof(cl_int), out.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer");
}

}  // namespace srf_localization::detail
#endif  // SRF_ENGINE_HAS_OPENCL
