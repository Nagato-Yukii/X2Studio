#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace legged {

/** Pure C++17 observation builder for DreamWaQ (X2-DreamWaQ-v0).
 *
 *  Frame layout (82 dims):
 *    [0:3]   base_ang_vel * ang_vel_scale
 *    [3:6]   projected_gravity
 *    [6:9]   velocity_commands [vx, vy, wz]
 *    [9:32]  joint_pos_rel (23 active joints: q - default_pos)
 *    [32:55] joint_vel_rel (23 active joints: qd * dof_vel_scale)
 *    [55:78] last_action (23 unclipped previous action; zeros on first step)
 *    [78:82] gait_phase [sin(2*pi*pL), sin(2*pi*pR), cos(2*pi*pL), cos(2*pi*pR)]
 *
 *  History layout: step_major, oldest_first (5 x 82 = 410), clipped per element to [-obs_clip, obs_clip].
 *  On reset (step 0), the initial 82-dim frame is replicated across all 5 history slots.
 */
class DreamWaqObsBuilder {
 public:
  static constexpr int kNumRobotJoints = 31;
  static constexpr int kActionSize = 23;
  static constexpr int kFrameDim = 82;
  static constexpr int kHistorySize = 5;
  static constexpr int kInputSize = kFrameDim * kHistorySize;  // 410

  struct Config {
    std::array<int, kActionSize> policy_to_mujoco_idx{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25};
    std::array<float, kActionSize> default_pos{
        -0.25F, 0.0F, 0.0F, 0.45F, -0.20F, 0.0F,
        -0.25F, 0.0F, 0.0F, 0.45F, -0.20F, 0.0F,
        0.0F,   0.0F, 0.0F,
        0.40F,  0.20F, 0.0F, -1.20F,
        0.40F, -0.20F, 0.0F, -1.20F};
    float ang_vel_scale{1.0F};
    float dof_vel_scale{1.0F};
    float obs_clip{100.0F};
    double control_dt_s{0.02};
    double gait_period_s{0.8};
  };

  DreamWaqObsBuilder() { reset(); }

  void configure(const Config& cfg) {
    cfg_ = cfg;
    reset();
  }

  void reset() {
    initialized_ = false;
    step_idx_ = 0;
    for (auto& slot : hist_frames_) {
      slot.fill(0.0F);
    }
  }

  void buildStep(const std::array<float, 3>& base_ang_vel,
                 const std::array<float, 3>& projected_gravity,
                 const std::array<float, 3>& cmd_vel,
                 const std::array<float, kNumRobotJoints>& q_mj,
                 const std::array<float, kNumRobotJoints>& qd_mj,
                 const std::array<float, kActionSize>& last_action,
                 float* obs_out_410) {
    std::array<float, kFrameDim> frame{};
    for (int k = 0; k < 3; ++k) {
      frame[k] = sanitize(base_ang_vel[k] * cfg_.ang_vel_scale, 0.0F);
      frame[3 + k] = sanitize(projected_gravity[k], (k == 2) ? -1.0F : 0.0F);
      frame[6 + k] = sanitize(cmd_vel[k], 0.0F);
    }

    for (int i = 0; i < kActionSize; ++i) {
      const int mj_idx = cfg_.policy_to_mujoco_idx[i];
      const float q = sanitize(q_mj[mj_idx], cfg_.default_pos[i]);
      const float qd = sanitize(qd_mj[mj_idx], 0.0F);
      frame[9 + i] = q - cfg_.default_pos[i];
      frame[32 + i] = qd * cfg_.dof_vel_scale;
      frame[55 + i] = initialized_ ? sanitize(last_action[i], 0.0F) : 0.0F;
    }

    const double period = (cfg_.gait_period_s > 1e-6) ? cfg_.gait_period_s : 0.8;
    const double elapsed = static_cast<double>(step_idx_) * cfg_.control_dt_s;
    double p_left = std::fmod(elapsed, period) / period;
    if (p_left < 0.0) {
      p_left += 1.0;
    }
    double p_right = std::fmod(p_left + 0.5, 1.0);
    if (p_right < 0.0) {
      p_right += 1.0;
    }
    constexpr double kTwoPi = 6.28318530717958647692;
    const double a_l = kTwoPi * p_left;
    const double a_r = kTwoPi * p_right;
    frame[78] = static_cast<float>(std::sin(a_l));
    frame[79] = static_cast<float>(std::sin(a_r));
    frame[80] = static_cast<float>(std::cos(a_l));
    frame[81] = static_cast<float>(std::cos(a_r));

    if (cfg_.obs_clip > 0.0F) {
      for (float& v : frame) {
        v = std::clamp(v, -cfg_.obs_clip, cfg_.obs_clip);
      }
    }

    if (!initialized_) {
      for (int h = 0; h < kHistorySize; ++h) {
        hist_frames_[h] = frame;
      }
      initialized_ = true;
    } else {
      for (int h = 0; h < kHistorySize - 1; ++h) {
        hist_frames_[h] = hist_frames_[h + 1];
      }
      hist_frames_[kHistorySize - 1] = frame;
    }

    std::size_t offset = 0;
    for (int h = 0; h < kHistorySize; ++h) {
      for (int j = 0; j < kFrameDim; ++j) {
        obs_out_410[offset++] = hist_frames_[h][j];
      }
    }
    ++step_idx_;
  }

  int64_t stepIndex() const { return step_idx_; }

 private:
  static float sanitize(float v, float fallback) { return std::isfinite(v) ? v : fallback; }

  Config cfg_{};
  bool initialized_{false};
  int64_t step_idx_{0};
  std::array<std::array<float, kFrameDim>, kHistorySize> hist_frames_{};
};

}  // namespace legged
